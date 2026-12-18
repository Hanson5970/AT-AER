"""Evaluate AT-AER CIFAR-10 checkpoints without running the training loop."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torchattacks as ta
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm import tqdm

from models import resnet18
from utlis import Net


EPS = 8 / 255
STEP = 2 / 255
DEFAULT_DATA = Path(__file__).resolve().parent.parent / "data" / "cifar10"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path, help="Best or last ResNet-18 state dict")
    parser.add_argument("mode", choices=["check", "main", "aa-t", "aa-o"])
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA,
                        help="Directory containing cifar-10-batches-py")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--limit", type=int, help="First N examples for a smoke test only")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and not 1 <= args.limit <= 10000):
        parser.error("Use a positive batch size and a limit between 1 and 10000.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Check CUDA_VISIBLE_DEVICES or use --device cpu.")
    return args


def load_model(path, device):
    model = Net(resnet18(input_channels=3, num_classes=10), dataset="cifar10")
    state = torch.load(path, map_location="cpu", weights_only=True)
    # main.py saves the AveragedModel wrapper, including its n_averaged buffer.
    if "n_averaged" in state:
        model = AveragedModel(model)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def cw_margin_100(model, x, y):
    """Maximize the untargeted logit margin with 100 projected Linf steps."""
    mask = torch.nn.functional.one_hot(y, 10).bool()
    z = (x + torch.empty_like(x).uniform_(-EPS, EPS)).clamp(0, 1)
    for _ in range(100):
        logits = model(z.requires_grad_())
        other = logits.masked_fill(mask, -torch.inf).amax(1)
        true = logits.gather(1, y[:, None]).squeeze(1)
        grad = torch.autograd.grad((other - true).sum(), z)[0]
        z = z.detach() + STEP * grad.sign()
        z = (x + (z - x).clamp(-EPS, EPS)).clamp(0, 1)
    return z


@torch.no_grad()
def correct(model, x, y):
    return model(x).argmax(1).eq(y)


def check_budget(x, z):
    if not ((z - x).abs().le(EPS + 1e-6) & z.ge(-1e-6) & z.le(1 + 1e-6)).all():
        raise ValueError("Non-finite pixels or perturbation outside the Linf/pixel budget")


def evaluate(model, loader, args, name, attack=None, clean_mask=None):
    # Keep the test order fixed so that masks match across independent attacks.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    masks = []
    for x, y in tqdm(loader, desc=name, disable=None):
        x, y = x.to(args.device), y.to(args.device)
        z = x if attack is None else attack(x, y).detach()
        check_budget(x, z)
        masks.append(correct(model, z, y).cpu())
    mask = torch.cat(masks)
    # Acc follows test_PGD10 in utlis.py. The second count also requires clean success.
    joint = mask if clean_mask is None else clean_mask & mask
    n = len(mask)
    hits = mask.sum().item()
    print(f"{name:15} Acc={hits/n:.2%} ({hits}/{n})  "
          f"Clean_and_correct={joint.sum().item()/n:.2%}", flush=True)
    return mask


def main():
    args = parse_args()
    model = load_model(args.weights, args.device)
    # Net already normalizes the inputs. All attacks operate on [0, 1] pixels.
    dataset = datasets.CIFAR10(root=str(args.data_root), train=False,
                               transform=transforms.ToTensor(), download=False)
    if args.limit is not None:
        print("SMOKE TEST ONLY: evaluating a subset, not the full benchmark.")
        dataset = Subset(dataset, range(args.limit))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    device_name = torch.cuda.get_device_name(0) if args.device == "cuda" else "CPU"
    print(f"Checkpoint={args.weights} mode={args.mode} device={device_name} "
          f"torch={torch.__version__} N={len(dataset)} batch={args.batch_size} "
          f"seed={args.seed} Linf=8/255 step=2/255", flush=True)
    clean = evaluate(model, loader, args, "Clean")

    if args.mode == "main":
        evaluate(model, loader, args, "FGSM", ta.FGSM(model, eps=EPS), clean)
        for k in (10, 20, 100):
            pgd = ta.PGD(model, eps=EPS, alpha=STEP, steps=k, random_start=True)
            evaluate(model, loader, args, f"PGD-{k}", pgd, clean)
        evaluate(model, loader, args, "CW-margin-100",
                 lambda x, y: cw_margin_100(model, x, y), clean)
    elif args.mode == "aa-t":
        attack = ta.AutoAttack(model, norm="Linf", eps=EPS, version="standard",
                               n_classes=10, seed=args.seed)
        evaluate(model, loader, args, "AA-t", attack, clean)
    elif args.mode == "aa-o":
        try:
            from autoattack import AutoAttack
        except ImportError as exc:
            raise SystemExit("AA-o needs the official package. Run: python -m pip install "
                             "git+https://github.com/fra31/auto-attack.git") from exc
        attack = AutoAttack(model, norm="Linf", eps=EPS, version="standard",
                            device=args.device, seed=args.seed)
        # Let the official implementation filter successful examples across the full set.
        images, labels = zip(*loader)
        x = torch.cat(images).to(args.device)
        y = torch.cat(labels).to(args.device)
        adv = attack.run_standard_evaluation(x, y, bs=args.batch_size)
        check_budget(x, adv)
        masks = [correct(model, z, t).cpu() for z, t in
                 zip(adv.split(args.batch_size), y.split(args.batch_size))]
        hits = (torch.cat(masks) & clean).sum().item()
        print(f"AA-o            Acc={hits/len(dataset):.2%} ({hits}/{len(dataset)})")


if __name__ == "__main__":
    main()
