"""
FID between generated samples and real CIFAR-10 training images, for each sampling step count.

The real-image statistics are computed once (un-augmented training images) and reused for every
step count; generated samples use a fixed seed, so runs are repeatable.

Usage:
    python fid_eval.py --ckpt_path checkpoints/ckpt.pt --steps 1 2 4 8 50 --n_samples 5000
"""

import argparse

import torch
from torchmetrics.image.fid import FrechetInceptionDistance

from data import get_cifar10_loader, unnormalize
from model import load_model_from_checkpoint
from rf import RectifiedFlow


def to_uint8(x):
    """[-1, 1] floats -> uint8 in [0, 255], the input FrechetInceptionDistance expects."""
    return (unnormalize(x) * 255).round().to(torch.uint8)


@torch.no_grad()
def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_path", type=str, default="./checkpoints/ckpt.pt")
    p.add_argument("--data_root", type=str, default="./data")
    p.add_argument("--steps", type=int, nargs="+", default=[1, 2, 4, 8, 50])
    p.add_argument(
        "--n_samples", type=int, default=5000, help="Samples per step count (the full FID protocol uses 50k)."
    )
    p.add_argument("--batch_size", type=int, default=250)
    p.add_argument("--cfg_scale", type=float, default=1.5)
    p.add_argument("--no_ema", action="store_true", help="Evaluate the raw weights instead of the EMA weights.")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model_from_checkpoint(args.ckpt_path, device, use_ema=not args.no_ema)
    rf = RectifiedFlow()

    fid = FrechetInceptionDistance(feature=2048, reset_real_features=False).to(device)
    real_loader = get_cifar10_loader(
        args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        train=True,
        augment=False,
        shuffle=False,
    )
    n_real = 0
    for x1, _ in real_loader:
        x1 = x1[: args.n_samples - n_real].to(device)
        fid.update(to_uint8(x1), real=True)
        n_real += x1.shape[0]
        if n_real >= args.n_samples:
            break

    results = {}
    for n_steps in args.steps:
        fid.reset()  # clears generated-image statistics only (reset_real_features=False)
        gen = torch.Generator().manual_seed(args.seed)
        n_fake = 0
        while n_fake < args.n_samples:
            b = min(args.batch_size, args.n_samples - n_fake)
            y = torch.randint(0, 10, (b,), generator=gen).to(device)
            noise = torch.randn(b, 3, 32, 32, generator=gen)
            samples = rf.sample(
                model, noise.shape, y, device, num_steps=n_steps, cfg_scale=args.cfg_scale, x_init=noise
            )
            fid.update(to_uint8(samples), real=False)
            n_fake += b
        results[n_steps] = fid.compute().item()
        print(f"steps={n_steps:>3d}  FID={results[n_steps]:.2f}")

    print("\n| Steps | FID |\n| ---: | ---: |")
    for n_steps, score in sorted(results.items()):
        print(f"| {n_steps} | {score:.2f} |")


if __name__ == "__main__":
    main()
