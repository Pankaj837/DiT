"""
Compute FID between generated samples (at each step count) and real CIFAR-10 images.
This produces the quantitative version of the sample.py qualitative comparison --
together they're your "RF needs fewer sampling steps" evidence for the writeup.

Requires: pip install torchmetrics[image] --break-system-packages

Usage:
    python fid_eval.py --ckpt_path checkpoints/ckpt.pt --steps 1 2 4 8 50 --n_samples 5000
"""

import argparse

import torch
from torchmetrics.image.fid import FrechetInceptionDistance
from torch.utils.data import DataLoader

from model import dit_s_2
from rf import RectifiedFlow
from data import get_cifar10_loader, unnormalize


@torch.no_grad()
def to_uint8(x):
    # FID metric expects uint8 images in [0, 255]
    return (unnormalize(x) * 255).clamp(0, 255).to(torch.uint8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_path", type=str, default="./checkpoints/ckpt.pt")
    p.add_argument("--data_root", type=str, default="./data")
    p.add_argument("--steps", type=int, nargs="+", default=[1, 2, 4, 8, 50])
    p.add_argument("--n_samples", type=int, default=5000,
                    help="5k is a reasonable budget for a resume project; full FID protocol uses 50k.")
    p.add_argument("--batch_size", type=int, default=250)
    p.add_argument("--cfg_scale", type=float, default=1.5)
    p.add_argument("--use_ema", action="store_true", default=True)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = dit_s_2(num_classes=10).to(device)
    ckpt = torch.load(args.ckpt_path, map_location=device)
    model.load_state_dict(ckpt["ema"] if args.use_ema else ckpt["model"])
    model.eval()
    rf = RectifiedFlow()

    real_loader = get_cifar10_loader(
        args.data_root, batch_size=args.batch_size, num_workers=4, train=True
    )

    results = {}
    for n_steps in args.steps:
        fid = FrechetInceptionDistance(feature=2048, normalize=False).to(device)

        # Real images
        n_real_seen = 0
        for x1, _ in real_loader:
            if n_real_seen >= args.n_samples:
                break
            x1 = x1.to(device)
            fid.update(to_uint8(x1), real=True)
            n_real_seen += x1.shape[0]

        # Fake images
        n_fake = 0
        while n_fake < args.n_samples:
            b = min(args.batch_size, args.n_samples - n_fake)
            y = torch.randint(0, 10, (b,), device=device)
            samples = rf.sample(model, (b, 3, 32, 32), y, device, num_steps=n_steps, cfg_scale=args.cfg_scale)
            fid.update(to_uint8(samples), real=False)
            n_fake += b

        score = fid.compute().item()
        results[n_steps] = score
        print(f"steps={n_steps:>3d}  FID={score:.2f}")

    print("\nSummary (paste into README):")
    for n_steps, score in sorted(results.items()):
        print(f"  {n_steps} steps -> FID {score:.2f}")


if __name__ == "__main__":
    main()
