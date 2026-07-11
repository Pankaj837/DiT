"""
Generate sample grids from a trained checkpoint, sweeping the number of Euler
integration steps. This IS the headline result for the writeup: show that RF
degrades gracefully from 50 steps down to 1-2 steps, unlike a typical DDPM model.

Usage:
    python sample.py --ckpt_path checkpoints/ckpt.pt --steps 1 2 4 8 50 --cfg_scale 2.0
"""

import argparse
import os

import torch
from torchvision.utils import make_grid, save_image

from model import dit_s_2
from rf import RectifiedFlow
from data import unnormalize


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_path", type=str, default="./checkpoints/ckpt.pt")
    p.add_argument("--out_dir", type=str, default="./samples")
    p.add_argument("--steps", type=int, nargs="+", default=[1, 2, 4, 8, 50])
    p.add_argument("--cfg_scale", type=float, default=1.5)
    p.add_argument("--n_per_class", type=int, default=8)
    p.add_argument("--use_ema", action="store_true", default=True)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = dit_s_2(num_classes=10).to(device)
    ckpt = torch.load(args.ckpt_path, map_location=device)
    model.load_state_dict(ckpt["ema"] if args.use_ema else ckpt["model"])
    model.eval()

    rf = RectifiedFlow()

    # 10 classes x n_per_class, fixed labels so every step-count grid is directly comparable
    y = torch.arange(10, device=device).repeat_interleave(args.n_per_class)
    B = y.shape[0]

    # Fix the initial noise across step counts too -- isolates the effect of step count
    # from the effect of random seed.
    torch.manual_seed(0)
    x0_fixed = torch.randn(B, 3, 32, 32, device=device)

    for n_steps in args.steps:
        torch.manual_seed(0)  # reset so x0 draw inside sample() matches x0_fixed exactly
        samples = rf.sample(
            model, (B, 3, 32, 32), y, device, num_steps=n_steps, cfg_scale=args.cfg_scale
        )
        samples = unnormalize(samples)
        grid = make_grid(samples, nrow=args.n_per_class)
        out_path = os.path.join(args.out_dir, f"steps_{n_steps:03d}.png")
        save_image(grid, out_path)
        print(f"Saved {out_path}")

    print("Done. Compare samples/steps_*.png side by side for your writeup.")


if __name__ == "__main__":
    main()
