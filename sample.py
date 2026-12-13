"""
Generate sample grids from a trained checkpoint, sweeping the number of Euler steps.

Every grid uses the same starting noise and the same labels (one row per class), so a cell at
1 step and the same cell at 50 steps differ only in the number of integration steps.

Usage:
    python sample.py --ckpt_path checkpoints/ckpt.pt --steps 1 2 4 8 50 --cfg_scale 1.5
"""

import argparse
import os

import torch
from torchvision.utils import make_grid, save_image

from data import unnormalize
from model import load_model_from_checkpoint
from rf import RectifiedFlow


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_path", type=str, default="./checkpoints/ckpt.pt")
    p.add_argument("--out_dir", type=str, default="./samples")
    p.add_argument("--steps", type=int, nargs="+", default=[1, 2, 4, 8, 50])
    p.add_argument("--cfg_scale", type=float, default=1.5)
    p.add_argument("--n_per_class", type=int, default=8)
    p.add_argument("--no_ema", action="store_true", help="Sample from the raw weights instead of the EMA weights.")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model_from_checkpoint(args.ckpt_path, device, use_ema=not args.no_ema)
    rf = RectifiedFlow()

    y = torch.arange(10, device=device).repeat_interleave(args.n_per_class)
    noise = torch.randn(len(y), 3, 32, 32, generator=torch.Generator().manual_seed(args.seed))

    for n_steps in args.steps:
        samples = rf.sample(model, noise.shape, y, device, num_steps=n_steps, cfg_scale=args.cfg_scale, x_init=noise)
        out_path = os.path.join(args.out_dir, f"steps_{n_steps:03d}.png")
        save_image(make_grid(unnormalize(samples), nrow=args.n_per_class), out_path)
        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
