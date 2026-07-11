"""
Training entry point for RF-DiT on CIFAR-10.

Designed for Kaggle: sessions get killed at ~9h, so this script ALWAYS checkpoints
frequently and ALWAYS tries to resume from the last checkpoint at startup. Just
re-run the same command in a new session and it picks up where it left off.

Usage (first run and every resume - identical command):
    python train.py --total_steps 300000 --batch_size 256 --amp

Recommended Kaggle flow:
    1. Start session, run this. It'll checkpoint to /kaggle/working/checkpoints every
       --ckpt_every steps.
    2. When the session is about to expire (or expires), your last checkpoint is safe
       in /kaggle/working (make sure that's your *output* dir, which persists across
       committed sessions -- or copy checkpoints to a Kaggle Dataset periodically so
       they survive even if a session crashes without committing).
    3. Start a new session, mount the checkpoint (as input dataset or from /kaggle/working
       if same session line), run the exact same command -> resumes automatically.
"""

import argparse
import copy
import os
import time

import torch
from torch.optim import AdamW

from model import dit_s_2
from rf import RectifiedFlow
from data import get_cifar10_loader, unnormalize


def update_ema(ema_model, model, decay=0.9999):
    ema_params = dict(ema_model.named_parameters())
    for name, param in model.named_parameters():
        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)


def save_checkpoint(path, model, ema_model, optimizer, step, args):
    tmp_path = path + ".tmp"
    torch.save(
        {
            "model": model.state_dict(),
            "ema": ema_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "args": vars(args),
        },
        tmp_path,
    )
    os.replace(tmp_path, path)  # atomic-ish, avoids corrupt ckpt if killed mid-write


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, default="./data")
    p.add_argument("--ckpt_dir", type=str, default="./checkpoints")
    p.add_argument("--ckpt_path", type=str, default="./checkpoints/ckpt.pt")
    p.add_argument("--total_steps", type=int, default=300_000)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup_steps", type=int, default=1000)
    p.add_argument("--ema_decay", type=float, default=0.9999)
    p.add_argument("--ckpt_every", type=int, default=1000)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb_project", type=str, default="rf-dit-cifar10")
    p.add_argument("--time_budget_hours", type=float, default=8.5,
                    help="Safety exit before Kaggle kills the session mid-checkpoint.")
    args = p.parse_args()

    os.makedirs(args.ckpt_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = dit_s_2(num_classes=10).to(device)
    ema_model = copy.deepcopy(model).to(device)
    for p_ in ema_model.parameters():
        p_.requires_grad_(False)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    rf = RectifiedFlow()

    start_step = 0
    if os.path.exists(args.ckpt_path):
        print(f"Resuming from {args.ckpt_path}")
        ckpt = torch.load(args.ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        ema_model.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"]
        print(f"Resumed at step {start_step}")
    else:
        print("No checkpoint found, starting from scratch.")

    loader = get_cifar10_loader(
        args.data_root, batch_size=args.batch_size, num_workers=args.num_workers, train=True
    )

    def cosine_lr(step):
        if step < args.warmup_steps:
            return step / max(1, args.warmup_steps)
        progress = (step - args.warmup_steps) / max(1, args.total_steps - args.warmup_steps)
        return 0.5 * (1 + torch.cos(torch.tensor(progress * 3.14159265)).item())

    if args.wandb:
        import wandb
        wandb.init(project=args.wandb_project, resume="allow", id="rf-dit-cifar10-run")
        wandb.config.update(vars(args), allow_val_change=True)

    # Using bf16 autocast (not fp16), so no GradScaler needed -- bf16 has the same
    # exponent range as fp32 and doesn't underflow the way fp16 does. Simpler and safer.
    step = start_step
    t_start = time.time()
    data_iter = iter(loader)

    while step < args.total_steps:
        elapsed_h = (time.time() - t_start) / 3600
        if elapsed_h > args.time_budget_hours:
            print(f"Hit time budget ({args.time_budget_hours}h), checkpointing and exiting cleanly.")
            save_checkpoint(args.ckpt_path, model, ema_model, optimizer, step, args)
            break

        try:
            x1, y = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            x1, y = next(data_iter)

        x1, y = x1.to(device, non_blocking=True), y.to(device, non_blocking=True)

        lr = args.lr * cosine_lr(step)
        for g in optimizer.param_groups:
            g["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=args.amp, dtype=torch.bfloat16):
            loss = rf.loss(model, x1, y)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        update_ema(ema_model, model, args.ema_decay)

        if step % args.log_every == 0:
            print(f"step {step:>7d} | loss {loss.item():.4f} | lr {lr:.2e} | elapsed {elapsed_h:.2f}h")
            if args.wandb:
                wandb.log({"loss": loss.item(), "lr": lr, "step": step})

        if step % args.ckpt_every == 0 and step > start_step:
            save_checkpoint(args.ckpt_path, model, ema_model, optimizer, step, args)

        step += 1

    save_checkpoint(args.ckpt_path, model, ema_model, optimizer, step, args)
    print(f"Done. Final step {step}. Checkpoint saved to {args.ckpt_path}")


if __name__ == "__main__":
    main()
