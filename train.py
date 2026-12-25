"""
Training entry point for RF-DiT on CIFAR-10.

Built for interrupted compute (Kaggle kills sessions at ~9 h): the script checkpoints every
--ckpt_every steps and always resumes from --ckpt_path when it exists, so the exact same
command works for the first run and for every resume.

Usage (first run and every resume):
    python train.py --total_steps 30000 --batch_size 128 --amp --ckpt_path checkpoints/ckpt.pt

Quick end-to-end check on CPU, no download (tiny model, random data):
    python train.py --smoke_test --ckpt_path /tmp/smoke.pt
"""

import argparse
import copy
import math
import os
import time

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset

from data import get_cifar10_loader
from model import MODEL_CONFIGS, build_model
from rf import RectifiedFlow


@torch.no_grad()
def update_ema(ema_model, model, decay):
    ema_params = dict(ema_model.named_parameters())
    for name, param in model.named_parameters():
        ema_params[name].mul_(decay).add_(param.detach(), alpha=1 - decay)


def ema_decay_at(step, max_decay, warmup):
    """Constant decay, or with warmup min(max_decay, (1 + step) / (10 + step)).

    Warmup keeps the EMA from carrying the random initialization: with a constant 0.9999,
    0.9999 ** 30000 ~ 5% of the EMA weights are still the initial weights after 30k steps.
    """
    return min(max_decay, (1 + step) / (10 + step)) if warmup else max_decay


def cosine_lr_factor(step, warmup_steps, total_steps):
    """Linear warmup, then cosine decay from 1 to 0."""
    if step < warmup_steps:
        return step / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def amp_settings(enabled, device):
    """Pick the mixed-precision dtype: bf16 where the GPU supports it, else fp16 with loss scaling."""
    if not enabled or device != "cuda":
        return False, torch.float32, None
    try:
        native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)  # T4 / P100 only emulate bf16
    except TypeError:  # older torch has no including_emulation argument
        native_bf16 = torch.cuda.is_bf16_supported()
    if native_bf16:
        return True, torch.bfloat16, None  # bf16 has fp32's exponent range: no loss scaling needed
    return True, torch.float16, torch.amp.GradScaler("cuda")  # e.g. Kaggle T4 / P100


def save_checkpoint(path, model, ema_model, optimizer, scaler, step, args):
    tmp_path = path + ".tmp"
    torch.save(
        {
            "model": model.state_dict(),
            "ema": ema_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "step": step,  # number of optimizer updates completed
            "model_name": args.model,
            "args": vars(args),
        },
        tmp_path,
    )
    os.replace(tmp_path, path)  # atomic: a session killed mid-write cannot corrupt the checkpoint


def random_loader(batch_size, n=64):
    """Random 'images' in [-1, 1] and labels: lets the full loop run without CIFAR-10."""
    x = torch.rand(n, 3, 32, 32) * 2 - 1
    y = torch.randint(0, 10, (n,))
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=True, drop_last=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=str, default="DiT-S/2", choices=sorted(MODEL_CONFIGS))
    p.add_argument("--data_root", type=str, default="./data")
    p.add_argument("--ckpt_path", type=str, default="./checkpoints/ckpt.pt")
    p.add_argument("--total_steps", type=int, default=300_000)
    p.add_argument("--batch_size", type=int, default=256, help="Micro-batch size per forward/backward pass.")
    p.add_argument(
        "--grad_accum",
        type=int,
        default=1,
        help="Micro-batches per update (effective batch = batch_size x grad_accum).",
    )
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup_steps", type=int, default=1000)
    p.add_argument("--ema_decay", type=float, default=0.9999)
    p.add_argument(
        "--ema_warmup",
        action="store_true",
        help="Ramp the EMA decay up from 0 (recommended for short runs; the reported run did not use it).",
    )
    p.add_argument("--ckpt_every", type=int, default=1000)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--amp", action="store_true", help="Mixed precision on CUDA (bf16 if supported, else fp16).")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb_project", type=str, default="rf-dit-cifar10")
    p.add_argument(
        "--time_budget_hours",
        type=float,
        default=8.5,
        help="Checkpoint and exit cleanly after this long (before Kaggle kills the session).",
    )
    p.add_argument(
        "--smoke_test",
        action="store_true",
        help="Tiny model, random data, a few steps: checks the whole loop in seconds.",
    )
    args = p.parse_args(argv)
    if args.smoke_test:
        args.model, args.total_steps, args.batch_size = "DiT-tiny", 6, 8
        args.warmup_steps, args.ckpt_every, args.log_every, args.num_workers = 2, 3, 1, 0
    return args


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    ckpt_dir = os.path.dirname(args.ckpt_path)
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = build_model(args.model, num_classes=10).to(device)
    ema_model = copy.deepcopy(model).requires_grad_(False)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    use_amp, amp_dtype, scaler = amp_settings(args.amp, device)
    rf = RectifiedFlow()

    step = 0
    if os.path.exists(args.ckpt_path):
        ckpt = torch.load(args.ckpt_path, map_location=device)
        if ckpt.get("model_name", "DiT-S/2") != args.model:
            raise ValueError(f"Checkpoint holds {ckpt.get('model_name', 'DiT-S/2')}, not {args.model}")
        model.load_state_dict(ckpt["model"])
        ema_model.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if scaler is not None and ckpt.get("scaler"):
            scaler.load_state_dict(ckpt["scaler"])
        step = ckpt["step"]
        # Reseed per resume: the seed alone would replay the first session's data order, noise and t.
        torch.manual_seed(args.seed + step)
        print(f"Resumed from {args.ckpt_path} at step {step}")
    else:
        print("No checkpoint found, starting from scratch.")

    if args.smoke_test:
        loader = random_loader(args.batch_size)
    else:
        loader = get_cifar10_loader(
            args.data_root, batch_size=args.batch_size, num_workers=args.num_workers, train=True
        )

    if args.wandb:
        import wandb

        wandb.init(project=args.wandb_project, resume="allow", id="rf-dit-cifar10-run")
        wandb.config.update(vars(args), allow_val_change=True)

    t_start = time.time()
    data_iter = iter(loader)
    while step < args.total_steps:
        elapsed_h = (time.time() - t_start) / 3600
        if elapsed_h > args.time_budget_hours:
            print(f"Hit time budget ({args.time_budget_hours} h), checkpointing and exiting cleanly.")
            break

        lr = args.lr * cosine_lr_factor(step, args.warmup_steps, args.total_steps)
        for g in optimizer.param_groups:
            g["lr"] = lr

        # One optimizer update = grad_accum micro-batches of batch_size (effective batch = their product).
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _ in range(args.grad_accum):
            try:
                x1, y = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                x1, y = next(data_iter)
            x1, y = x1.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                loss = rf.loss(model, x1, y) / args.grad_accum
            (scaler.scale(loss) if scaler is not None else loss).backward()
            loss_sum += loss.item()
        loss = torch.tensor(loss_sum)

        if scaler is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        update_ema(ema_model, model, ema_decay_at(step, args.ema_decay, args.ema_warmup))
        step += 1  # `step` now counts completed updates

        if step % args.log_every == 0:
            print(f"step {step:>7d} | loss {loss.item():.4f} | lr {lr:.2e} | elapsed {elapsed_h:.2f}h")
            if args.wandb:
                wandb.log({"loss": loss.item(), "lr": lr}, step=step)
        if step % args.ckpt_every == 0:
            save_checkpoint(args.ckpt_path, model, ema_model, optimizer, scaler, step, args)

    save_checkpoint(args.ckpt_path, model, ema_model, optimizer, scaler, step, args)
    print(f"Done. Step {step}. Checkpoint saved to {args.ckpt_path}")


if __name__ == "__main__":
    main()
