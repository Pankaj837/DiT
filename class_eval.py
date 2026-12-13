"""
Class-conditioning accuracy: does a generated image actually look like the class it was asked for?

1. Train a small CNN classifier on real CIFAR-10 (default 5 epochs) and report its test accuracy.
2. Generate --n_per_class samples for every class with the trained DiT.
3. Report the fraction of samples the classifier assigns to the requested class, overall and per class
   (chance level is 10%).

Usage:
    python class_eval.py --ckpt_path checkpoints/ckpt.pt --n_per_class 100 --steps 50 --cfg_scale 1.5
"""

import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F

from data import get_cifar10_loader
from model import load_model_from_checkpoint
from rf import RectifiedFlow

CLASSES = ["plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


class SmallCNN(nn.Module):
    """A compact VGG-style classifier for 32x32 images in [-1, 1]."""

    def __init__(self, num_classes=10):
        super().__init__()

        def block(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=1),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.Conv2d(c_out, c_out, 3, padding=1),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(3, 64), block(64, 128), block(128, 256))
        self.head = nn.Linear(256, num_classes)

    def forward(self, x):
        return self.head(self.features(x).mean(dim=(2, 3)))


@torch.no_grad()
def accuracy(classifier, x, y):
    """Fraction of `x` the classifier assigns to labels `y`, plus the per-sample hits."""
    hits = classifier(x).argmax(dim=1) == y
    return hits.float().mean().item(), hits


def per_class_accuracy(hits, y, num_classes=10):
    return [hits[y == c].float().mean().item() for c in range(num_classes)]


def train_classifier(data_root, epochs, device, num_workers, seed):
    torch.manual_seed(seed)
    model = SmallCNN().to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4, nesterov=True)
    train_loader = get_cifar10_loader(data_root, batch_size=128, num_workers=num_workers, train=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.05, total_steps=epochs * len(train_loader))
    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        print(f"classifier epoch {epoch + 1}/{epochs} done (last batch loss {loss.item():.3f})")

    model.eval()
    test_loader = get_cifar10_loader(data_root, batch_size=500, num_workers=num_workers, train=False)
    correct = total = 0
    with torch.no_grad():
        for x, y in test_loader:
            correct += (model(x.to(device)).argmax(1) == y.to(device)).sum().item()
            total += y.numel()
    print(f"classifier test accuracy on real CIFAR-10: {correct / total:.1%}")
    return model


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_path", type=str, default="./checkpoints/ckpt.pt")
    p.add_argument("--data_root", type=str, default="./data")
    p.add_argument("--classifier_epochs", type=int, default=5)
    p.add_argument("--n_per_class", type=int, default=100)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--cfg_scale", type=float, default=1.5)
    p.add_argument("--batch_size", type=int, default=250)
    p.add_argument("--no_ema", action="store_true")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    classifier = train_classifier(args.data_root, args.classifier_epochs, device, args.num_workers, args.seed)
    model = load_model_from_checkpoint(args.ckpt_path, device, use_ema=not args.no_ema)
    rf = RectifiedFlow()

    gen = torch.Generator().manual_seed(args.seed)
    y_all = torch.arange(10).repeat_interleave(args.n_per_class)
    hits_all = []
    for i in range(0, len(y_all), args.batch_size):
        y = y_all[i : i + args.batch_size].to(device)
        noise = torch.randn(len(y), 3, 32, 32, generator=gen)
        x = rf.sample(model, noise.shape, y, device, num_steps=args.steps, cfg_scale=args.cfg_scale, x_init=noise)
        hits_all.append(accuracy(classifier, x.clamp(-1, 1), y)[1].cpu())
    hits = torch.cat(hits_all)

    print(f"\nOverall: {hits.float().mean().item():.1%} ({hits.sum().item()}/{len(hits)}), chance 10%\n")
    print("| Class | Accuracy |\n| ----- | -------- |")
    for name, acc in sorted(zip(CLASSES, per_class_accuracy(hits, y_all), strict=True), key=lambda r: -r[1]):
        print(f"| {name} | {acc:.1%} |")


if __name__ == "__main__":
    main()
