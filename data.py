import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_cifar10_loader(root="./data", batch_size=256, num_workers=4, train=True):
    # Rectified flow expects x1 (data) roughly matched in scale to x0 ~ N(0,1),
    # so normalize images to [-1, 1] rather than [0, 1].
    tf = transforms.Compose([
        transforms.RandomHorizontalFlip() if train else transforms.Lambda(lambda x: x),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    ds = datasets.CIFAR10(root=root, train=train, download=True, transform=tf)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=train,
        persistent_workers=num_workers > 0,
    )
    return loader


def unnormalize(x):
    # [-1, 1] -> [0, 1] for saving/viewing images
    return (x.clamp(-1, 1) + 1) / 2
