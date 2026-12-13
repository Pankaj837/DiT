import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_cifar10_loader(root="./data", batch_size=256, num_workers=4, train=True, augment=None, shuffle=None):
    """CIFAR-10 loader with images scaled to [-1, 1].

    Rectified Flow pairs data x1 with noise x0 ~ N(0, I), so the data is normalized to [-1, 1]
    rather than [0, 1]. `augment` (random horizontal flip) and `shuffle` default to `train`.
    """
    augment = train if augment is None else augment
    shuffle = train if shuffle is None else shuffle
    steps = [transforms.RandomHorizontalFlip()] if augment else []
    steps += [transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]
    ds = datasets.CIFAR10(root=root, train=train, download=True, transform=transforms.Compose(steps))
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=shuffle,
        persistent_workers=num_workers > 0,
    )


def unnormalize(x):
    """[-1, 1] -> [0, 1] for saving or viewing images."""
    return (x.clamp(-1, 1) + 1) / 2
