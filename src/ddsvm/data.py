from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


@dataclass(frozen=True)
class LoaderBundle:
    train: DataLoader
    test: DataLoader
    num_classes: int


def build_loaders(
    dataset: str,
    data_root: Path,
    batch_size: int,
    num_workers: int,
    reduced_fraction: float | None,
    seed: int,
    subset_rng: str = "legacy",
) -> LoaderBundle:
    dataset = dataset.lower()
    train_set, test_set, num_classes = _build_dataset(dataset, data_root)
    if reduced_fraction is not None:
        train_set = _random_subset(train_set, reduced_fraction, seed, subset_rng)

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=_worker_init_fn(seed),
        generator=_loader_generator(seed),
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=_worker_init_fn(seed),
    )
    return LoaderBundle(train_loader, test_loader, num_classes)


def _build_dataset(dataset: str, root: Path):
    if dataset in {"cifar10", "cifar100"}:
        mean = (0.4914, 0.4822, 0.4465) if dataset == "cifar10" else (0.5071, 0.4867, 0.4408)
        std = (0.2023, 0.1994, 0.2010) if dataset == "cifar10" else (0.2675, 0.2565, 0.2761)
        train_tf = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
        test_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
        cls = datasets.CIFAR10 if dataset == "cifar10" else datasets.CIFAR100
        num_classes = 10 if dataset == "cifar10" else 100
        return (
            cls(root=root, train=True, download=True, transform=train_tf),
            cls(root=root, train=False, download=True, transform=test_tf),
            num_classes,
        )

    if dataset == "svhn":
        mean = (0.4377, 0.4438, 0.4728)
        std = (0.1980, 0.2010, 0.1970)
        tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
        return (
            datasets.SVHN(root=root, split="train", download=True, transform=tf),
            datasets.SVHN(root=root, split="test", download=True, transform=tf),
            10,
        )

    if dataset == "stl10":
        mean = (0.4467, 0.4398, 0.4066)
        std = (0.2241, 0.2215, 0.2239)
        train_tf = transforms.Compose(
            [
                transforms.RandomCrop(96, padding=12),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
        test_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
        return (
            datasets.STL10(root=root, split="train", download=True, transform=train_tf),
            datasets.STL10(root=root, split="test", download=True, transform=test_tf),
            10,
        )

    raise ValueError(f"unsupported dataset: {dataset}")


def _random_subset(dataset, fraction: float, seed: int, subset_rng: str) -> Subset:
    if not (0 < fraction <= 1):
        raise ValueError("reduced_fraction must be in (0, 1]")

    subset_size = int(len(dataset) * fraction)
    if subset_rng == "legacy":
        rng_state = np.random.get_state()
        np.random.seed(seed)
        selected = np.random.choice(len(dataset), size=subset_size, replace=False).tolist()
        np.random.set_state(rng_state)
    elif subset_rng == "default":
        rng = np.random.default_rng(seed)
        selected = rng.choice(len(dataset), size=subset_size, replace=False).tolist()
    else:
        raise ValueError("subset_rng must be 'legacy' or 'default'")
    return Subset(dataset, selected)


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _loader_generator(seed: int) -> torch.Generator:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def _worker_init_fn(seed: int):
    def init(worker_id: int) -> None:
        np.random.seed(seed + worker_id)
        torch.manual_seed(seed + worker_id)

    return init
