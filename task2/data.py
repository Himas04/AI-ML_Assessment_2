"""FER2013 loading and reproducible Task 2 train/validation splitting."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, Subset
from torchvision import datasets, transforms


CLASS_NAMES = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")
EXPECTED_COUNTS = {"train": 28_709, "test": 7_178}
EXPECTED_CLASS_DISTRIBUTIONS = {
    "train": {
        "angry": 3_995,
        "disgust": 436,
        "fear": 4_097,
        "happy": 7_215,
        "neutral": 4_965,
        "sad": 4_830,
        "surprise": 3_171,
    },
    "test": {
        "angry": 958,
        "disgust": 111,
        "fear": 1_024,
        "happy": 1_774,
        "neutral": 1_233,
        "sad": 1_247,
        "surprise": 831,
    },
}
SPLIT_SEED = 42
SPLIT_FILENAME = "fer2013_seed42.npz"


def _transforms(augment: bool) -> transforms.Compose:
    steps: list[Any] = [transforms.Grayscale(num_output_channels=1), transforms.Resize((48, 48))]
    if augment:
        steps.extend((transforms.RandomHorizontalFlip(p=0.5), transforms.RandomRotation(degrees=10)))
    steps.extend((transforms.ToTensor(), transforms.Normalize(mean=(0.5,), std=(0.5,))))
    return transforms.Compose(steps)


def _check_dataset(dataset: datasets.ImageFolder, name: str) -> None:
    if tuple(dataset.classes) != CLASS_NAMES:
        raise ValueError(f"{name} classes are {dataset.classes}; expected {list(CLASS_NAMES)}")
    expected_mapping = {class_name: index for index, class_name in enumerate(CLASS_NAMES)}
    if dataset.class_to_idx != expected_mapping:
        raise ValueError(f"{name} class mapping is {dataset.class_to_idx}; expected {expected_mapping}")
    expected_total = EXPECTED_COUNTS[name]
    if len(dataset) != expected_total:
        raise ValueError(f"{name} contains {len(dataset)} images; expected {expected_total}")
    counts = Counter(label for _, label in dataset.samples)
    if sum(counts.values()) != expected_total or set(counts) != set(range(len(CLASS_NAMES))):
        raise ValueError(f"{name} class distribution is invalid: {dict(counts)}")
    distribution = {class_name: counts[index] for index, class_name in enumerate(CLASS_NAMES)}
    if distribution != EXPECTED_CLASS_DISTRIBUTIONS[name]:
        raise ValueError(
            f"{name} class distribution is {distribution}; "
            f"expected {EXPECTED_CLASS_DISTRIBUTIONS[name]}"
        )


def _load_or_create_split(
    labels: np.ndarray, split_path: Path, seed: int = SPLIT_SEED
) -> tuple[np.ndarray, np.ndarray]:
    if split_path.exists():
        with np.load(split_path, allow_pickle=False) as saved:
            train_indices = saved["train_indices"].astype(np.int64, copy=True)
            validation_indices = saved["validation_indices"].astype(np.int64, copy=True)
            saved_class_names = tuple(str(value) for value in saved["class_names"].tolist())
            saved_dataset_size = int(saved["dataset_size"].item())
            saved_seed = int(saved["seed"].item())
        if saved_class_names != CLASS_NAMES or saved_dataset_size != len(labels) or saved_seed != seed:
            raise ValueError(f"Saved split metadata does not match this dataset/seed: {split_path}")
        all_indices = np.concatenate((train_indices, validation_indices))
        if (len(all_indices) != len(labels) or len(np.unique(all_indices)) != len(labels)
                or all_indices.min(initial=0) < 0 or all_indices.max(initial=-1) >= len(labels)):
            raise ValueError(f"Saved split indices are incomplete, duplicated, or out of range: {split_path}")
        return train_indices, validation_indices

    indices = np.arange(len(labels), dtype=np.int64)
    train_indices, validation_indices = train_test_split(
        indices, test_size=0.15, random_state=seed, stratify=labels
    )
    split_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        split_path,
        train_indices=train_indices,
        validation_indices=validation_indices,
        class_names=np.asarray(CLASS_NAMES),
        dataset_size=np.asarray(len(labels)),
        seed=np.asarray(seed),
    )
    return train_indices, validation_indices


_TRAIN_IMAGE_CACHE: dict[Path, list[Image.Image]] = {}


class CachedImageDataset(Dataset):
    """In-memory PIL image dataset preserving ImageFolder attributes for fast CPU epochs."""

    def __init__(self, base: datasets.ImageFolder, images: list[Image.Image], transform: Any) -> None:
        self.samples = base.samples
        self.classes = base.classes
        self.class_to_idx = base.class_to_idx
        self.images = images
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[Any, int]:
        img = self.images[index]
        label = self.samples[index][1]
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def _get_cached_train_images(train_dir: Path, base_train: datasets.ImageFolder) -> list[Image.Image]:
    key = train_dir.resolve()
    if key not in _TRAIN_IMAGE_CACHE:
        images: list[Image.Image] = []
        for path, _ in base_train.samples:
            with Image.open(path) as img:
                images.append(img.convert("L"))
        _TRAIN_IMAGE_CACHE[key] = images
    return _TRAIN_IMAGE_CACHE[key]


def load_fer2013(
    data_root: str | Path | None = None,
    split_path: str | Path | None = None,
    seed: int = SPLIT_SEED,
    augmentation: bool = True,
) -> tuple[Subset, Subset, datasets.ImageFolder, dict[str, int]]:
    """Return augmented training subset, deterministic validation subset, separate test set, mapping."""
    repository_root = Path(__file__).resolve().parents[1]
    data_root = Path(data_root) if data_root is not None else repository_root / "FER2013"
    split_path = Path(split_path) if split_path is not None else repository_root / "splits" / SPLIT_FILENAME

    base_train = datasets.ImageFolder(data_root / "train", transform=_transforms(augment=False))
    test_dataset = datasets.ImageFolder(data_root / "test", transform=_transforms(augment=False))
    _check_dataset(base_train, "train")
    _check_dataset(test_dataset, "test")

    labels = np.asarray([label for _, label in base_train.samples], dtype=np.int64)
    train_indices, validation_indices = _load_or_create_split(labels, split_path, seed)
    cached_images = _get_cached_train_images(data_root / "train", base_train)
    augmented_train = CachedImageDataset(base_train, cached_images, transform=_transforms(augment=augmentation))
    deterministic_train = CachedImageDataset(base_train, cached_images, transform=_transforms(augment=False))
    train_subset = Subset(augmented_train, train_indices.tolist())
    validation_subset = Subset(deterministic_train, validation_indices.tolist())
    return train_subset, validation_subset, test_dataset, dict(base_train.class_to_idx)


def class_distribution(dataset: Any) -> dict[str, int]:
    """Count labels for an ImageFolder or a Subset wrapping one."""
    base = dataset
    indices = None
    while isinstance(base, Subset):
        indices = base.indices if indices is None else [indices[i] for i in base.indices]
        base = base.dataset
    labels = [base.samples[index][1] for index in indices] if indices is not None else [label for _, label in base.samples]
    counts = Counter(labels)
    return {name: counts.get(index, 0) for index, name in enumerate(CLASS_NAMES)}

