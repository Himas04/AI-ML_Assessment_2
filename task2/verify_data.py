"""Print dataset, split, image-shape, and class-mapping checks."""

from __future__ import annotations

from task2.data import CLASS_NAMES, class_distribution, load_fer2013


def main() -> None:
    train, validation, test, class_to_idx = load_fer2013()
    image, label = train[0]
    print(f"Class mapping: {class_to_idx}")
    print(f"Expected class order: {list(CLASS_NAMES)}")
    print(f"Full training folder: {len(train) + len(validation):,} images")
    print(f"Training split: {len(train):,} images; class counts: {class_distribution(train)}")
    print(f"Validation split: {len(validation):,} images; class counts: {class_distribution(validation)}")
    print(f"Test folder (separate): {len(test):,} images; class counts: {class_distribution(test)}")
    print(f"Transformed training image shape: {tuple(image.shape)}; label index: {label}")
    print("Split artifact: splits/fer2013_seed42.npz")


if __name__ == "__main__":
    main()
