"""
Task 1: Data Pipeline and Baseline CNN Development (FER2013)
PUSL3123 AI and Machine Learning - Assessment 2
"""

import json
import os
import random
import time
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class BaselineCNN(nn.Module):
    """
    Baseline Convolutional Neural Network for 48x48 grayscale facial expression images.
    Contains 3 convolutional blocks (Conv2d -> ReLU -> MaxPool2d) followed by
    2 fully connected layers.
    """

    def __init__(self, num_classes: int = 7) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 1 x 48 x 48 -> 32 x 24 x 24
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 2: 32 x 24 x 24 -> 64 x 12 x 12
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 3: 64 x 12 x 12 -> 128 x 6 x 6
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters in the model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def plot_class_distribution(
    train_counts: dict, val_counts: dict, test_counts: dict, class_names: list, save_path: str
) -> None:
    """Plot and save class distribution across train, validation, and test splits."""
    x = np.arange(len(class_names))
    width = 0.26

    train_vals = [train_counts[c] for c in class_names]
    val_vals = [val_counts[c] for c in class_names]
    test_vals = [test_counts[c] for c in class_names]

    fig, ax = plt.subplots(figsize=(10, 5))
    b1 = ax.bar(x - width, train_vals, width, label="Train (85%)", color="#2b5c8f")
    b2 = ax.bar(x, val_vals, width, label="Validation (15%)", color="#f39c12")
    b3 = ax.bar(x + width, test_vals, width, label="Test (Held-out)", color="#27ae60")

    ax.set_xlabel("Facial Expression Class", fontsize=11)
    ax.set_ylabel("Number of Images", fontsize=11)
    ax.set_title("FER2013 Class Distribution Across Dataset Partitions", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([c.capitalize() for c in class_names])
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_training_curves(history: dict, save_path: str) -> None:
    """Plot and save training and validation loss and accuracy curves."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    ax1.plot(epochs, history["train_loss"], marker="o", label="Train Loss", color="#2b5c8f")
    ax1.plot(epochs, history["val_loss"], marker="s", label="Validation Loss", color="#e74c3c")
    ax1.set_title("Training and Validation Loss", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2.plot(epochs, [a * 100 for a in history["train_acc"]], marker="o", label="Train Accuracy", color="#2b5c8f")
    ax2.plot(epochs, [a * 100 for a in history["val_acc"]], marker="s", label="Validation Accuracy", color="#27ae60")
    ax2.set_title("Training and Validation Accuracy", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_confusion_matrix(cm: np.ndarray, class_names: list, save_path: str) -> None:
    """Plot and save confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(8, 6.5))
    labels = [c.capitalize() for c in class_names]
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_title("Baseline CNN Confusion Matrix (Test Set)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def evaluate_model(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    """Evaluate model on a given DataLoader and return loss, predictions, and targets."""
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)
            outputs = model(images)
            loss = criterion(outputs, targets)
            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

    avg_loss = running_loss / len(loader.dataset)
    acc = accuracy_score(all_targets, all_preds)
    return avg_loss, acc, np.array(all_targets), np.array(all_preds)


def main() -> None:
    set_seed(42)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "FER2013")
    out_dir = os.path.join(base_dir, "task1_outputs")
    os.makedirs(out_dir, exist_ok=True)

    train_dir = os.path.join(data_dir, "train")
    test_dir = os.path.join(data_dir, "test")

    # Preprocessing: grayscale, 48x48 resize, tensor conversion, normalization to [-1, 1]
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((48, 48)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    full_train_dataset = datasets.ImageFolder(root=train_dir, transform=transform)
    test_dataset = datasets.ImageFolder(root=test_dir, transform=transform)
    class_names = full_train_dataset.classes

    # Preload datasets into memory to eliminate per-epoch disk I/O overhead on Windows
    print("Preloading FER2013 images into memory...", flush=True)
    t0 = time.time()
    train_images = torch.stack([img for img, _ in full_train_dataset])
    train_targets = torch.tensor(full_train_dataset.targets, dtype=torch.long)
    test_images = torch.stack([img for img, _ in test_dataset])
    test_targets = torch.tensor(test_dataset.targets, dtype=torch.long)
    print(f"Preloaded {len(train_images)} train and {len(test_images)} test images in {time.time() - t0:.1f}s.", flush=True)

    # Stratified 85% train / 15% validation split (keeping test set strictly separate)
    targets = train_targets.numpy()
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    train_idx, val_idx = next(splitter.split(np.zeros(len(targets)), targets))

    train_subset = TensorDataset(train_images[train_idx], train_targets[train_idx])
    val_subset = TensorDataset(train_images[val_idx], train_targets[val_idx])
    test_tensor_dataset = TensorDataset(test_images, test_targets)

    # Class counts
    train_counter = Counter(targets[train_idx])
    val_counter = Counter(targets[val_idx])
    test_counter = Counter(test_dataset.targets)

    train_counts = {class_names[i]: int(train_counter[i]) for i in range(len(class_names))}
    val_counts = {class_names[i]: int(val_counter[i]) for i in range(len(class_names))}
    test_counts = {class_names[i]: int(test_counter[i]) for i in range(len(class_names))}

    print("Class names:", class_names)
    print("Train counts:", train_counts, "Total:", len(train_subset))
    print("Val counts:  ", val_counts, "Total:", len(val_subset))
    print("Test counts: ", test_counts, "Total:", len(test_dataset))

    plot_class_distribution(
        train_counts,
        val_counts,
        test_counts,
        class_names,
        os.path.join(out_dir, "class_distribution.png"),
    )

    batch_size = 128
    epochs = 15
    learning_rate = 0.001

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_tensor_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = BaselineCNN(num_classes=len(class_names)).to(device)
    total_params = count_parameters(model)
    print(f"Baseline CNN trainable parameters: {total_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0
    best_model_path = os.path.join(out_dir, "baseline_cnn.pth")

    start_time = time.time()
    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_acc = correct / total

        val_loss, val_acc, _, _ = evaluate_model(model, val_loader, criterion, device)

        history["train_loss"].append(round(train_loss, 4))
        history["train_acc"].append(round(train_acc, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_acc"].append(round(val_acc, 4))

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_model_path)

        elapsed = time.time() - epoch_start
        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc*100:.2f}% | "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc*100:.2f}% ({elapsed:.1f}s)",
            flush=True,
        )

    total_time = time.time() - start_time
    print(f"\nTraining finished in {total_time:.1f}s. Best Val Acc: {best_val_acc*100:.2f}%")

    # Plot training & validation curves
    plot_training_curves(history, os.path.join(out_dir, "training_curves.png"))

    # Load best checkpoint and evaluate on held-out Test Set
    model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))
    test_loss, test_acc, y_true, y_pred = evaluate_model(model, test_loader, criterion, device)

    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    cls_report = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm, class_names, os.path.join(out_dir, "confusion_matrix.png"))

    print("\n--- Test Set Evaluation ---")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc*100:.2f}%")
    print(f"Macro Precision: {prec_macro*100:.2f}% | Macro Recall: {rec_macro*100:.2f}% | Macro F1: {f1_macro*100:.2f}%")
    print(
        f"Weighted Precision: {prec_weighted*100:.2f}% | Weighted Recall: {rec_weighted*100:.2f}% | Weighted F1: {f1_weighted*100:.2f}%"
    )
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

    results = {
        "dataset": {
            "class_names": class_names,
            "train_total": len(train_subset),
            "val_total": len(val_subset),
            "test_total": len(test_dataset),
            "train_counts": train_counts,
            "val_counts": val_counts,
            "test_counts": test_counts,
        },
        "hyperparameters": {
            "batch_size": batch_size,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "optimizer": "Adam",
            "loss_function": "CrossEntropyLoss",
            "image_size": "48x48 Grayscale",
            "normalization": "mean=0.5, std=0.5",
            "trainable_parameters": total_params,
            "device": str(device),
            "training_time_seconds": round(total_time, 2),
        },
        "history": history,
        "best_val_accuracy": round(best_val_acc, 4),
        "test_metrics": {
            "test_loss": round(test_loss, 4),
            "test_accuracy": round(test_acc, 4),
            "macro_precision": round(float(prec_macro), 4),
            "macro_recall": round(float(rec_macro), 4),
            "macro_f1": round(float(f1_macro), 4),
            "weighted_precision": round(float(prec_weighted), 4),
            "weighted_recall": round(float(rec_weighted), 4),
            "weighted_f1": round(float(f1_weighted), 4),
            "per_class": cls_report,
            "confusion_matrix": cm.tolist(),
        },
    }

    metrics_path = os.path.join(out_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved metrics and outputs to: {out_dir}")


if __name__ == "__main__":
    main()
