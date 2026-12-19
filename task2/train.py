"""Shared deterministic train/validation loop. This module never loads test data."""
from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from torch import nn
from torch.utils.data import DataLoader

from task2.data import CLASS_NAMES, load_fer2013
from task2.models import FER2013CNN


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module,
           device: torch.device, optimizer: torch.optim.Optimizer | None = None) -> dict[str, Any]:
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    actual: list[int] = []
    predicted: list[int] = []
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * labels.size(0)
            actual.extend(labels.cpu().tolist())
            predicted.extend(logits.argmax(1).cpu().tolist())
    return {"loss": loss_sum / len(loader.dataset),
            "accuracy": accuracy_score(actual, predicted),
            "macro_f1": f1_score(actual, predicted, average="macro", zero_division=0),
            "macro_precision": precision_score(actual, predicted, average="macro", zero_division=0),
            "macro_recall": recall_score(actual, predicted, average="macro", zero_division=0),
            "actual": actual, "predicted": predicted}


def run_training(config: dict[str, Any], output_dir: str | Path) -> dict[str, Any]:
    seed = int(config.get("seed", 42))
    seed_everything(seed)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    train_set, val_set, _, _ = load_fer2013(
        seed=seed, augmentation=bool(config.get("augmentation", False))
    )
    workers = int(config.get("num_workers", 0))
    train_loader = DataLoader(train_set, batch_size=int(config.get("batch_size", 128)),
                              shuffle=True, num_workers=workers,
                              pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_set, batch_size=int(config.get("batch_size", 128)),
                            shuffle=False, num_workers=workers,
                            pin_memory=torch.cuda.is_available())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FER2013CNN(
        bool(config.get("batch_norm", False)),
        float(config.get("dropout", 0.0)),
        double_conv=bool(config.get("double_conv", False)),
        global_avg_pool=bool(config.get("global_avg_pool", False)),
    ).to(device)
    weights = None
    if config.get("class_weighted", False):
        from collections import Counter
        counts = Counter(train_set.dataset.samples[i][1] for i in train_set.indices)
        weights = torch.tensor([len(train_set) / (len(CLASS_NAMES) * counts[i])
                                for i in range(len(CLASS_NAMES))], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(
        weight=weights, label_smoothing=float(config.get("label_smoothing", 0.0))
    )
    optimizer_name = str(config.get("optimizer", "adam")).lower()
    optimizer_cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW,
                     "sgd": torch.optim.SGD}.get(optimizer_name)
    if optimizer_cls is None:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")
    optimizer = optimizer_cls(model.parameters(), lr=float(config.get("learning_rate", 1e-3)),
                              weight_decay=float(config.get("weight_decay", 0.0)))
    epochs = int(config.get("epochs", 15))
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        if config.get("scheduler") == "cosine"
        else None
    )
    history: list[dict[str, float]] = []
    best_f1, best_loss, best_epoch = -1.0, float("inf"), 0
    best_predictions: dict[str, Any] | None = None
    started = time.time()
    for epoch in range(1, epochs + 1):
        train_metrics = _epoch(model, train_loader, criterion, device, optimizer)
        if scheduler is not None:
            scheduler.step()
        val_metrics = _epoch(model, val_loader, criterion, device)
        record = {"epoch": epoch, "train_loss": train_metrics["loss"],
                  "train_accuracy": train_metrics["accuracy"], "val_loss": val_metrics["loss"],
                  "val_accuracy": val_metrics["accuracy"], "val_macro_f1": val_metrics["macro_f1"],
                  "val_macro_precision": val_metrics["macro_precision"],
                  "val_macro_recall": val_metrics["macro_recall"]}
        history.append(record)
        if val_metrics["macro_f1"] > best_f1 or (
                val_metrics["macro_f1"] == best_f1 and val_metrics["loss"] < best_loss):
            best_f1, best_loss, best_epoch = val_metrics["macro_f1"], val_metrics["loss"], epoch
            best_predictions = {"actual": val_metrics["actual"], "predicted": val_metrics["predicted"]}
            torch.save({"model_state": model.state_dict(), "config": config,
                        "class_names": list(CLASS_NAMES), "epoch": epoch,
                        "val_macro_f1": best_f1, "val_loss": best_loss}, out / "best.pt")
        print(f"{config.get('name', out.name)} epoch {epoch}: train_loss={record['train_loss']:.4f} "
              f"val_loss={record['val_loss']:.4f} val_macro_f1={record['val_macro_f1']:.4f}")
    elapsed = time.time() - started
    (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    metrics = {"name": config.get("name", out.name), "seed": seed, "device": str(device),
               "best_epoch": best_epoch, "val_macro_f1": best_f1, "val_loss": best_loss,
               "val_accuracy": max((r["val_accuracy"] for r in history if r["epoch"] == best_epoch), default=0),
               "val_macro_precision": max((r["val_macro_precision"] for r in history if r["epoch"] == best_epoch), default=0),
               "val_macro_recall": max((r["val_macro_recall"] for r in history if r["epoch"] == best_epoch), default=0),
               "elapsed_seconds": elapsed, "checkpoint": "best.pt"}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _save_plots(history, best_predictions, out)
    return metrics


def _save_plots(history: list[dict[str, float]], predictions: dict[str, Any] | None,
                output_dir: Path) -> None:
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="validation")
    axes[0].set(title="Loss", xlabel="Epoch"); axes[0].legend()
    axes[1].plot(epochs, [row["train_accuracy"] for row in history], label="train")
    axes[1].plot(epochs, [row["val_accuracy"] for row in history], label="validation")
    axes[1].set(title="Accuracy", xlabel="Epoch"); axes[1].legend()
    fig.tight_layout(); fig.savefig(output_dir / "curves.png", dpi=150); plt.close(fig)
    if predictions:
        cm = confusion_matrix(predictions["actual"], predictions["predicted"], labels=range(len(CLASS_NAMES)))
        fig, ax = plt.subplots(figsize=(7, 6)); image = ax.imshow(cm, cmap="Blues")
        ax.set(xticks=range(len(CLASS_NAMES)), yticks=range(len(CLASS_NAMES)),
               xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, xlabel="Predicted", ylabel="True",
               title="Best validation confusion matrix")
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right"); fig.colorbar(image, ax=ax)
        fig.tight_layout(); fig.savefig(output_dir / "validation_confusion.png", dpi=150); plt.close(fig)
