"""
trainer.py — Improved training engine for SER
"""

import os
import time
import logging
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix,
                              accuracy_score, f1_score)
from typing import Dict, Tuple, Optional
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)

EMOTION_NAMES = ["neutral", "happy", "sad", "angry"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─── Datasets ─────────────────────────────────────────────────────────────────
class SpectrogramDataset(Dataset):
    def __init__(self, specs: np.ndarray, labels: np.ndarray, augment: bool = False):
        if specs.ndim == 4 and specs.shape[-1] == 1:
            specs = specs.transpose(0, 3, 1, 2)
        self.specs  = torch.from_numpy(specs).float()
        self.labels = torch.from_numpy(labels).long()
        self.augment = augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        spec  = self.specs[idx].clone()
        label = self.labels[idx]
        if self.augment:
            spec = self._time_mask(spec)
            spec = self._freq_mask(spec)
            # Mixup-style noise injection
            if np.random.rand() < 0.3:
                spec = spec + 0.01 * torch.randn_like(spec)
        return spec, label

    @staticmethod
    def _time_mask(spec, max_t=30):
        t  = np.random.randint(5, max_t)
        t0 = np.random.randint(0, max(1, spec.shape[-1] - t))
        spec[:, :, t0:t0 + t] = spec.mean()
        return spec

    @staticmethod
    def _freq_mask(spec, max_f=15):
        f  = np.random.randint(5, max_f)
        f0 = np.random.randint(0, max(1, spec.shape[-2] - f))
        spec[:, f0:f0 + f, :] = spec.mean()
        return spec


class WaveformDataset(Dataset):
    def __init__(self, waveforms: np.ndarray, labels: np.ndarray,
                 target_sr: int = 16000, model_sr: int = 16000):
        self.waveforms = torch.from_numpy(waveforms).float()
        self.labels    = torch.from_numpy(labels).long()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.waveforms[idx], self.labels[idx]


# ─── DataLoaders ──────────────────────────────────────────────────────────────
def build_dataloaders(X, y, dataset_cls,
                      test_size=0.15, val_size=0.15,
                      batch_size=32, num_workers=0):
    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv,
        test_size=val_size / (1 - test_size),
        stratify=y_tv, random_state=42)

    # Weighted sampler — fix class imbalance
    counts  = np.bincount(y_train)
    weights = 1.0 / counts[y_train]
    sampler = WeightedRandomSampler(
        torch.from_numpy(weights).float(), len(y_train), replacement=True)

    train_ds = dataset_cls(X_train, y_train, augment=True)
    val_ds   = dataset_cls(X_val,   y_val,   augment=False)
    test_ds  = dataset_cls(X_test,  y_test,  augment=False)

    pin = DEVICE.type == "cuda"
    return {
        "train": DataLoader(train_ds, batch_size=batch_size, sampler=sampler,
                            num_workers=num_workers, pin_memory=pin),
        "val":   DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                            num_workers=num_workers),
        "test":  DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                            num_workers=num_workers),
        "sizes": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
        "y_train": y_train,
    }


# ─── Label Smoothing Loss ─────────────────────────────────────────────────────
class LabelSmoothingLoss(nn.Module):
    """Cross-entropy with label smoothing — prevents overconfidence."""
    def __init__(self, classes=4, smoothing=0.1, weight=None):
        super().__init__()
        self.smoothing = smoothing
        self.cls       = classes
        self.weight    = weight

    def forward(self, pred, target):
        confidence = 1.0 - self.smoothing
        smooth_val  = self.smoothing / (self.cls - 1)
        one_hot     = torch.full_like(pred, smooth_val)
        one_hot.scatter_(1, target.unsqueeze(1), confidence)
        log_prob = F.log_softmax(pred, dim=1)
        if self.weight is not None:
            w = self.weight[target].unsqueeze(1)
            loss = -(one_hot * log_prob * w).sum(dim=1).mean()
        else:
            loss = -(one_hot * log_prob).sum(dim=1).mean()
        return loss

import torch.nn.functional as F


# ─── Training / Evaluation ────────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, criterion, scheduler, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(inputs)
        loss   = criterion(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total_loss += loss.item() * len(labels)
        correct    += (logits.argmax(1) == labels).sum().item()
        total      += len(labels)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        logits = model(inputs)
        loss   = criterion(logits, labels)
        total_loss += loss.item() * len(labels)
        correct    += (logits.argmax(1) == labels).sum().item()
        total      += len(labels)
    return total_loss / total, correct / total


def train_model(model, dataloaders, model_name="model",
                epochs=100, lr=1e-3, patience=20,
                save_dir="models"):
    os.makedirs(save_dir, exist_ok=True)
    model = model.to(DEVICE)
    logger.info(f"Training '{model_name}' on {DEVICE} | lr={lr} | epochs={epochs}")

    # Class-weighted label-smoothing loss
    y_train = dataloaders["y_train"]
    counts  = np.bincount(y_train, minlength=4)
    weights = torch.tensor(1.0 / (counts + 1e-6), dtype=torch.float).to(DEVICE)
    criterion = LabelSmoothingLoss(classes=4, smoothing=0.1, weight=weights)

    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=1e-3, betas=(0.9, 0.999)
    )

    # OneCycleLR: warmup + cosine decay in one shot — much better than plain cosine
    steps_per_epoch = len(dataloaders["train"])
    scheduler = OneCycleLR(
        optimizer, max_lr=lr,
        total_steps=epochs * steps_per_epoch,
        pct_start=0.1,          # 10% warmup
        anneal_strategy="cos",
        div_factor=25.0,        # start lr = max_lr / 25
        final_div_factor=1e4,   # end lr = max_lr / 10000
    )

    history = {"train_loss": [], "val_loss": [],
               "train_acc":  [], "val_acc":  []}
    best_val_acc  = 0.0
    no_improve    = 0
    best_path     = os.path.join(save_dir, f"{model_name}_best.pt")

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_l, tr_a = train_one_epoch(
            model, dataloaders["train"], optimizer, criterion, scheduler, DEVICE)
        vl_l, vl_a = evaluate(
            model, dataloaders["val"],   criterion, DEVICE)

        history["train_loss"].append(tr_l)
        history["val_loss"].append(vl_l)
        history["train_acc"].append(tr_a)
        history["val_acc"].append(vl_a)

        elapsed = time.time() - t0
        logger.info(
            f"[{epoch:03d}/{epochs}] "
            f"train loss={tr_l:.4f} acc={tr_a:.3f} | "
            f"val loss={vl_l:.4f} acc={vl_a:.3f} | "
            f"{elapsed:.1f}s"
        )

        # Save on best VAL ACCURACY (more robust than val loss with smoothing)
        if vl_a > best_val_acc:
            best_val_acc = vl_a
            torch.save(model.state_dict(), best_path)
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info(f"Early stopping at epoch {epoch}. "
                             f"Best val acc: {best_val_acc:.4f}")
                break

    model.load_state_dict(torch.load(best_path, map_location=DEVICE))
    logger.info(f"Best model loaded ({best_val_acc:.4f} val acc) from {best_path}")
    history["best_path"] = best_path
    return history


@torch.no_grad()
def full_evaluation(model, test_loader, model_name="model", save_dir="outputs"):
    os.makedirs(save_dir, exist_ok=True)
    model.eval().to(DEVICE)

    all_preds, all_labels = [], []
    for inputs, labels in test_loader:
        logits = model(inputs.to(DEVICE))
        all_preds.extend(logits.argmax(1).cpu().numpy())
        all_labels.extend(labels.numpy())

    acc    = accuracy_score(all_labels, all_preds)
    f1     = f1_score(all_labels, all_preds, average="weighted")
    report = classification_report(all_labels, all_preds,
                                    target_names=EMOTION_NAMES, digits=4)
    cm     = confusion_matrix(all_labels, all_preds)

    logger.info(f"\n{'='*50}\n{model_name} Test Results\n{'='*50}")
    logger.info(f"Accuracy : {acc:.4f}  |  Weighted F1 : {f1:.4f}")
    logger.info(f"\n{report}")

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=EMOTION_NAMES, yticklabels=EMOTION_NAMES,
                ax=ax, linewidths=0.5)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"{model_name}\nAcc={acc:.3f}  F1={f1:.3f}")
    fig.tight_layout()
    cm_path = os.path.join(save_dir, f"{model_name}_confusion_matrix.png")
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    logger.info(f"Confusion matrix saved -> {cm_path}")

    return {"accuracy": acc, "f1": f1, "report": report,
            "confusion_matrix": cm, "cm_path": cm_path}


def plot_training_history(history, model_name="model", save_dir="outputs"):
    os.makedirs(save_dir, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(epochs, history["train_loss"], label="Train", color="#0d6efd")
    ax1.plot(epochs, history["val_loss"],   label="Val",   color="#dc3545")
    ax1.set_title(f"{model_name} - Loss")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(epochs, history["train_acc"], label="Train", color="#0d6efd")
    ax2.plot(epochs, history["val_acc"],   label="Val",   color="#dc3545")
    ax2.set_title(f"{model_name} - Accuracy")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy")
    ax2.legend(); ax2.grid(alpha=0.3)

    fig.tight_layout()
    path = os.path.join(save_dir, f"{model_name}_training_curves.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info(f"Training curves saved -> {path}")
    return path