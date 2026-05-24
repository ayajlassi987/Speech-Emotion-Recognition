"""
visualize.py
============
Exploratory-data-analysis and result visualisation utilities.
"""

import os
import numpy as np
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from typing import Dict, Optional

EMOTION_COLORS = {
    "neutral": "#6c757d",
    "happy":   "#ffc107",
    "sad":     "#0d6efd",
    "angry":   "#dc3545",
}
EMOTION_NAMES = ["neutral", "happy", "sad", "angry"]
SAMPLE_RATE = 22050

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 11,
})


# ─── Dataset EDA ──────────────────────────────────────────────────────────────
def plot_class_distribution(df: pd.DataFrame, save_dir: str) -> str:
    counts = df["emotion"].value_counts().reindex(EMOTION_NAMES)
    colors = [EMOTION_COLORS[e] for e in counts.index]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(counts.index, counts.values, color=colors, edgecolor="white",
                  linewidth=1.5, width=0.6)
    for bar, v in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                str(v), ha="center", va="bottom", fontweight="bold")
    ax.set_title("Class Distribution — RAVDESS Dataset", fontsize=14, pad=12)
    ax.set_xlabel("Emotion"); ax.set_ylabel("Count")
    ax.set_ylim(0, counts.max() * 1.15)
    fig.tight_layout()
    path = os.path.join(save_dir, "class_distribution.png")
    fig.savefig(path, dpi=150); plt.close(fig)
    return path


def plot_duration_distribution(df: pd.DataFrame, save_dir: str) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Overall histogram
    axes[0].hist(df["duration"], bins=30, color="#0d6efd", edgecolor="white")
    axes[0].set_title("Audio Duration Distribution")
    axes[0].set_xlabel("Duration (s)"); axes[0].set_ylabel("Count")

    # Per-emotion boxplot
    data = [df[df["emotion"] == e]["duration"].values for e in EMOTION_NAMES]
    bp = axes[1].boxplot(data, labels=EMOTION_NAMES, patch_artist=True,
                          notch=True, medianprops={"color": "white", "linewidth": 2})
    for patch, e in zip(bp["boxes"], EMOTION_NAMES):
        patch.set_facecolor(EMOTION_COLORS[e])
    axes[1].set_title("Duration by Emotion")
    axes[1].set_xlabel("Emotion"); axes[1].set_ylabel("Duration (s)")

    fig.tight_layout()
    path = os.path.join(save_dir, "duration_distribution.png")
    fig.savefig(path, dpi=150); plt.close(fig)
    return path


# ─── Audio Feature Visualisation ──────────────────────────────────────────────
def plot_waveform_and_spectrogram(audio_path: str, emotion: str,
                                   save_dir: str) -> str:
    """4-panel: waveform, mel-spectrogram, MFCC, chroma."""
    y, sr = librosa.load(audio_path, sr=SAMPLE_RATE)
    color = EMOTION_COLORS.get(emotion, "#333")

    fig = plt.figure(figsize=(14, 8))
    gs = gridspec.GridSpec(2, 2, hspace=0.45, wspace=0.35)

    # ── Waveform ──────────────────────────────────────────────────────────────
    ax0 = fig.add_subplot(gs[0, 0])
    t = np.linspace(0, len(y) / sr, len(y))
    ax0.plot(t, y, color=color, linewidth=0.6, alpha=0.9)
    ax0.set_title("Waveform"); ax0.set_xlabel("Time (s)"); ax0.set_ylabel("Amplitude")

    # ── Mel-spectrogram ────────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 1])
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    log_mel = librosa.power_to_db(mel, ref=np.max)
    img1 = librosa.display.specshow(log_mel, sr=sr, x_axis="time",
                                     y_axis="mel", ax=ax1, cmap="magma")
    fig.colorbar(img1, ax=ax1, format="%+2.0f dB")
    ax1.set_title("Log-Mel Spectrogram")

    # ── MFCC ──────────────────────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1, 0])
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    img2 = librosa.display.specshow(mfcc, sr=sr, x_axis="time", ax=ax2, cmap="coolwarm")
    fig.colorbar(img2, ax=ax2)
    ax2.set_title("MFCC (40 coefficients)")

    # ── Chroma ────────────────────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 1])
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    img3 = librosa.display.specshow(chroma, sr=sr, x_axis="time",
                                     y_axis="chroma", ax=ax3, cmap="Greens")
    fig.colorbar(img3, ax=ax3)
    ax3.set_title("Chroma Features")

    fig.suptitle(f"Audio Features  —  Emotion: {emotion.upper()}",
                  fontsize=15, fontweight="bold", color=color)
    path = os.path.join(save_dir, f"features_{emotion}.png")
    fig.savefig(path, dpi=150); plt.close(fig)
    return path


def plot_all_emotion_spectrograms(df: pd.DataFrame, save_dir: str) -> str:
    """
    One row per emotion: waveform | mel-spectrogram.
    Uses a single representative sample per class.
    """
    fig, axes = plt.subplots(4, 2, figsize=(12, 14))
    fig.suptitle("Representative Spectrograms per Emotion",
                  fontsize=15, fontweight="bold", y=1.01)

    for row_idx, emotion in enumerate(EMOTION_NAMES):
        subset = df[df["emotion"] == emotion]
        if subset.empty:
            continue
        path = subset.sample(1, random_state=42).iloc[0]["path"]
        y, sr = librosa.load(path, sr=SAMPLE_RATE)
        color = EMOTION_COLORS[emotion]

        # waveform
        ax_wave = axes[row_idx, 0]
        t = np.linspace(0, len(y) / sr, len(y))
        ax_wave.plot(t, y, color=color, linewidth=0.6)
        ax_wave.set_title(f"{emotion.capitalize()} — Waveform", color=color,
                           fontweight="bold")
        ax_wave.set_xlabel("Time (s)"); ax_wave.set_ylabel("Amplitude")

        # mel-spectrogram
        ax_spec = axes[row_idx, 1]
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        log_mel = librosa.power_to_db(mel, ref=np.max)
        img = librosa.display.specshow(log_mel, sr=sr, x_axis="time",
                                        y_axis="mel", ax=ax_spec, cmap="magma")
        fig.colorbar(img, ax=ax_spec, format="%+2.0f dB")
        ax_spec.set_title(f"{emotion.capitalize()} — Log-Mel", color=color,
                           fontweight="bold")

    fig.tight_layout()
    path = os.path.join(save_dir, "all_emotion_spectrograms.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_mfcc_comparison(df: pd.DataFrame, save_dir: str) -> str:
    """Mean MFCC profile per emotion (bar chart)."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()

    for i, emotion in enumerate(EMOTION_NAMES):
        subset = df[df["emotion"] == emotion].head(10)
        all_mfcc = []
        for _, row in subset.iterrows():
            y, sr = librosa.load(row["path"], sr=SAMPLE_RATE)
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
            all_mfcc.append(mfcc.mean(axis=1))
        mean_mfcc = np.mean(all_mfcc, axis=0)
        std_mfcc  = np.std(all_mfcc, axis=0)

        coef_idx = np.arange(1, 41)
        color = EMOTION_COLORS[emotion]
        axes[i].bar(coef_idx, mean_mfcc, yerr=std_mfcc, color=color,
                    alpha=0.8, capsize=3, error_kw={"elinewidth": 1})
        axes[i].set_title(f"{emotion.capitalize()}", color=color, fontweight="bold")
        axes[i].set_xlabel("MFCC Coefficient Index")
        axes[i].set_ylabel("Mean Value")
        axes[i].axhline(0, color="black", linewidth=0.8, linestyle="--")

    fig.suptitle("Mean MFCC Profile per Emotion", fontsize=14, fontweight="bold")
    fig.tight_layout()
    path = os.path.join(save_dir, "mfcc_comparison.png")
    fig.savefig(path, dpi=150); plt.close(fig)
    return path


def plot_model_comparison(results: Dict[str, Dict], save_dir: str) -> str:
    """Bar chart comparing model accuracies and F1 scores."""
    models = list(results.keys())
    accs = [results[m]["accuracy"] for m in models]
    f1s  = [results[m]["f1"]       for m in models]

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    b1 = ax.bar(x - width / 2, accs, width, label="Accuracy",
                color="#0d6efd", edgecolor="white")
    b2 = ax.bar(x + width / 2, f1s,  width, label="Weighted F1",
                color="#20c997", edgecolor="white")

    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{bar.get_height():.3f}", ha="center", va="bottom",
                    fontsize=10, fontweight="bold")

    ax.set_xticks(x); ax.set_xticklabels(models, fontsize=12)
    ax.set_ylim(0, 1.15)
    ax.set_title("Model Comparison — Accuracy & Weighted F1",
                  fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.set_ylabel("Score")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = os.path.join(save_dir, "model_comparison.png")
    fig.savefig(path, dpi=150); plt.close(fig)
    return path
