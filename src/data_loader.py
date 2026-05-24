"""
data_loader.py
==============
RAVDESS Dataset Loader & Cleaner for Speech Emotion Recognition.

RAVDESS filename convention:
  Modality-VocalChannel-Emotion-Intensity-Statement-Repetition-Actor.wav
  Emotion codes: 01=neutral, 02=calm, 03=happy, 04=sad, 05=angry,
                 06=fearful, 07=disgust, 08=surprised

We focus on 4 target emotions: neutral, happy, sad, angry.
"""

import os
import re
import warnings
import numpy as np
import pandas as pd
import librosa
import soundfile as sf
from pathlib import Path
from typing import Tuple, List, Dict, Optional
import logging

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ─── Constants ────────────────────────────────────────────────────────────────
EMOTION_MAP = {
    "01": "neutral",
    "03": "happy",
    "04": "sad",
    "05": "angry",
}

LABEL_TO_INT = {"neutral": 0, "happy": 1, "sad": 2, "angry": 3}
INT_TO_LABEL = {v: k for k, v in LABEL_TO_INT.items()}
EMOTION_COLORS = {"neutral": "#6c757d", "happy": "#ffc107", "sad": "#0d6efd", "angry": "#dc3545"}

SAMPLE_RATE = 22050
MAX_DURATION = 5.0        # seconds — clip or pad to this
MIN_DURATION = 0.5        # seconds — drop files shorter than this
MIN_RMS = 1e-4            # drop near-silent files
N_MFCC = 40
N_MELS = 128
HOP_LENGTH = 512
N_FFT = 2048


# ─── Filename Parser ──────────────────────────────────────────────────────────
def parse_ravdess_filename(filename: str) -> Optional[Dict]:
    stem = Path(filename).stem
    parts = stem.split("-")
    if len(parts) != 7:
        return None

    modality, vocal_channel, emotion_code, intensity, statement, repetition, actor = parts

    # Accept any modality (03=audio-only, 01=full-AV, 02=video-only)
    # Only filter by emotion
    if emotion_code not in EMOTION_MAP:
        return None

    return {
        "filename": filename,
        "emotion_code": emotion_code,
        "emotion": EMOTION_MAP[emotion_code],
        "label": LABEL_TO_INT[EMOTION_MAP[emotion_code]],
        "intensity": "normal" if intensity == "01" else "strong",
        "statement": int(statement),
        "repetition": int(repetition),
        "actor": int(actor),
        "gender": "female" if int(actor) % 2 == 0 else "male",
    }


# ─── Dataset Scanner ──────────────────────────────────────────────────────────
def scan_dataset(data_dir: str) -> pd.DataFrame:
    """
    Walk the RAVDESS directory tree (Actor_XX folders), parse filenames,
    and return a clean DataFrame with one row per valid audio file.
    """
    data_dir = Path(data_dir)
    records = []
    skipped = 0

    for wav_path in sorted(data_dir.rglob("*.wav")):
        meta = parse_ravdess_filename(wav_path.name)
        if meta is None:
            skipped += 1
            continue
        meta["path"] = str(wav_path)
        records.append(meta)

    if skipped:
        logger.info(f"Skipped {skipped} files (wrong modality or excluded emotion).")

    df = pd.DataFrame(records)

    if df.empty:
        raise RuntimeError(
            f"No valid RAVDESS files found in: {data_dir}\n"
            f"Check that Actor_XX folders exist and filenames follow the "
            f"format: XX-XX-XX-XX-XX-XX-XX.wav"
        )

    logger.info(f"Found {len(df)} valid files across {df['actor'].nunique()} actors.")
    return df


# ─── Audio Quality Checks ─────────────────────────────────────────────────────
def check_audio_quality(path: str, sr: int = SAMPLE_RATE) -> Dict:
    """
    Load and validate an audio file. Returns a dict with ok=True/False
    and diagnostic fields.
    """
    result = {"path": path, "ok": False, "reason": None, "duration": None, "rms": None}
    try:
        y, file_sr = librosa.load(path, sr=sr, mono=True)
        duration = len(y) / sr
        rms = float(np.sqrt(np.mean(y ** 2)))

        result["duration"] = round(duration, 3)
        result["rms"] = round(rms, 6)
        result["sample_rate"] = sr
        result["n_samples"] = len(y)

        if duration < MIN_DURATION:
            result["reason"] = f"too_short ({duration:.2f}s < {MIN_DURATION}s)"
        elif rms < MIN_RMS:
            result["reason"] = f"near_silent (rms={rms:.6f})"
        elif np.any(np.isnan(y)) or np.any(np.isinf(y)):
            result["reason"] = "nan_or_inf_values"
        else:
            result["ok"] = True
    except Exception as e:
        result["reason"] = f"load_error: {e}"

    return result


# ─── Full Data Cleaning Pipeline ──────────────────────────────────────────────
def clean_dataset(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Run quality checks on every file and return a cleaned DataFrame.
    Adds columns: duration, rms, quality_ok, quality_reason.
    """
    logger.info("Running audio quality checks …")
    quality_records = [check_audio_quality(row["path"]) for _, row in df.iterrows()]
    quality_df = pd.DataFrame(quality_records).rename(columns={"path": "path"})

    df = df.copy()
    df["duration"] = quality_df["duration"].values
    df["rms"] = quality_df["rms"].values
    df["quality_ok"] = quality_df["ok"].values
    df["quality_reason"] = quality_df["reason"].values

    bad = df[~df["quality_ok"]]
    if len(bad) and verbose:
        logger.warning(f"Removing {len(bad)} bad files:")
        for _, r in bad.iterrows():
            logger.warning(f"  {r['filename']} → {r['quality_reason']}")

    df_clean = df[df["quality_ok"]].reset_index(drop=True)
    logger.info(
        f"Clean dataset: {len(df_clean)} files "
        f"(removed {len(df) - len(df_clean)}/{len(df)})"
    )
    return df_clean


# ─── Audio Preprocessing ──────────────────────────────────────────────────────
def load_and_preprocess(path: str,
                        sr: int = SAMPLE_RATE,
                        max_duration: float = MAX_DURATION,
                        augment: bool = False) -> np.ndarray:
    """
    Load, normalize, and optionally augment an audio clip.
    Returns a 1-D float32 array of exactly max_duration * sr samples.
    """
    y, _ = librosa.load(path, sr=sr, mono=True)

    # ── Noise reduction via simple spectral gate ──────────────────────────────
    y = _spectral_gate(y, sr)

    # ── Trim leading / trailing silence ──────────────────────────────────────
    y, _ = librosa.effects.trim(y, top_db=20)

    # ── Data augmentation (training only) ────────────────────────────────────
    if augment:
        y = _augment(y, sr)

    # ── Pad or crop to fixed length ───────────────────────────────────────────
    target_len = int(max_duration * sr)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)), mode="constant")
    else:
        y = y[:target_len]

    # ── Peak normalise ────────────────────────────────────────────────────────
    peak = np.max(np.abs(y))
    if peak > 0:
        y = y / peak

    return y.astype(np.float32)


def _spectral_gate(y: np.ndarray, sr: int, threshold_db: float = -40.0) -> np.ndarray:
    """Very lightweight spectral noise gate."""
    S = librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH)
    mag, phase = np.abs(S), np.angle(S)
    noise_floor = np.percentile(mag, 10)
    threshold = noise_floor * (10 ** (threshold_db / 20))
    mag_gated = np.where(mag > threshold, mag, mag * 0.1)
    return librosa.istft(mag_gated * np.exp(1j * phase), hop_length=HOP_LENGTH)


def _augment(y: np.ndarray, sr: int) -> np.ndarray:
    """Apply random augmentation to audio array."""
    choice = np.random.randint(0, 4)
    if choice == 0:  # additive Gaussian noise
        y = y + 0.005 * np.random.randn(len(y)).astype(np.float32)
    elif choice == 1:  # time stretch
        rate = np.random.uniform(0.85, 1.15)
        y = librosa.effects.time_stretch(y, rate=rate)
    elif choice == 2:  # pitch shift
        steps = np.random.randint(-3, 4)
        y = librosa.effects.pitch_shift(y, sr=sr, n_steps=steps)
    # choice == 3 → no augmentation
    return y


# ─── Feature Extraction ───────────────────────────────────────────────────────
def extract_features(y: np.ndarray, sr: int = SAMPLE_RATE) -> Dict[str, np.ndarray]:
    """
    Extract a rich set of acoustic features used across models.
    Returns a dict with keys: mfcc, delta_mfcc, delta2_mfcc,
    melspec, chroma, zcr, rms_energy, spectral_centroid.
    """
    # ── MFCCs + deltas ────────────────────────────────────────────────────────
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC,
                                  n_fft=N_FFT, hop_length=HOP_LENGTH)
    delta_mfcc = librosa.feature.delta(mfcc)
    delta2_mfcc = librosa.feature.delta(mfcc, order=2)

    # ── Log-Mel spectrogram ───────────────────────────────────────────────────
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS,
                                          n_fft=N_FFT, hop_length=HOP_LENGTH)
    log_mel = librosa.power_to_db(mel, ref=np.max)

    # ── Chroma (pitch class energy) ───────────────────────────────────────────
    chroma = librosa.feature.chroma_stft(y=y, sr=sr,
                                          n_fft=N_FFT, hop_length=HOP_LENGTH)

    # ── Prosodic features ─────────────────────────────────────────────────────
    zcr = librosa.feature.zero_crossing_rate(y, hop_length=HOP_LENGTH)
    rms = librosa.feature.rms(y=y, hop_length=HOP_LENGTH)
    spec_centroid = librosa.feature.spectral_centroid(y=y, sr=sr,
                                                       hop_length=HOP_LENGTH)

    return {
        "mfcc": mfcc,
        "delta_mfcc": delta_mfcc,
        "delta2_mfcc": delta2_mfcc,
        "melspec": log_mel,
        "chroma": chroma,
        "zcr": zcr,
        "rms_energy": rms,
        "spectral_centroid": spec_centroid,
    }


def features_to_flat_vector(feats: Dict[str, np.ndarray]) -> np.ndarray:
    """
    Summarise time-varying features (mean + std along time axis)
    into a fixed-length 1-D vector. Used for traditional ML baselines.
    """
    parts = []
    for key in ["mfcc", "delta_mfcc", "delta2_mfcc", "chroma",
                "zcr", "rms_energy", "spectral_centroid"]:
        arr = feats[key]
        parts.append(arr.mean(axis=1))
        parts.append(arr.std(axis=1))
    return np.concatenate(parts)


# ─── Dataset Build ────────────────────────────────────────────────────────────
def build_feature_dataset(df: pd.DataFrame,
                           augment: bool = False,
                           save_path: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Preprocess all files and extract flat feature vectors.
    Returns X (N, D) and y (N,) arrays.
    Optionally saves as .npz to save_path.
    """
    X, y_labels = [], []
    errors = 0

    for i, row in df.iterrows():
        try:
            audio = load_and_preprocess(row["path"], augment=augment)
            feats = extract_features(audio)
            vec = features_to_flat_vector(feats)
            X.append(vec)
            y_labels.append(row["label"])
        except Exception as e:
            logger.warning(f"Feature extraction failed for {row['filename']}: {e}")
            errors += 1

    X = np.array(X, dtype=np.float32)
    y = np.array(y_labels, dtype=np.int64)

    logger.info(f"Feature matrix: {X.shape} | Labels: {y.shape} | Errors: {errors}")

    if save_path:
        np.savez_compressed(save_path, X=X, y=y)
        logger.info(f"Saved features to {save_path}")

    return X, y


def build_spectrogram_dataset(df: pd.DataFrame,
                               augment: bool = False,
                               fixed_frames: int = 216
                               ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build a 3-D spectrogram dataset for CNN/LSTM models.
    Shape: (N, N_MELS, fixed_frames, 1) — single channel.
    """
    specs, labels = [], []

    for _, row in df.iterrows():
        try:
            audio = load_and_preprocess(row["path"], augment=augment)
            feats = extract_features(audio)
            mel = feats["melspec"]               # (128, T)

            # Pad or crop time dimension
            if mel.shape[1] < fixed_frames:
                mel = np.pad(mel, ((0, 0), (0, fixed_frames - mel.shape[1])))
            else:
                mel = mel[:, :fixed_frames]

            specs.append(mel[..., np.newaxis])   # (128, F, 1)
            labels.append(row["label"])
        except Exception as e:
            logger.warning(f"Spectrogram extraction failed {row['filename']}: {e}")

    return np.array(specs, dtype=np.float32), np.array(labels, dtype=np.int64)
