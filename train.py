"""
train.py — Speech Emotion Recognition Pipeline
"""

import os
import sys
import logging
import warnings
import numpy as np
import torch

# ─── Cross-platform paths ─────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data", "raw")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_DIR  = os.path.join(BASE_DIR, "models")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR,  exist_ok=True)

sys.path.insert(0, BASE_DIR)
warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(OUTPUT_DIR, "training.log"),
                            encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

# ─── Validate data folder ─────────────────────────────────────────────────────
if not os.path.exists(DATA_DIR):
    raise FileNotFoundError(
        f"\nDATA FOLDER NOT FOUND: {DATA_DIR}\n"
        f"Extract Audio_Speech_Actors_01-24.zip so Actor_XX folders are inside:\n"
        f"  {DATA_DIR}\n"
    )

from src.data_loader import scan_dataset, clean_dataset, build_spectrogram_dataset
from src.models import get_model, count_parameters
from src.trainer import (build_dataloaders, SpectrogramDataset, WaveformDataset,
                          train_model, full_evaluation, plot_training_history)
from src.visualize import (plot_class_distribution, plot_duration_distribution,
                            plot_all_emotion_spectrograms, plot_mfcc_comparison,
                            plot_model_comparison)

# ─── Config ───────────────────────────────────────────────────────────────────
EPOCHS      = 150      # OneCycleLR + early stopping handles this
BATCH_SIZE  = 64       # larger = more stable gradients
LR_CNN      = 1e-3     # CNN peak LR for OneCycleLR
LR_LSTM     = 5e-4     # CNN-LSTM peak LR (larger model = lower LR)
LR_WAV2VEC  = 1e-4     # Wav2Vec2 peak LR (fine-tuning pretrained = very low LR)
PATIENCE    = 25       # generous early stopping
N_MELS      = 128
N_FRAMES    = 216
WAV2VEC_BATCH = 8      # smaller batch for Wav2Vec2 (memory)


def run_pipeline():
    results = {}

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 1 — Data Loading & Cleaning
    # ══════════════════════════════════════════════════════════════════════════
    logger.info("=" * 60)
    logger.info("STEP 1 - Data Loading & Cleaning")
    logger.info("=" * 60)

    df_raw   = scan_dataset(DATA_DIR)
    df_clean = clean_dataset(df_raw, verbose=True)

    logger.info(f"\nClass distribution:\n{df_clean['emotion'].value_counts().to_string()}")
    logger.info(f"\nDuration: mean={df_clean.duration.mean():.2f}s  "
                f"min={df_clean.duration.min():.2f}s  "
                f"max={df_clean.duration.max():.2f}s")

    df_clean.to_csv(os.path.join(OUTPUT_DIR, "cleaned_manifest.csv"), index=False)
    logger.info("Manifest saved.")

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 2 — EDA
    # ══════════════════════════════════════════════════════════════════════════
    logger.info("\n" + "=" * 60)
    logger.info("STEP 2 - Exploratory Data Analysis")
    logger.info("=" * 60)

    plot_class_distribution(df_clean, OUTPUT_DIR)
    plot_duration_distribution(df_clean, OUTPUT_DIR)
    plot_all_emotion_spectrograms(df_clean, OUTPUT_DIR)
    plot_mfcc_comparison(df_clean, OUTPUT_DIR)
    logger.info("EDA plots saved.")

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 3 — Feature Extraction
    # ══════════════════════════════════════════════════════════════════════════
    logger.info("\n" + "=" * 60)
    logger.info("STEP 3 - Spectrogram Feature Extraction")
    logger.info("=" * 60)

    specs, labels = build_spectrogram_dataset(df_clean, fixed_frames=N_FRAMES)
    logger.info(f"Spectrogram dataset: {specs.shape} | Labels: {labels.shape}")

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 4 — CNN
    # ══════════════════════════════════════════════════════════════════════════
    logger.info("\n" + "=" * 60)
    logger.info("STEP 4 - Training Improved CNN")
    logger.info("=" * 60)

    dl_cnn = build_dataloaders(specs, labels, SpectrogramDataset,
                                batch_size=BATCH_SIZE)
    sizes = dl_cnn["sizes"]
    logger.info(f"Splits -> train={sizes['train']}  val={sizes['val']}  test={sizes['test']}")

    cnn_model = get_model("cnn", n_mels=N_MELS, n_frames=N_FRAMES)
    logger.info(f"CNN parameters: {count_parameters(cnn_model):,}")

    cnn_history = train_model(
        cnn_model, dl_cnn,
        model_name="CNN", epochs=EPOCHS, lr=LR_CNN,
        patience=PATIENCE, save_dir=MODEL_DIR)

    plot_training_history(cnn_history, "CNN", OUTPUT_DIR)
    cnn_res = full_evaluation(cnn_model, dl_cnn["test"],
                               model_name="CNN", save_dir=OUTPUT_DIR)
    results["CNN"] = cnn_res
    logger.info(f"CNN -> Acc={cnn_res['accuracy']:.4f}  F1={cnn_res['f1']:.4f}")

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 5 — CNN-LSTM
    # ══════════════════════════════════════════════════════════════════════════
    logger.info("\n" + "=" * 60)
    logger.info("STEP 5 - Training Improved CNN-LSTM")
    logger.info("=" * 60)

    dl_lstm = build_dataloaders(specs, labels, SpectrogramDataset,
                                 batch_size=BATCH_SIZE)

    cnn_lstm_model = get_model("cnn_lstm", n_mels=N_MELS, n_frames=N_FRAMES,
                                lstm_hidden=256, lstm_layers=2)
    logger.info(f"CNN-LSTM parameters: {count_parameters(cnn_lstm_model):,}")

    lstm_history = train_model(
        cnn_lstm_model, dl_lstm,
        model_name="CNN_LSTM", epochs=EPOCHS, lr=LR_LSTM,
        patience=PATIENCE, save_dir=MODEL_DIR)

    plot_training_history(lstm_history, "CNN_LSTM", OUTPUT_DIR)
    lstm_res = full_evaluation(cnn_lstm_model, dl_lstm["test"],
                                model_name="CNN_LSTM", save_dir=OUTPUT_DIR)
    results["CNN-LSTM"] = lstm_res
    logger.info(f"CNN-LSTM -> Acc={lstm_res['accuracy']:.4f}  F1={lstm_res['f1']:.4f}")

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 6 — Wav2Vec2
    # ══════════════════════════════════════════════════════════════════════════
    logger.info("\n" + "=" * 60)
    logger.info("STEP 6 - Training Wav2Vec2 (Fine-tuned)")
    logger.info("=" * 60)

    try:
        import librosa
        from src.data_loader import load_and_preprocess

        logger.info("Building 16kHz waveform dataset...")
        waveforms, wav_labels = [], []

        for _, row in df_clean.iterrows():
            y = load_and_preprocess(row["path"])
            y16 = librosa.resample(y, orig_sr=22050, target_sr=16000)
            target_len = 16000 * 5   # 5 seconds
            if len(y16) < target_len:
                y16 = np.pad(y16, (0, target_len - len(y16)))
            else:
                y16 = y16[:target_len]
            waveforms.append(y16)
            wav_labels.append(row["label"])

        W = np.array(waveforms, dtype=np.float32)
        L = np.array(wav_labels, dtype=np.int64)
        logger.info(f"Waveform dataset: {W.shape}")

        dl_wav = build_dataloaders(W, L, WaveformDataset,
                                    batch_size=WAV2VEC_BATCH)

        wav2vec_model = get_model("wav2vec2", unfreeze_last_n_layers=4)
        logger.info(f"Wav2Vec2 trainable params: {count_parameters(wav2vec_model):,}")

        # Wav2Vec2 needs more epochs but lower LR — fine-tuning schedule
        wav_history = train_model(
            wav2vec_model, dl_wav,
            model_name="Wav2Vec2", epochs=30, lr=LR_WAV2VEC,
            patience=10, save_dir=MODEL_DIR)

        plot_training_history(wav_history, "Wav2Vec2", OUTPUT_DIR)
        wav_res = full_evaluation(wav2vec_model, dl_wav["test"],
                                   model_name="Wav2Vec2", save_dir=OUTPUT_DIR)
        results["Wav2Vec2"] = wav_res
        logger.info(f"Wav2Vec2 -> Acc={wav_res['accuracy']:.4f}  F1={wav_res['f1']:.4f}")

    except Exception as e:
        logger.warning(f"Wav2Vec2 skipped: {e}")
        import traceback
        logger.warning(traceback.format_exc())

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 7 — Final Comparison
    # ══════════════════════════════════════════════════════════════════════════
    logger.info("\n" + "=" * 60)
    logger.info("STEP 7 - Model Comparison")
    logger.info("=" * 60)

    if len(results) > 1:
        plot_model_comparison(results, OUTPUT_DIR)

    logger.info("\n" + "=" * 50)
    logger.info("         FINAL RESULTS SUMMARY")
    logger.info("=" * 50)
    logger.info(f"  {'Model':<12}  {'Accuracy':>10}  {'Weighted F1':>12}")
    logger.info("-" * 40)
    for name, res in results.items():
        logger.info(f"  {name:<12}  {res['accuracy']:>10.4f}  {res['f1']:>12.4f}")
    logger.info("=" * 50)

    return results


if __name__ == "__main__":
    run_pipeline()