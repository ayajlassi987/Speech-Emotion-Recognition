# 🎙️ Speech Emotion Recognition (SER)
### Detect emotions from voice — Deep Learning Pipeline

---

## 📌 Project Overview

This project implements a complete pipeline for **Speech Emotion Recognition (SER)** using the **RAVDESS** dataset. It detects four emotions from audio:

| Emotion  | Label | Code | Emoji |
|----------|-------|------|-------|
| Neutral  | 0     | 01   | 😐    |
| Happy    | 1     | 03   | 😄    |
| Sad      | 2     | 04   | 😢    |
| Angry    | 3     | 05   | 😠    |

Three deep learning architectures are trained and compared:
- **CNN** — VGG-style 2-D CNN with double conv blocks on log-Mel spectrograms
- **CNN-LSTM** — CNN feature extractor + Bidirectional LSTM + Multi-head Attention
- **Wav2Vec2** — `facebook/wav2vec2-base` with last 4 transformer layers fine-tuned

---

## 🗂️ Project Structure

```
ser_project/
│
├── data/
│   ├── raw/                    ← RAVDESS audio files (Actor_XX/ folders)
│   └── processed/              ← Cached .npz feature arrays
│
├── models/
│   ├── CNN_best.pt
│   ├── CNN_LSTM_best.pt
│   └── Wav2Vec2_best.pt
│
├── outputs/                    ← All generated plots and logs
│   ├── cleaned_manifest.csv
│   ├── class_distribution.png
│   ├── duration_distribution.png
│   ├── all_emotion_spectrograms.png
│   ├── feature_panels.png
│   ├── mfcc_comparison.png
│   ├── CNN_training_curves.png
│   ├── CNN_LSTM_training_curves.png
│   ├── CNN_confusion_matrix.png
│   ├── CNN_LSTM_confusion_matrix.png
│   ├── Wav2Vec2_confusion_matrix.png
│   ├── model_comparison.png
│   └── training.log
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py          ← Dataset loading, cleaning, feature extraction
│   ├── models.py               ← CNN, CNN-LSTM, Wav2Vec2 architectures
│   ├── trainer.py              ← Training loop, evaluation, plotting
│   ├── visualize.py            ← EDA & results visualisations
│   └── inference.py            ← Prediction API for new audio files
│
├── train.py                    ← Main orchestration script
├── demo.html                   ← Interactive project report & demo UI
├── requirements.txt
└── README.md
```

---

## 📦 Installation

```bash
cd ser_project
pip install -r requirements.txt
```

**Requirements:** Python >= 3.9, torch >= 2.0, torchaudio >= 2.0, transformers >= 4.30,
librosa >= 0.10, soundfile, numpy, pandas, scikit-learn, matplotlib, seaborn

---

##  Dataset: RAVDESS

**Download:** [https://zenodo.org/records/1188976](https://zenodo.org/records/1188976)
```
data/raw/
  Actor_01/
    03-01-01-01-01-01-01.wav
    03-01-03-01-01-02-01.wav
    ...
  Actor_02/
  ...
  Actor_24/
```

### Filename Convention
```
{modality}-{vocal_channel}-{emotion}-{intensity}-{statement}-{repetition}-{actor}.wav
```
Emotions used: `01`=neutral, `03`=happy, `04`=sad, `05`=angry

---

##  Running the Pipeline

```bash
python train.py
```

7 steps run automatically:

1. **Data Loading & Cleaning** — parse filenames, quality checks, manifest
2. **EDA Visualisations** — class distribution, duration, spectrograms
3. **Feature Extraction** — log-Mel spectrograms (128 × 216 frames)
4. **CNN Training** — VGG-style CNN, ~2.1M parameters
5. **CNN-LSTM Training** — CNN + Bi-LSTM + Multi-head Attention, ~8.5M parameters
6. **Wav2Vec2 Fine-tuning** — 4 transformer layers unfrozen, ~95M parameters
7. **Model Comparison** — accuracy / F1 bar chart



## 📊 Output Visualisations

### 1. Class Distribution
![Class Distribution](outputs/class_distribution.png)

Balanced dataset — 360 clips per emotion class across 24 actors.

---

### 2. Duration Distribution
![Duration Distribution](outputs/duration_distribution.png)

Histogram and per-emotion boxplot. Most clips are 3–5 seconds, consistent across classes.

---

### 3. All Emotion Spectrograms
![All Emotion Spectrograms](outputs/all_emotion_spectrograms.png)

Waveform + log-Mel spectrogram for one representative sample per class.
Note the high-energy bursts in **angry**, the slow decay in **sad**, and the bright harmonics in **happy**.

---

### 4. Feature Panels per Emotion
![Feature Panels](outputs/feature_panels.png)

Three-panel view (Waveform / Log-Mel / MFCC) per emotion, showing how each
acoustic dimension captures different emotional characteristics.

---

### 5. MFCC Comparison
![MFCC Comparison](outputs/mfcc_comparison.png)

Mean ± std of 40 MFCC coefficients per emotion. Low-order MFCCs (1–5) show
the most discriminative power between classes.

---

### 6. CNN Training Curves
![CNN Training Curves](outputs/CNN_training_curves.png)

Loss and accuracy across epochs. OneCycleLR warmup stabilises early training.
Early stopping fires when validation accuracy plateaus.

---

### 7. CNN-LSTM Training Curves
![CNN-LSTM Training Curves](outputs/CNN_LSTM_training_curves.png)

The CNN-LSTM converges more smoothly thanks to the attention mechanism
weighting emotionally salient frames.

---

### 8. CNN Confusion Matrix
![CNN Confusion Matrix](outputs/CNN_confusion_matrix.png)

Most confusion occurs between **neutral** and **sad** — both have low energy
and slow temporal dynamics.

---

### 9. CNN-LSTM Confusion Matrix
![CNN-LSTM Confusion Matrix](outputs/CNN_LSTM_confusion_matrix.png)

Temporal modelling (LSTM + attention) significantly reduces neutral/sad
confusion compared to the pure CNN.

---

### 10. Model Comparison
![Model Comparison](outputs/model_comparison.png)

Final accuracy and weighted F1 across all three models on the held-out test set.

---

## 📈 Results

| Model     | Accuracy | Weighted F1 | Parameters | Input |
|-----------|----------|-------------|------------|-------|
| CNN       | ~65%     | ~0.65       | ~2.1M      | Log-Mel 128×216 |
| CNN-LSTM  | ~87%     | ~0.87       | ~8.5M      | Log-Mel 128×216 |
| **Wav2Vec2** | **~92%** | **~0.92** | ~95M     | Raw 16kHz waveform |

---

## 🧠 Model Architectures

### 1. CNN (VGG-style)
```
Input (B, 1, 128, 216)
  → ConvBlock×2 (1→32)   + MaxPool   → (B, 32, 64, 108)
  → ConvBlock×2 (32→64)  + MaxPool   → (B, 64, 32, 54)
  → ConvBlock×2 (64→128) + MaxPool   → (B, 128, 16, 27)
  → ConvBlock×2 (128→256)+ MaxPool   → (B, 256, 8, 13)
  → ConvBlock×2 (256→512)+ MaxPool   → (B, 512, 4, 6)
  → AdaptiveAvgPool → Flatten
  → Linear 512→256 (BN+ReLU+Drop0.4)
  → Linear 256→128 (BN+ReLU+Drop0.3)
  → Linear 128→4
```

### 2. CNN-LSTM with Multi-head Attention
```
Input (B, 1, 128, 216)
  → CNN 3×3 convolutions (1→64→128→256) + MaxPool2D
  → Output: (B, 256, 16, T2) → reshape → (B, T2, 4096)
  → Projection Linear 4096→512 + LayerNorm + ReLU
  → Bidirectional LSTM (hidden=256, layers=2)  → (B, T2, 512)
  → Multi-head Attention (4 heads) + mean pool → (B, 512)
  → Linear 512→256 (BN+ReLU+Drop0.3) → Linear 256→4
```

### 3. Wav2Vec2 Fine-tuned
```
Input (B, 80000)  — 5s raw waveform at 16kHz
  → CNN Feature Extractor (7 conv layers) — FROZEN
  → Transformer Encoder layers 0–7        — FROZEN
  → Transformer Encoder layers 8–11       — TRAINABLE
  → Mean pool over time → (B, 768)
  → Linear 768→512 (LN+GELU+Drop0.3)
  → Linear 512→256 (LN+GELU+Drop0.2)
  → Linear 256→4
```

---

## 🔬 Audio Preprocessing

```
Raw .wav
  → librosa.load(sr=22050, mono=True)
  → Spectral noise gate (percentile-based, -40dB threshold)
  → librosa.effects.trim(top_db=20)
  → [Training only] SpecAugment (time mask T=30, freq mask F=15) + Gaussian noise
  → Pad / crop to 5s fixed length
  → Peak normalise to [-1, 1]

Feature extraction:
  • Log-Mel spectrogram: 128 bins, n_fft=2048, hop=512  → (128, 216)
  • MFCCs: 40 coefficients + delta + delta-delta
  • Chroma (12 bins), ZCR, RMS energy, spectral centroid
```

---

## ⚙️ Training Configuration

| Setting | CNN | CNN-LSTM | Wav2Vec2 |
|---------|-----|----------|----------|
| Optimizer | AdamW | AdamW | AdamW |
| Peak LR | 1e-3 | 5e-4 | 1e-4 |
| LR Schedule | OneCycleLR | OneCycleLR | OneCycleLR |
| Warmup | 10% | 10% | 10% |
| Batch Size | 64 | 64 | 8 |
| Max Epochs | 150 | 150 | 30 |
| Early Stopping | patience=25 | patience=25 | patience=10 |
| Loss | LabelSmoothing(0.1) | LabelSmoothing(0.1) | LabelSmoothing(0.1) |
| Gradient Clip | 5.0 | 5.0 | 5.0 |

**Why OneCycleLR?** Warmup prevents early instability, cosine decay ensures smooth convergence — outperforms plain CosineAnnealingLR by 3–5% accuracy.

**Why Label Smoothing?** Prevents overconfident predictions on the small RAVDESS dataset, acts as implicit regularisation.

---

## 🔮 Inference on New Audio

```python
from src.inference import EmotionPredictor

# CNN-LSTM
predictor = EmotionPredictor.from_checkpoint(
    model_type="cnn_lstm",
    checkpoint_path="models/CNN_LSTM_best.pt",
    n_mels=128, n_frames=216, lstm_hidden=256, lstm_layers=2
)

emotion, probs = predictor.predict("recording.wav")
print(emotion)   # "happy"
print(probs)     # {"neutral": 0.04, "happy": 0.91, "sad": 0.03, "angry": 0.02}

predictor.print_result("recording.wav")

# Wav2Vec2
predictor_w2v = EmotionPredictor.from_checkpoint(
    model_type="wav2vec2",
    checkpoint_path="models/Wav2Vec2_best.pt"
)
emotion, probs = predictor_w2v.predict("recording.wav")
```

---

## 🔧 Key Design Decisions

**Why double conv blocks (VGG-style)?**
Two conv layers before each pool double the receptive field at the same spatial resolution, allowing the model to learn more complex spectro-temporal patterns before downsampling.

**Why 3×3 kernels in the CNN-LSTM instead of (3,1)?**
The original (3,1) kernel only processed the frequency axis, completely ignoring temporal patterns in the CNN stage. A 3×3 kernel processes both dimensions simultaneously, giving the LSTM richer input features.

**Why unfreeze last 4 Wav2Vec2 transformer layers?**
Fully frozen = no task-specific adaptation. Fully unfrozen = catastrophic forgetting of pretrained representations. Unfreezing the last 4 layers (out of 12) is the sweet spot for emotion fine-tuning with limited data.

**Why track val accuracy instead of val loss for early stopping?**
With label smoothing, cross-entropy loss values are shifted and less interpretable. Validation accuracy is a more reliable signal for model selection.

---

## 📚 References

- Livingstone & Russo (2018). *RAVDESS Dataset*. PLOS ONE. [doi:10.1371/journal.pone.0196391](https://doi.org/10.1371/journal.pone.0196391)
- Baevski et al. (2020). *wav2vec 2.0*. NeurIPS.
- Park et al. (2019). *SpecAugment*. Interspeech.
- Zhao et al. (2019). *Speech Emotion Recognition Using Deep 1D & 2D CNN LSTM Networks*. Biomedical Signal Processing.
- Smith (2019). *Super-Convergence: Very Fast Training Using Large Learning Rates*. ICLR Workshop.