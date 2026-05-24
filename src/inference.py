"""
inference.py
============
Real-time / batch inference interface for all trained SER models.

Usage
-----
>>> predictor = EmotionPredictor.from_checkpoint("cnn_lstm", "models/cnn_lstm_best.pt")
>>> emotion, probs = predictor.predict("path/to/audio.wav")
>>> print(emotion, probs)
"""

import os
import numpy as np
import torch
import torch.nn.functional as F
import librosa
from typing import Tuple, Dict, List, Optional

from src.models import get_model
from src.data_loader import load_and_preprocess, extract_features, SAMPLE_RATE

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EMOTION_NAMES = ["neutral", "happy", "sad", "angry"]
EMOTION_EMOJIS = {"neutral": "😐", "happy": "😄", "sad": "😢", "angry": "😠"}


class EmotionPredictor:
    """Unified inference wrapper for CNN, CNN-LSTM, and Wav2Vec2 models."""

    def __init__(self, model: torch.nn.Module, model_type: str):
        self.model = model.eval().to(DEVICE)
        self.model_type = model_type

    @classmethod
    def from_checkpoint(cls, model_type: str, checkpoint_path: str,
                        **model_kwargs) -> "EmotionPredictor":
        model = get_model(model_type, **model_kwargs)
        state = torch.load(checkpoint_path, map_location=DEVICE)
        model.load_state_dict(state)
        return cls(model, model_type)

    @torch.no_grad()
    def predict(self, audio_path: str,
                top_k: int = 4) -> Tuple[str, Dict[str, float]]:
        """
        Predict emotion from an audio file.

        Returns
        -------
        predicted_emotion : str
        probabilities     : dict mapping emotion_name → probability (0-1)
        """
        tensor = self._preprocess(audio_path)
        logits = self.model(tensor)
        probs  = F.softmax(logits, dim=-1).cpu().numpy().flatten()

        pred_idx  = int(np.argmax(probs))
        pred_emotion = EMOTION_NAMES[pred_idx]
        prob_dict = {EMOTION_NAMES[i]: float(probs[i]) for i in range(len(EMOTION_NAMES))}

        return pred_emotion, prob_dict

    def _preprocess(self, path: str) -> torch.Tensor:
        audio = load_and_preprocess(path, augment=False)

        if self.model_type in ("cnn", "cnn_lstm"):
            # Build log-Mel spectrogram
            feats = extract_features(audio)
            mel = feats["melspec"]            # (128, T)
            fixed = 216
            if mel.shape[1] < fixed:
                mel = np.pad(mel, ((0, 0), (0, fixed - mel.shape[1])))
            else:
                mel = mel[:, :fixed]
            tensor = torch.from_numpy(mel).float().unsqueeze(0).unsqueeze(0)
            # shape: (1, 1, 128, 216)

        elif self.model_type == "wav2vec2":
            # Resample to 16 kHz for wav2vec2
            audio_16k = librosa.resample(audio, orig_sr=SAMPLE_RATE, target_sr=16000)
            target_len = 16000 * 5   # 5 seconds
            if len(audio_16k) < target_len:
                audio_16k = np.pad(audio_16k, (0, target_len - len(audio_16k)))
            else:
                audio_16k = audio_16k[:target_len]
            tensor = torch.from_numpy(audio_16k).float().unsqueeze(0)
            # shape: (1, 80000)

        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")

        return tensor.to(DEVICE)

    def predict_batch(self, audio_paths: List[str]) -> List[Tuple[str, Dict]]:
        return [self.predict(p) for p in audio_paths]

    def print_result(self, audio_path: str):
        emotion, probs = self.predict(audio_path)
        emoji = EMOTION_EMOJIS.get(emotion, "")
        print(f"\n{'─'*40}")
        print(f"  File    : {os.path.basename(audio_path)}")
        print(f"  Result  : {emoji}  {emotion.upper()}")
        print(f"  {'─'*36}")
        for em, p in sorted(probs.items(), key=lambda x: -x[1]):
            bar = "█" * int(p * 20)
            print(f"  {em:8s}  {bar:<20} {p*100:5.1f}%")
        print(f"{'─'*40}\n")
        return emotion, probs
