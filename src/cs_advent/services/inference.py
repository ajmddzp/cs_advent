from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from cs_advent.ml.model import LineupAudioClassifier


@dataclass(frozen=True, slots=True)
class Prediction:
    class_id: str
    confidence: float
    elapsed_ms: float


class ModelUnavailableError(RuntimeError):
    pass


class ModelService:
    def __init__(self, device_preference: str = "auto"):
        self.device = self._resolve_device(device_preference)
        self.model: LineupAudioClassifier | None = None
        self.index_to_class: dict[int, str] = {}
        self.checkpoint_path: Path | None = None
        self.sample_rate = 16_000
        self.max_samples = 48_000

    @staticmethod
    def _resolve_device(preference: str) -> torch.device:
        normalized = preference.casefold()
        if normalized == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA was requested but is not available")
            return torch.device("cuda")
        if normalized == "cpu":
            return torch.device("cpu")
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @property
    def available(self) -> bool:
        return self.model is not None

    def load(self, checkpoint_path: Path) -> None:
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise ModelUnavailableError(f"Checkpoint does not exist: {checkpoint_path}")
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
        if int(checkpoint.get("schema_version", 0)) != 1:
            raise ValueError("不支持的 checkpoint schema")
        class_to_index = checkpoint["class_to_index"]
        if sorted(class_to_index.values()) != list(range(len(class_to_index))):
            raise ValueError("checkpoint 类别索引不连续")
        model_name = checkpoint["model_name"]
        if checkpoint.get("encoder_config"):
            model = LineupAudioClassifier.from_encoder_config(
                encoder_config=checkpoint["encoder_config"],
                num_labels=len(class_to_index),
                dropout=float(checkpoint.get("dropout", 0.15)),
            )
        else:
            model = LineupAudioClassifier.from_pretrained(
                model_name=model_name,
                num_labels=len(class_to_index),
                dropout=float(checkpoint.get("dropout", 0.15)),
                revision=checkpoint.get("model_revision"),
            )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(self.device).eval()
        index_to_class = {int(index): key for key, index in class_to_index.items()}
        sample_rate = int(checkpoint.get("sample_rate", 16_000))
        max_samples = int(
            float(checkpoint.get("max_duration_seconds", 3.0)) * sample_rate
        )
        warmup = torch.zeros((1, max_samples), dtype=torch.float32, device=self.device)
        warmup_mask = torch.zeros_like(warmup, dtype=torch.long)
        warmup_mask[:, :sample_rate] = 1
        with torch.inference_mode():
            model(warmup, warmup_mask)
        if self.device.type == "cuda":
            torch.cuda.synchronize()

        self.model = model
        self.index_to_class = index_to_class
        self.sample_rate = sample_rate
        self.max_samples = max_samples
        self.checkpoint_path = checkpoint_path

    def predict(self, samples: np.ndarray, sample_rate: int = 16_000) -> Prediction:
        if self.model is None:
            raise ModelUnavailableError("模型尚未训练或加载")
        if sample_rate != self.sample_rate:
            raise ValueError(
                f"推理音频采样率必须为 {self.sample_rate}，实际为 {sample_rate}"
            )
        waveform = np.asarray(samples, dtype=np.float32).reshape(-1)
        if waveform.size < 400:
            raise ValueError("录音过短，无法分类")
        if not np.isfinite(waveform).all():
            raise ValueError("录音包含 NaN 或无穷值")
        return self._forward(waveform[: self.max_samples])

    def _forward(self, waveform: np.ndarray) -> Prediction:
        if self.model is None:
            raise ModelUnavailableError("模型尚未训练或加载")
        actual_samples = min(len(waveform), self.max_samples)
        padded = np.zeros(self.max_samples, dtype=np.float32)
        padded[:actual_samples] = waveform[:actual_samples]
        input_values = torch.from_numpy(padded).unsqueeze(0).to(self.device)
        attention_mask = torch.zeros_like(input_values, dtype=torch.long)
        attention_mask[:, :actual_samples] = 1
        started = time.perf_counter()
        with torch.inference_mode():
            output = self.model(input_values, attention_mask)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - started) * 1000
        confidence, class_index = output.probabilities[0].max(dim=-1)
        return Prediction(
            class_id=self.index_to_class[int(class_index.item())],
            confidence=float(confidence.item()),
            elapsed_ms=elapsed_ms,
        )
