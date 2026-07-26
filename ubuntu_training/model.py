from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from transformers import AutoConfig, AutoModel


@dataclass(frozen=True, slots=True)
class ClassifierOutput:
    logits: torch.Tensor
    probabilities: torch.Tensor


class LineupAudioClassifier(nn.Module):
    """Windows 客户端同构模型：waveform -> Wav2Vec2 -> mean pool -> classes."""

    def __init__(self, encoder: nn.Module, num_labels: int, dropout: float = 0.15):
        super().__init__()
        self.encoder = encoder
        hidden_size = int(encoder.config.hidden_size)
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)
        self.num_labels = num_labels

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        num_labels: int,
        dropout: float = 0.15,
        revision: str | None = None,
    ) -> "LineupAudioClassifier":
        return cls(
            AutoModel.from_pretrained(model_name, revision=revision),
            num_labels,
            dropout,
        )

    @classmethod
    def from_encoder_config(
        cls,
        encoder_config: dict[str, Any],
        num_labels: int,
        dropout: float = 0.15,
    ) -> "LineupAudioClassifier":
        payload = dict(encoder_config)
        model_type = payload.pop("model_type")
        return cls(
            AutoModel.from_config(AutoConfig.for_model(model_type, **payload)),
            num_labels,
            dropout,
        )

    def freeze_encoder(self) -> None:
        for parameter in self.encoder.parameters():
            parameter.requires_grad = False

    def unfreeze_last_layers(self, count: int) -> None:
        if count <= 0:
            return
        encoder = getattr(self.encoder, "encoder", None)
        layers = getattr(encoder, "layers", None)
        if layers is None:
            raise RuntimeError("预训练编码器未暴露 Transformer layers")
        for layer in layers[-count:]:
            for parameter in layer.parameters():
                parameter.requires_grad = True

    def forward(
        self,
        input_values: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> ClassifierOutput:
        encoder_mask = attention_mask
        if getattr(self.encoder.config, "feat_extract_norm", None) == "group":
            encoder_mask = None
        hidden = self.encoder(
            input_values=input_values,
            attention_mask=encoder_mask,
        ).last_hidden_state
        feature_mask = self._feature_attention_mask(hidden, attention_mask)
        if feature_mask is None:
            pooled = hidden.mean(dim=1)
        else:
            weights = feature_mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * weights).sum(1) / weights.sum(1).clamp_min(1.0)
        logits = self.classifier(self.dropout(self.layer_norm(pooled)))
        return ClassifierOutput(logits, logits.softmax(dim=-1))

    def _feature_attention_mask(
        self,
        hidden: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if attention_mask is None:
            return None
        helper = getattr(self.encoder, "_get_feature_vector_attention_mask", None)
        if helper is not None:
            return helper(hidden.shape[1], attention_mask)
        lengths = attention_mask.sum(-1)
        ratio = hidden.shape[1] / attention_mask.shape[1]
        feature_lengths = torch.ceil(lengths * ratio).long()
        positions = torch.arange(hidden.shape[1], device=hidden.device)[None, :]
        return positions < feature_lengths[:, None]
