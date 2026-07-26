from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from cs_advent.database import Recording


@dataclass(frozen=True, slots=True)
class DatasetItem:
    path: Path
    class_id: str
    class_index: int
    session_id: str


def load_mono_waveform(path: Path, target_sample_rate: int = 16_000) -> np.ndarray:
    samples, source_rate = sf.read(path, dtype="float32", always_2d=True)
    mono = samples.mean(axis=1)
    if source_rate != target_sample_rate:
        divisor = math.gcd(int(source_rate), int(target_sample_rate))
        mono = resample_poly(
            mono,
            target_sample_rate // divisor,
            source_rate // divisor,
        ).astype(np.float32)
    return np.asarray(mono, dtype=np.float32)


class WaveformDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        items: list[DatasetItem],
        sample_rate: int = 16_000,
        max_duration_seconds: float = 3.0,
    ):
        self.items = items
        self.sample_rate = sample_rate
        self.max_samples = int(sample_rate * max_duration_seconds)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = self.items[index]
        waveform = load_mono_waveform(item.path, self.sample_rate)[: self.max_samples]
        return {
            "input_values": torch.from_numpy(waveform.copy()),
            "label": torch.tensor(item.class_index, dtype=torch.long),
        }


def collate_waveforms(
    batch: list[dict[str, torch.Tensor]],
    max_samples: int | None = None,
) -> dict[str, torch.Tensor]:
    waveforms = [
        item["input_values"][:max_samples] if max_samples else item["input_values"]
        for item in batch
    ]
    if max_samples is None:
        padded = pad_sequence(waveforms, batch_first=True)
    else:
        padded = torch.zeros(
            (len(waveforms), max_samples),
            dtype=waveforms[0].dtype,
        )
        for row, waveform in enumerate(waveforms):
            padded[row, : len(waveform)] = waveform
    attention_mask = torch.zeros_like(padded, dtype=torch.long)
    for row, waveform in enumerate(waveforms):
        attention_mask[row, : len(waveform)] = 1
    labels = torch.stack([item["label"] for item in batch])
    return {
        "input_values": padded,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def build_items(
    recordings: list[Recording],
    class_to_index: dict[str, int],
) -> list[DatasetItem]:
    return [
        DatasetItem(
            path=recording.path,
            class_id=recording.class_id,
            class_index=class_to_index[recording.class_id],
            session_id=recording.session_id,
        )
        for recording in recordings
        if recording.enabled
        and recording.class_id in class_to_index
        and recording.path.exists()
    ]


def split_by_session(
    items: list[DatasetItem],
    validation_ratio: float = 0.2,
    seed: int = 20260726,
) -> tuple[list[DatasetItem], list[DatasetItem]]:
    """Keep a recording session wholly in train or validation."""
    sessions: dict[str, list[DatasetItem]] = defaultdict(list)
    for item in items:
        sessions[item.session_id].append(item)

    rng = random.Random(seed)
    session_names = list(sessions)
    rng.shuffle(session_names)
    groups = [sessions[name] for name in session_names]
    if len(groups) < 2:
        return ([item for group in groups for item in group], [])
    target_validation_groups = min(
        len(groups) - 1,
        max(1, round(len(groups) * validation_ratio)),
    )
    all_classes = {item.class_id for item in items}
    candidate_counts = sorted(
        range(1, len(groups)),
        key=lambda count: abs(count - target_validation_groups),
    )
    if len(groups) <= 16:
        candidates = (
            candidate
            for count in candidate_counts
            for candidate in combinations(range(len(groups)), count)
        )
    else:
        sampled: list[tuple[int, ...]] = []
        for _ in range(5_000):
            count = rng.choice(candidate_counts[: min(4, len(candidate_counts))])
            sampled.append(tuple(sorted(rng.sample(range(len(groups)), count))))
        candidates = iter(sampled)

    for validation_indices in candidates:
        validation_index_set = set(validation_indices)
        validation = [
            item
            for index, group in enumerate(groups)
            if index in validation_index_set
            for item in group
        ]
        train = [
            item
            for index, group in enumerate(groups)
            if index not in validation_index_set
            for item in group
        ]
        if (
            {item.class_id for item in train} == all_classes
            and {item.class_id for item in validation} == all_classes
        ):
            return train, validation
    raise ValueError(
        "无法在保持录制批次隔离的同时让每个类别覆盖训练集和验证集；"
        "请让每个录制批次尽量包含全部类别"
    )
