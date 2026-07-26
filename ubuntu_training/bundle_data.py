from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True, slots=True)
class Item:
    path: Path
    class_id: str
    session_id: str
    recording_id: str
    speaker_id: str | None
    declared_sample_rate: int | None
    declared_duration: float | None
    sha256: str | None


@dataclass(frozen=True, slots=True)
class Bundle:
    root: Path
    map_name: str
    class_to_index: dict[str, int]
    labels: dict[str, str]
    items: list[Item]
    model_name: str | None
    model_revision: str | None
    pretrained_model_path: Path | None


def _recording_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows = payload.get("recordings", payload.get("items", payload.get("audio")))
    if not isinstance(rows, list):
        raise ValueError("manifest 必须包含 recordings（或 items/audio）数组")
    return rows


def load_bundle(bundle_dir: Path) -> Bundle:
    root = bundle_dir.resolve()
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"找不到 {manifest_path}")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if int(payload.get("schema_version", 0)) != 1:
        raise ValueError("仅支持 schema_version=1 的训练 bundle")
    if payload.get("bundle_type") != "cs_advent_training":
        raise ValueError("bundle_type 必须是 cs_advent_training")
    rows = _recording_rows(payload)

    raw_mapping = payload.get("class_to_index")
    if isinstance(raw_mapping, dict):
        class_to_index = {str(key): int(value) for key, value in raw_mapping.items()}
    else:
        raw_classes = payload.get("classes")
        if isinstance(raw_classes, dict):
            class_ids = list(raw_classes)
        elif isinstance(raw_classes, list):
            if all(isinstance(row, dict) and "index" in row for row in raw_classes):
                indexed = {
                    str(row.get("class_id", row.get("id", ""))): int(row["index"])
                    for row in raw_classes
                }
                if sorted(indexed.values()) != list(range(len(indexed))):
                    raise ValueError("classes[].index 必须从 0 开始连续")
                class_ids = [
                    key for key, _ in sorted(indexed.items(), key=lambda pair: pair[1])
                ]
            else:
                class_ids = [
                    str(row.get("class_id", row.get("id"))) if isinstance(row, dict)
                    else str(row)
                    for row in raw_classes
                ]
        else:
            class_ids = sorted(
                {
                    str(row.get("class_id", row.get("label_id", "")))
                    for row in rows
                }
            )
        class_ids = [class_id for class_id in class_ids if class_id]
        class_to_index = {class_id: index for index, class_id in enumerate(class_ids)}
    if sorted(class_to_index.values()) != list(range(len(class_to_index))):
        raise ValueError("class_to_index 的索引必须从 0 开始连续")

    labels: dict[str, str] = {}
    raw_labels = payload.get("labels")
    if isinstance(raw_labels, dict):
        labels.update({str(key): str(value) for key, value in raw_labels.items()})
    raw_classes = payload.get("classes")
    if isinstance(raw_classes, list):
        for row in raw_classes:
            if isinstance(row, dict):
                class_id = str(row.get("class_id", row.get("id", "")))
                if class_id:
                    labels[class_id] = str(row.get("label", row.get("name", class_id)))
    elif isinstance(raw_classes, dict):
        for class_id, value in raw_classes.items():
            labels[str(class_id)] = (
                str(value.get("label", value.get("name", class_id)))
                if isinstance(value, dict)
                else str(value)
            )
    labels = {class_id: labels.get(class_id, class_id) for class_id in class_to_index}
    model_block = payload.get("model") if isinstance(payload.get("model"), dict) else {}
    model_name_value = payload.get("model_name", model_block.get("name"))
    model_revision_value = payload.get("model_revision", model_block.get("revision"))
    pretrained_value = payload.get(
        "pretrained_model_path", model_block.get("pretrained_model_path")
    )
    pretrained_path: Path | None = None
    if pretrained_value:
        pretrained_path = (root / str(pretrained_value)).resolve()
        try:
            pretrained_path.relative_to(root)
        except ValueError as exc:
            raise ValueError("pretrained_model_path 越出 bundle") from exc
        if not pretrained_path.is_dir():
            raise ValueError(f"预训练模型目录不存在：{pretrained_path}")
    else:
        conventional_pretrained = root / "pretrained" / "chinese-wav2vec2-base"
        if conventional_pretrained.is_dir():
            pretrained_path = conventional_pretrained

    items: list[Item] = []
    for row_number, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f"recordings[{row_number}] 不是对象")
        if row.get("enabled", True) is False or row.get("deleted", False) is True:
            continue
        class_id = str(row.get("class_id", row.get("label_id", "")))
        relpath = row.get("audio_path", row.get("path", row.get("file")))
        session_id = str(
            row.get("session_id", row.get("session", row.get("batch_id", "")))
        )
        if not class_id or not relpath or not session_id:
            raise ValueError(
                f"recordings[{row_number}] 缺少 class_id/audio_path/session_id"
            )
        path = (root / str(relpath)).resolve()
        try:
            path.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"音频路径越出 bundle：{relpath}") from exc
        items.append(
            Item(
                path=path,
                class_id=class_id,
                session_id=session_id,
                recording_id=str(row.get("recording_id", row_number)),
                speaker_id=(
                    str(row["speaker_id"]) if row.get("speaker_id") is not None else None
                ),
                declared_sample_rate=(
                    int(row["sample_rate"]) if row.get("sample_rate") is not None else None
                ),
                declared_duration=(
                    float(row["duration_seconds"])
                    if row.get("duration_seconds") is not None
                    else None
                ),
                sha256=str(row["sha256"]).lower() if row.get("sha256") else None,
            )
        )
    return Bundle(
        root=root,
        map_name=str(payload.get("map_name", payload.get("map", "mirage"))),
        class_to_index=class_to_index,
        labels=labels,
        items=items,
        model_name=str(model_name_value) if model_name_value else None,
        model_revision=str(model_revision_value) if model_revision_value else None,
        pretrained_model_path=pretrained_path,
    )


def load_waveform(path: Path, sample_rate: int = 16_000) -> np.ndarray:
    samples, source_rate = sf.read(path, dtype="float32", always_2d=True)
    mono = samples.mean(axis=1)
    if source_rate != sample_rate:
        divisor = math.gcd(int(source_rate), sample_rate)
        mono = resample_poly(
            mono, sample_rate // divisor, int(source_rate) // divisor
        ).astype(np.float32)
    return np.asarray(mono, dtype=np.float32)


class AudioDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        items: list[Item],
        class_to_index: dict[str, int],
        sample_rate: int = 16_000,
        duration: float = 3.0,
    ):
        self.items = items
        self.class_to_index = class_to_index
        self.sample_rate = sample_rate
        self.max_samples = int(sample_rate * duration)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = self.items[index]
        waveform = load_waveform(item.path, self.sample_rate)[: self.max_samples]
        return {
            "input_values": torch.from_numpy(waveform.copy()),
            "label": torch.tensor(self.class_to_index[item.class_id], dtype=torch.long),
        }


def collate_fixed(
    batch: list[dict[str, torch.Tensor]],
    max_samples: int = 48_000,
) -> dict[str, torch.Tensor]:
    padded = torch.zeros((len(batch), max_samples), dtype=torch.float32)
    mask = torch.zeros((len(batch), max_samples), dtype=torch.long)
    for row, item in enumerate(batch):
        waveform = item["input_values"][:max_samples]
        padded[row, : len(waveform)] = waveform
        mask[row, : len(waveform)] = 1
    return {
        "input_values": padded,
        "attention_mask": mask,
        "labels": torch.stack([item["label"] for item in batch]),
    }


def split_by_session(
    items: list[Item],
    validation_ratio: float,
    seed: int,
    attempts: int = 10_000,
) -> tuple[list[Item], list[Item]]:
    """Session 绝不跨集合，并搜索一个让每类同时出现在两边的划分。"""
    sessions: dict[str, list[Item]] = defaultdict(list)
    for item in items:
        sessions[item.session_id].append(item)
    all_classes = {item.class_id for item in items}
    per_class_sessions: dict[str, set[str]] = defaultdict(set)
    for item in items:
        per_class_sessions[item.class_id].add(item.session_id)
    impossible = [
        class_id for class_id in all_classes if len(per_class_sessions[class_id]) < 2
    ]
    if impossible:
        raise ValueError(
            "以下类别不足 2 个独立 session，无法无泄漏划分：" + ", ".join(impossible)
        )
    session_ids = sorted(sessions)
    target = min(len(session_ids) - 1, max(1, round(len(session_ids) * validation_ratio)))
    rng = random.Random(seed)
    best: tuple[float, set[str]] | None = None
    total_counts = Counter(item.class_id for item in items)
    for _ in range(attempts):
        count = min(
            len(session_ids) - 1,
            max(1, target + rng.choice((-1, 0, 0, 0, 1))),
        )
        validation_sessions = set(rng.sample(session_ids, count))
        validation_counts = Counter(
            item.class_id
            for session_id in validation_sessions
            for item in sessions[session_id]
        )
        if set(validation_counts) != all_classes:
            continue
        if any(validation_counts[key] >= total_counts[key] for key in all_classes):
            continue
        distribution_error = sum(
            abs(validation_counts[key] / total_counts[key] - validation_ratio)
            for key in all_classes
        )
        score = distribution_error + abs(count / len(session_ids) - validation_ratio)
        if best is None or score < best[0]:
            best = (score, validation_sessions)
    if best is None:
        raise ValueError(
            "找不到 group-aware 划分；建议让每个录制 session 都覆盖全部类别"
        )
    validation_sessions = best[1]
    train = [item for item in items if item.session_id not in validation_sessions]
    validation = [item for item in items if item.session_id in validation_sessions]
    return train, validation
