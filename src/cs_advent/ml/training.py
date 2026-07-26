from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from cs_advent.config import AppSettings
from cs_advent.database import Catalog
from cs_advent.ml.data import (
    WaveformDataset,
    build_items,
    collate_waveforms,
    split_by_session,
)
from cs_advent.ml.model import LineupAudioClassifier
from cs_advent.services.training_data import TrainingDataService


@dataclass(slots=True)
class TrainingBundle:
    model: LineupAudioClassifier
    train_loader: DataLoader
    validation_loader: DataLoader
    class_to_index: dict[str, int]
    labels: dict[str, str]
    map_name: str
    config: dict[str, object]


class TrainingNotReadyError(RuntimeError):
    pass


def load_training_config(settings: AppSettings) -> dict[str, object]:
    path = settings.project_root / "configs" / "training.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def write_class_snapshot(
    settings: AppSettings,
    catalog: Catalog,
) -> Path:
    lineups = catalog.list_lineups(settings.map_name)
    class_to_index = {
        lineup.class_id: index for index, lineup in enumerate(lineups)
    }
    payload = {
        "map": settings.map_name,
        "class_to_index": class_to_index,
        "labels": {lineup.class_id: lineup.label for lineup in lineups},
        "images": {
            lineup.class_id: str(lineup.image_path) for lineup in lineups
        },
    }
    destination = settings.model_dir / f"{settings.map_name}_classes.json"
    settings.model_dir.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return destination


def prepare_training(
    settings: AppSettings,
    allow_incomplete: bool = False,
    load_pretrained: bool = True,
) -> TrainingBundle | None:
    catalog = Catalog(settings.database_path)
    catalog.scan_images(settings.dataset_dir, settings.map_name)
    config = load_training_config(settings)
    readiness = TrainingDataService(
        catalog,
        minimum_recordings=int(config["minimum_recordings_per_class"]),
        minimum_sessions=int(config["minimum_sessions_per_class"]),
    ).report(settings.map_name)
    write_class_snapshot(settings, catalog)
    if not readiness.ready and not allow_incomplete:
        raise TrainingNotReadyError(
            "语音数据尚未达到训练条件；请先运行 cs-advent-preflight 查看详情"
        )
    if not load_pretrained:
        return None

    class_to_index = catalog.create_class_index(settings.map_name)
    data_service = TrainingDataService(catalog)
    recordings = [
        recording
        for recording in catalog.list_recordings(enabled_only=True)
        if data_service.recording_is_usable(recording)
    ]
    items = build_items(recordings, class_to_index)
    try:
        train_items, validation_items = split_by_session(
            items,
            validation_ratio=float(config["validation_ratio"]),
            seed=int(config["random_seed"]),
        )
    except ValueError as exc:
        raise TrainingNotReadyError(str(exc)) from exc
    if not train_items or not validation_items:
        raise TrainingNotReadyError("训练集或验证集为空")

    model = LineupAudioClassifier.from_pretrained(
        model_name=str(config["model_name"]),
        num_labels=len(class_to_index),
        dropout=float(config["dropout"]),
        revision=str(config.get("model_revision") or "main"),
    )
    if bool(config["freeze_feature_encoder"]):
        model.freeze_feature_encoder()
    if bool(config["freeze_transformer"]):
        model.freeze_transformer()
    model.unfreeze_last_layers(int(config["unfreeze_last_n_layers"]))

    dataset_arguments = {
        "sample_rate": int(config["sample_rate"]),
        "max_duration_seconds": float(config["max_duration_seconds"]),
    }
    train_dataset = WaveformDataset(train_items, **dataset_arguments)
    validation_dataset = WaveformDataset(validation_items, **dataset_arguments)
    loader_arguments = {
        "batch_size": int(config["batch_size"]),
        "collate_fn": partial(
            collate_waveforms,
            max_samples=int(
                int(config["sample_rate"])
                * float(config["max_duration_seconds"])
            ),
        ),
        "num_workers": 0,
    }
    return TrainingBundle(
        model=model,
        train_loader=DataLoader(train_dataset, shuffle=True, **loader_arguments),
        validation_loader=DataLoader(
            validation_dataset,
            shuffle=False,
            **loader_arguments,
        ),
        class_to_index=class_to_index,
        labels={
            lineup.class_id: lineup.label
            for lineup in catalog.list_lineups(settings.map_name)
        },
        map_name=settings.map_name,
        config=config,
    )


def checkpoint_payload(
    bundle: TrainingBundle,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    scheduler: torch.optim.lr_scheduler.LRScheduler | object | None = None,
    scaler: torch.amp.GradScaler | None = None,
    best_validation_accuracy: float = 0.0,
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "map_name": bundle.map_name,
        "model_name": bundle.config["model_name"],
        "model_revision": bundle.config.get("model_revision", "main"),
        "encoder_config": bundle.model.encoder.config.to_dict(),
        "dropout": bundle.config["dropout"],
        "class_to_index": bundle.class_to_index,
        "labels": bundle.labels,
        "model_state_dict": bundle.model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": (
            scheduler.state_dict() if scheduler is not None else None
        ),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "epoch": epoch,
        "best_validation_accuracy": best_validation_accuracy,
        "sample_rate": bundle.config["sample_rate"],
        "max_duration_seconds": bundle.config["max_duration_seconds"],
        "preprocessing": {
            "waveform_dtype": "float32",
            "normalize": False,
            "resample_before_model": False,
            "encoder_attention_mask": "disabled_for_group_norm",
            "pooling_attention_mask": True,
        },
        "training_config": bundle.config,
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        ),
        "numpy_rng_state": np.random.get_state(),
        "python_rng_state": random.getstate(),
    }


def _run_epoch(
    bundle: TrainingBundle,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> tuple[float, float]:
    training = optimizer is not None
    bundle.model.train(training)
    total_loss = 0.0
    correct = 0
    total = 0
    use_amp = device.type == "cuda"
    for batch in loader:
        input_values = batch["input_values"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                output = bundle.model(input_values, attention_mask)
                loss = criterion(output.logits, labels)
            if training:
                assert scaler is not None
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        total_loss += float(loss.detach()) * len(labels)
        correct += int((output.logits.argmax(dim=-1) == labels).sum())
        total += len(labels)
    return total_loss / max(1, total), correct / max(1, total)


def train(settings: AppSettings, resume_path: Path | None = None) -> Path:
    config = load_training_config(settings)
    seed = int(config["random_seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    bundle = prepare_training(settings)
    assert bundle is not None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle.model.to(device)
    trainable = [parameter for parameter in bundle.model.parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError("没有可训练参数，请检查冻结配置")
    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(bundle.config["learning_rate"]),
        weight_decay=float(bundle.config["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    criterion = nn.CrossEntropyLoss()
    best_accuracy = -1.0
    start_epoch = 1
    best_path = settings.checkpoint_path
    latest_path = settings.model_dir / f"{settings.map_name}_latest.pt"
    if resume_path is not None:
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
        if checkpoint.get("class_to_index") != bundle.class_to_index:
            raise TrainingNotReadyError(
                "checkpoint 类别映射与当前图片数据库不一致，拒绝恢复训练"
            )
        bundle.model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if checkpoint.get("scheduler_state_dict"):
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if checkpoint.get("scaler_state_dict"):
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        best_accuracy = float(checkpoint.get("best_validation_accuracy", -1.0))
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        if checkpoint.get("torch_rng_state") is not None:
            torch.set_rng_state(checkpoint["torch_rng_state"])
        if torch.cuda.is_available() and checkpoint.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])
        if checkpoint.get("numpy_rng_state") is not None:
            np.random.set_state(checkpoint["numpy_rng_state"])
        if checkpoint.get("python_rng_state") is not None:
            random.setstate(checkpoint["python_rng_state"])

    for epoch in range(start_epoch, int(bundle.config["epochs"]) + 1):
        train_loss, train_accuracy = _run_epoch(
            bundle,
            bundle.train_loader,
            device,
            criterion,
            optimizer,
            scaler,
        )
        validation_loss, validation_accuracy = _run_epoch(
            bundle,
            bundle.validation_loader,
            device,
            criterion,
        )
        scheduler.step(validation_accuracy)
        print(
            f"epoch={epoch} train_loss={train_loss:.4f} "
            f"train_acc={train_accuracy:.3f} val_loss={validation_loss:.4f} "
            f"val_acc={validation_accuracy:.3f}",
            flush=True,
        )
        best_accuracy = max(best_accuracy, validation_accuracy)
        payload = checkpoint_payload(
            bundle,
            optimizer,
            epoch,
            scheduler,
            scaler,
            best_accuracy,
        )
        _atomic_torch_save(payload, latest_path)
        if validation_accuracy >= best_accuracy:
            _atomic_torch_save(payload, best_path)
    return best_path


def _atomic_torch_save(payload: dict[str, object], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)


def main() -> int:
    parser = argparse.ArgumentParser(description="训练 CS2 道具语音分类器")
    parser.add_argument(
        "--yes",
        action="store_true",
        help="确认开始正式训练；没有该参数时只执行训练前检查",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help="从已有 checkpoint 恢复优化器、调度器、AMP 和随机状态",
    )
    args = parser.parse_args()
    settings = AppSettings.load()
    catalog = Catalog(settings.database_path)
    catalog.scan_images(settings.dataset_dir, settings.map_name)
    snapshot = write_class_snapshot(settings, catalog)
    if not args.yes:
        print(f"类别快照已生成：{snapshot}")
        print("尚未开始训练；准备好录音后使用 cs-advent-train --yes")
        return 0
    try:
        checkpoint = train(settings, args.resume)
    except TrainingNotReadyError as exc:
        print(str(exc))
        return 2
    print(f"训练完成：{checkpoint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
