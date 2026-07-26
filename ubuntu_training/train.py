from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from bundle_data import AudioDataset, Bundle, collate_fixed, load_bundle, split_by_session
from model import LineupAudioClassifier
from validate_bundle import validate


MODEL_NAME = "TencentGameMate/chinese-wav2vec2-base"
MODEL_REVISION = "3991242c806928916fff4a8c0e4f76acf661b743"
SAMPLE_RATE = 16_000
DURATION_SECONDS = 3.0
MAX_SAMPLES = 48_000


@dataclass(slots=True)
class Metrics:
    loss: float
    accuracy: float
    correct: int
    count: int
    confusion: list[list[int]]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def amp_dtype(mode: str, device: torch.device) -> torch.dtype | None:
    if device.type != "cuda" or mode == "off":
        return None
    if mode == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("当前 GPU/PyTorch 不支持 BF16")
        return torch.bfloat16
    if mode == "fp16":
        return torch.float16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def autocast_context(device: torch.device, dtype: torch.dtype | None):
    if dtype is None:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def make_loaders(
    bundle: Bundle,
    train_items,
    validation_items,
    batch_size: int,
    workers: int,
) -> tuple[DataLoader, DataLoader]:
    common = {
        "batch_size": batch_size,
        "num_workers": workers,
        "pin_memory": True,
        "persistent_workers": workers > 0,
        "collate_fn": collate_fixed,
    }
    train_dataset = AudioDataset(train_items, bundle.class_to_index)
    validation_dataset = AudioDataset(validation_items, bundle.class_to_index)
    return (
        DataLoader(train_dataset, shuffle=True, drop_last=False, **common),
        DataLoader(validation_dataset, shuffle=False, drop_last=False, **common),
    )


def class_weight(bundle: Bundle, train_items, device: torch.device) -> torch.Tensor:
    counts = Counter(item.class_id for item in train_items)
    values = [
        1.0 / max(1, counts[class_id]) ** 0.5
        for class_id, _ in sorted(bundle.class_to_index.items(), key=lambda pair: pair[1])
    ]
    weights = torch.tensor(values, dtype=torch.float32, device=device)
    return weights / weights.mean()


def run_epoch(
    model: LineupAudioClassifier,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    dtype: torch.dtype | None,
    num_classes: int,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    accumulation: int = 1,
    max_grad_norm: float = 1.0,
) -> Metrics:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total = 0
    correct = 0
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    if training:
        optimizer.zero_grad(set_to_none=True)
    for step, batch in enumerate(
        tqdm(loader, leave=False, desc="train" if training else "valid"), 1
    ):
        inputs = batch["input_values"].to(device, non_blocking=True)
        mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        with torch.set_grad_enabled(training):
            with autocast_context(device, dtype):
                logits = model(inputs, mask).logits
                raw_loss = criterion(logits, labels)
                loss = raw_loss / accumulation
            if training:
                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                should_step = step % accumulation == 0 or step == len(loader)
                if should_step:
                    if scaler is not None:
                        scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad],
                        max_grad_norm,
                    )
                    if scaler is not None:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
        predictions = logits.detach().argmax(-1)
        total_loss += float(raw_loss.detach()) * len(labels)
        total += len(labels)
        correct += int((predictions == labels).sum())
        for truth, prediction in zip(labels.detach().cpu(), predictions.cpu()):
            confusion[int(truth), int(prediction)] += 1
    return Metrics(
        loss=total_loss / max(1, total),
        accuracy=correct / max(1, total),
        correct=correct,
        count=total,
        confusion=confusion.tolist(),
    )


def trainable_parameters(model: nn.Module) -> Iterator[nn.Parameter]:
    return (parameter for parameter in model.parameters() if parameter.requires_grad)


def optimizer_for(
    model: LineupAudioClassifier,
    encoder_lr: float,
    head_lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    encoder = [
        parameter for parameter in model.encoder.parameters() if parameter.requires_grad
    ]
    encoder_ids = {id(parameter) for parameter in encoder}
    head = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in encoder_ids
    ]
    groups: list[dict[str, object]] = []
    if encoder:
        groups.append({"params": encoder, "lr": encoder_lr})
    if head:
        groups.append({"params": head, "lr": head_lr})
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


def checkpoint_payload(
    bundle: Bundle,
    model: LineupAudioClassifier,
    args: argparse.Namespace,
    epoch: int,
    stage: int,
    best_accuracy: float,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    scaler: torch.amp.GradScaler | None,
) -> dict[str, object]:
    training_config = {
        key: value if not isinstance(value, Path) else str(value)
        for key, value in vars(args).items()
    }
    return {
        "schema_version": 1,
        "map_name": bundle.map_name,
        "model_name": args.model_name,
        "model_revision": args.model_revision,
        "encoder_config": model.encoder.config.to_dict(),
        "dropout": args.dropout,
        "class_to_index": bundle.class_to_index,
        "labels": bundle.labels,
        "model_state_dict": {
            key: value.detach().cpu() for key, value in model.state_dict().items()
        },
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "epoch": epoch,
        "stage": stage,
        "best_validation_accuracy": best_accuracy,
        "sample_rate": SAMPLE_RATE,
        "max_duration_seconds": DURATION_SECONDS,
        "preprocessing": {
            "waveform_dtype": "float32",
            "normalize": False,
            "resample_before_model": False,
            "encoder_attention_mask": "disabled_for_group_norm",
            "pooling_attention_mask": True,
            "fixed_samples": MAX_SAMPLES,
        },
        "training_config": training_config,
    }


def atomic_save(payload: dict[str, object], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)


def write_confusion(
    path: Path,
    confusion: list[list[int]],
    bundle: Bundle,
) -> None:
    by_index = [
        key for key, _ in sorted(bundle.class_to_index.items(), key=lambda pair: pair[1])
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["truth\\prediction", *by_index])
        for class_id, row in zip(by_index, confusion):
            writer.writerow([class_id, *row])


def train_stage(
    *,
    stage: int,
    epochs: int,
    model: LineupAudioClassifier,
    bundle: Bundle,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    dtype: torch.dtype | None,
    args: argparse.Namespace,
    output_dir: Path,
    best_accuracy: float,
    start_epoch: int = 1,
    resume_payload: dict[str, object] | None = None,
) -> float:
    optimizer = optimizer_for(
        model, args.encoder_lr, args.head_lr if stage == 1 else args.stage2_head_lr,
        args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )
    scaler = (
        torch.amp.GradScaler("cuda")
        if device.type == "cuda" and dtype == torch.float16
        else None
    )
    if resume_payload is not None and int(resume_payload.get("stage", 0)) == stage:
        if resume_payload.get("optimizer_state_dict"):
            optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
        if resume_payload.get("scheduler_state_dict"):
            scheduler.load_state_dict(resume_payload["scheduler_state_dict"])
        if scaler is not None and resume_payload.get("scaler_state_dict"):
            scaler.load_state_dict(resume_payload["scaler_state_dict"])
    no_improvement = 0
    for epoch in range(start_epoch, epochs + 1):
        started = time.perf_counter()
        train_metrics = run_epoch(
            model, train_loader, criterion, device, dtype,
            len(bundle.class_to_index), optimizer, scaler,
            args.accumulation, args.max_grad_norm,
        )
        validation_metrics = run_epoch(
            model, validation_loader, criterion, device, dtype,
            len(bundle.class_to_index),
        )
        scheduler.step(validation_metrics.accuracy)
        improved = validation_metrics.accuracy > best_accuracy
        if improved:
            best_accuracy = validation_metrics.accuracy
            no_improvement = 0
        else:
            no_improvement += 1
        payload = checkpoint_payload(
            bundle,
            model,
            args,
            epoch,
            stage,
            best_accuracy,
            optimizer,
            scheduler,
            scaler,
        )
        atomic_save(payload, output_dir / "latest.pt")
        if improved:
            atomic_save(payload, output_dir / f"{bundle.map_name}_best.pt")
            write_confusion(
                output_dir / "best_confusion.csv",
                validation_metrics.confusion,
                bundle,
            )
        metrics_line = {
            "stage": stage,
            "epoch": epoch,
            "seconds": round(time.perf_counter() - started, 3),
            "train": asdict(train_metrics),
            "validation": asdict(validation_metrics),
            "best_validation_accuracy": best_accuracy,
        }
        with (output_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(metrics_line, ensure_ascii=False) + "\n")
        print(
            f"stage={stage} epoch={epoch}/{epochs} "
            f"train_loss={train_metrics.loss:.4f} train_acc={train_metrics.accuracy:.3f} "
            f"val_loss={validation_metrics.loss:.4f} "
            f"val_acc={validation_metrics.accuracy:.3f} best={best_accuracy:.3f}",
            flush=True,
        )
        if args.early_stopping > 0 and no_improvement >= args.early_stopping:
            print(f"stage={stage} early stopping")
            break
    return best_accuracy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CS Advent Ubuntu 独立训练器")
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--model-name",
        default=None,
        help="覆盖 manifest/默认模型；可以是本地 Hugging Face 模型目录",
    )
    parser.add_argument("--model-revision", default=None)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--accumulation", type=int, default=1)
    parser.add_argument("--stage1-epochs", type=int, default=10)
    parser.add_argument("--stage2-epochs", type=int, default=15)
    parser.add_argument("--unfreeze-last-layers", type=int, default=2)
    parser.add_argument("--head-lr", type=float, default=3e-4)
    parser.add_argument("--stage2-head-lr", type=float, default=1e-4)
    parser.add_argument("--encoder-lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--validation-ratio", type=float, default=0.2)
    parser.add_argument("--early-stopping", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260726)
    parser.add_argument("--amp", choices=("auto", "bf16", "fp16", "off"), default="auto")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--skip-validation", action="store_true")
    parser.add_argument(
        "--split-by-speaker",
        action="store_true",
        help="按 speaker_id 隔离训练/验证；用于评估对未见玩家的泛化",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help="从 latest.pt 恢复模型、阶段、epoch、优化器、调度器和 AMP scaler",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.skip_validation:
        result = validate(args.bundle, args.validation_ratio, args.seed)
        if result:
            return result
    seed_everything(args.seed)
    if not args.cpu and not torch.cuda.is_available():
        raise RuntimeError("未检测到 CUDA；如确需 CPU 训练请显式传 --cpu")
    device = torch.device("cpu" if args.cpu else "cuda")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    dtype = amp_dtype(args.amp, device)
    print(f"device={device} amp={dtype or 'off'}")

    bundle = load_bundle(args.bundle)
    if args.model_name is None:
        args.model_name = (
            str(bundle.pretrained_model_path)
            if bundle.pretrained_model_path is not None
            else bundle.model_name or MODEL_NAME
        )
    if args.model_revision is None:
        args.model_revision = (
            None
            if bundle.pretrained_model_path is not None
            else bundle.model_revision or MODEL_REVISION
        )
    split_items = bundle.items
    split_group_name = "session"
    if args.split_by_speaker:
        missing_speakers = [
            item.recording_id for item in bundle.items if not item.speaker_id
        ]
        if missing_speakers:
            raise ValueError(
                "--split-by-speaker 要求每条录音都有 speaker_id；缺失："
                + ", ".join(missing_speakers[:10])
            )
        split_items = [
            replace(item, session_id=f"speaker:{item.speaker_id}")
            for item in bundle.items
        ]
        split_group_name = "speaker"
    train_items, validation_items = split_by_session(
        split_items, args.validation_ratio, args.seed
    )
    train_sessions = {item.session_id for item in train_items}
    validation_sessions = {item.session_id for item in validation_items}
    assert train_sessions.isdisjoint(validation_sessions)
    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    split_snapshot = {
        "seed": args.seed,
        "validation_ratio": args.validation_ratio,
        "group_by": split_group_name,
        "train_sessions": sorted(train_sessions),
        "validation_sessions": sorted(validation_sessions),
        "train_recordings": len(train_items),
        "validation_recordings": len(validation_items),
    }
    (output_dir / "split.json").write_text(
        json.dumps(split_snapshot, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    train_loader, validation_loader = make_loaders(
        bundle, train_items, validation_items, args.batch_size, args.workers
    )
    model = LineupAudioClassifier.from_pretrained(
        args.model_name,
        len(bundle.class_to_index),
        args.dropout,
        args.model_revision or None,
    )
    model.freeze_encoder()
    model.to(device)
    criterion = nn.CrossEntropyLoss(class_weight(bundle, train_items, device))
    best_accuracy = -1.0
    resume_payload: dict[str, object] | None = None
    resume_stage = 1
    resume_epoch = 1
    if args.resume is not None:
        resume_payload = torch.load(args.resume, map_location="cpu", weights_only=False)
        if int(resume_payload.get("schema_version", 0)) != 1:
            raise ValueError("resume checkpoint schema 不兼容")
        if resume_payload.get("class_to_index") != bundle.class_to_index:
            raise ValueError("resume checkpoint 类别索引与 bundle 不一致")
        model.load_state_dict(resume_payload["model_state_dict"])
        resume_stage = int(resume_payload.get("stage", 1))
        resume_epoch = int(resume_payload.get("epoch", 0)) + 1
        best_accuracy = float(
            resume_payload.get("best_validation_accuracy", best_accuracy)
        )
        print(
            f"resume={args.resume} stage={resume_stage} "
            f"next_epoch={resume_epoch} best={best_accuracy:.3f}"
        )
    if args.stage1_epochs > 0 and resume_stage <= 1 and resume_epoch <= args.stage1_epochs:
        print("Stage 1：冻结 Wav2Vec2，只训练 pooling 后的分类部分")
        best_accuracy = train_stage(
            stage=1, epochs=args.stage1_epochs, model=model, bundle=bundle,
            train_loader=train_loader, validation_loader=validation_loader,
            criterion=criterion, device=device, dtype=dtype, args=args,
            output_dir=output_dir, best_accuracy=best_accuracy,
            start_epoch=resume_epoch if resume_stage == 1 else 1,
            resume_payload=resume_payload if resume_stage == 1 else None,
        )
    if args.stage2_epochs > 0:
        print(f"Stage 2：解冻最后 {args.unfreeze_last_layers} 个 Transformer 层")
        model.unfreeze_last_layers(args.unfreeze_last_layers)
        stage2_start = resume_epoch if resume_stage == 2 else 1
        if stage2_start <= args.stage2_epochs:
            best_accuracy = train_stage(
                stage=2, epochs=args.stage2_epochs, model=model, bundle=bundle,
                train_loader=train_loader, validation_loader=validation_loader,
                criterion=criterion, device=device, dtype=dtype, args=args,
                output_dir=output_dir, best_accuracy=best_accuracy,
                start_epoch=stage2_start,
                resume_payload=resume_payload if resume_stage == 2 else None,
            )
    best_path = output_dir / f"{bundle.map_name}_best.pt"
    print(f"训练完成，Windows 兼容 checkpoint：{best_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
