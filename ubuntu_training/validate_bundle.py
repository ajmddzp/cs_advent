from __future__ import annotations

import argparse
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from bundle_data import load_bundle, split_by_session


def validate(bundle_dir: Path, validation_ratio: float, seed: int) -> int:
    try:
        bundle = load_bundle(bundle_dir)
    except (ValueError, OSError) as exc:
        print(f"[ERROR] {exc}")
        return 2
    errors: list[str] = []
    warnings: list[str] = []
    counts = Counter(item.class_id for item in bundle.items)
    sessions: dict[str, set[str]] = defaultdict(set)
    seen_paths: set[Path] = set()
    for item in bundle.items:
        sessions[item.class_id].add(item.session_id)
        if item.class_id not in bundle.class_to_index:
            errors.append(f"manifest 未声明类别：{item.class_id}")
        if item.path in seen_paths:
            warnings.append(f"音频重复引用：{item.path}")
        seen_paths.add(item.path)
        if not item.path.is_file():
            errors.append(f"音频不存在：{item.path}")
            continue
        try:
            info = sf.info(item.path)
            if info.frames <= 0 or info.samplerate <= 0:
                errors.append(f"空/无效音频：{item.path}")
                continue
            samples, _ = sf.read(item.path, dtype="float32", always_2d=True)
            if not np.isfinite(samples).all():
                errors.append(f"包含 NaN/Inf：{item.path}")
            peak = float(np.max(np.abs(samples)))
            if peak < 1e-4:
                warnings.append(f"疑似静音：{item.path}")
            if peak >= 0.999:
                warnings.append(f"疑似削波：{item.path}")
            seconds = info.frames / info.samplerate
            if (
                item.declared_sample_rate is not None
                and item.declared_sample_rate != info.samplerate
            ):
                errors.append(
                    f"采样率与 manifest 不符：{item.path} "
                    f"({info.samplerate} != {item.declared_sample_rate})"
                )
            if (
                item.declared_duration is not None
                and abs(item.declared_duration - seconds) > 0.02
            ):
                errors.append(
                    f"时长与 manifest 不符：{item.path} "
                    f"({seconds:.3f} != {item.declared_duration:.3f})"
                )
            if item.sha256:
                digest = hashlib.sha256(item.path.read_bytes()).hexdigest()
                if digest != item.sha256:
                    errors.append(f"SHA-256 不匹配：{item.path}")
            if seconds < 0.2:
                warnings.append(f"过短（{seconds:.2f}s）：{item.path}")
            if seconds > 3.0:
                warnings.append(f"超过 3 秒，将被截断：{item.path}")
        except (RuntimeError, OSError) as exc:
            errors.append(f"无法读取 {item.path}: {exc}")
    missing = set(bundle.class_to_index) - set(counts)
    if missing:
        errors.append("没有录音的类别：" + ", ".join(sorted(missing)))
    for class_id in bundle.class_to_index:
        if len(sessions[class_id]) < 2:
            errors.append(f"{class_id} 只有 {len(sessions[class_id])} 个 session（至少 2）")
        if counts[class_id] < 2:
            errors.append(f"{class_id} 只有 {counts[class_id]} 条录音")
    if not errors:
        try:
            train, validation = split_by_session(
                bundle.items, validation_ratio, seed
            )
            print(
                f"[OK] group split: train={len(train)}, validation={len(validation)}, "
                f"sessions={len({item.session_id for item in bundle.items})}"
            )
        except ValueError as exc:
            errors.append(str(exc))
    print(
        f"map={bundle.map_name} classes={len(bundle.class_to_index)} "
        f"recordings={len(bundle.items)}"
    )
    for class_id in bundle.class_to_index:
        print(
            f"  {class_id}: recordings={counts[class_id]}, "
            f"sessions={len(sessions[class_id])}, label={bundle.labels[class_id]}"
        )
    for warning in warnings:
        print(f"[WARN] {warning}")
    for error in errors:
        print(f"[ERROR] {error}")
    return 2 if errors else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="验证跨平台语音训练 bundle")
    parser.add_argument("bundle", type=Path, help="含 manifest.json 的 bundle 目录")
    parser.add_argument("--validation-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20260726)
    args = parser.parse_args()
    if not 0 < args.validation_ratio < 1:
        parser.error("--validation-ratio 必须在 0 和 1 之间")
    return validate(args.bundle, args.validation_ratio, args.seed)


if __name__ == "__main__":
    raise SystemExit(main())
