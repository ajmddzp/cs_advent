from __future__ import annotations

import os
import re
import shutil
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(slots=True)
class AppSettings:
    project_root: Path = PROJECT_ROOT
    dataset_dir: Path = PROJECT_ROOT / "local_dataset" / "images"
    audio_dir: Path = PROJECT_ROOT / "audio_dataset"
    runtime_dir: Path = PROJECT_ROOT / "runtime_data"
    model_dir: Path = PROJECT_ROOT / "model_artifacts"
    map_name: str = "mirage"
    hotkey: str = "F8"
    sample_rate: int = 16_000
    max_recording_seconds: float = 3.0
    input_device: int | None = None
    input_device_name: str | None = None
    input_device_hostapi: str | None = None
    inference_device: str = "auto"

    @property
    def database_path(self) -> Path:
        return self.runtime_dir / "catalog.sqlite3"

    @property
    def settings_path(self) -> Path:
        return self.runtime_dir / "settings.yaml"

    @property
    def checkpoint_path(self) -> Path:
        return self.model_dir / f"{self.map_name}.pt"

    def ensure_directories(self) -> None:
        for path in (self.audio_dir, self.runtime_dir, self.model_dir):
            path.mkdir(parents=True, exist_ok=True)

    def save(self) -> None:
        self.ensure_directories()
        payload = asdict(self)
        for key, value in tuple(payload.items()):
            if isinstance(value, Path):
                payload[key] = str(value)
        temporary = self.settings_path.with_suffix(".yaml.tmp")
        serialized = yaml.safe_dump(
            payload, allow_unicode=True, sort_keys=False)
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(serialized)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, self.settings_path)

    @classmethod
    def load(cls, project_root: Path | None = None) -> "AppSettings":
        root = (project_root or PROJECT_ROOT).resolve()
        default = cls(
            project_root=root,
            dataset_dir=root / "local_dataset" / "images",
            audio_dir=root / "audio_dataset",
            runtime_dir=root / "runtime_data",
            model_dir=root / "model_artifacts",
        )
        if not default.settings_path.exists():
            default.ensure_directories()
            default.save()
            return default

        try:
            payload = yaml.safe_load(
                default.settings_path.read_text(encoding="utf-8")
            ) or {}
            if not isinstance(payload, dict):
                raise ValueError("settings root must be a mapping")
            allowed = {field.name for field in fields(cls)}
            payload = {key: value for key,
                       value in payload.items() if key in allowed}
            for key in (
                "project_root",
                "dataset_dir",
                "audio_dir",
                "runtime_dir",
                "model_dir",
            ):
                if key in payload:
                    payload[key] = Path(payload[key])
            settings = cls(**{**asdict(default), **payload})
            settings._validate()
        except Exception:
            backup = default.settings_path.with_name(
                f"settings.invalid-{datetime.now().strftime('%Y%m%d-%H%M%S')}.yaml"
            )
            shutil.copy2(default.settings_path, backup)
            default.save()
            return default
        settings.ensure_directories()
        return settings

    def _validate(self) -> None:
        if not isinstance(self.hotkey, str) or not self.hotkey.strip():
            raise ValueError("hotkey must be a non-empty string")
        normalized_hotkey = self.hotkey.casefold().strip()
        special_keys = {
            "space",
            "enter",
            "tab",
            "esc",
            "escape",
            "insert",
            "delete",
            "home",
            "end",
            "page_up",
            "page_down",
        }
        if not (
            len(normalized_hotkey) == 1
            or normalized_hotkey in special_keys
            or re.fullmatch(r"f(?:[1-9]|1[0-9]|2[0-4])", normalized_hotkey)
        ):
            raise ValueError("hotkey must be a supported single key")
        if not isinstance(self.map_name, str) or not self.map_name.strip():
            raise ValueError("map_name must be a non-empty string")
        if self.input_device is not None and not isinstance(self.input_device, int):
            raise ValueError("input_device must be an integer or null")
        for value in (self.input_device_name, self.input_device_hostapi):
            if value is not None and not isinstance(value, str):
                raise ValueError(
                    "input device identity fields must be strings or null")
        if self.sample_rate < 8_000 or self.sample_rate > 192_000:
            raise ValueError("sample_rate is outside the supported range")
        if self.max_recording_seconds <= 0 or self.max_recording_seconds > 30:
            raise ValueError(
                "max_recording_seconds is outside the supported range")
        if self.inference_device not in {"auto", "cpu", "cuda"}:
            raise ValueError("unsupported inference_device")
