from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import numpy as np
import soundfile as sf

from cs_advent.database import Catalog, Recording
from cs_advent.services.audio import inspect_audio
from cs_advent.services.training_data import TrainingDataService


BUNDLE_SCHEMA_VERSION = 1
MAX_RECORDINGS_PER_BUNDLE = 10_000
MAX_SINGLE_AUDIO_BYTES = 20 * 1024 * 1024
MAX_TOTAL_AUDIO_BYTES = 2 * 1024 * 1024 * 1024
RECORDING_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")


@dataclass(frozen=True, slots=True)
class BundleImportSummary:
    imported: int
    skipped_existing: int
    rejected_invalid: int
    speaker_id: str


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_archive_name(name: str) -> str:
    normalized = name.replace("\\", "/")
    path = PurePosixPath(normalized)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"压缩包包含不安全路径：{name}")
    return path.as_posix()


def _atomic_zip_replace(temporary: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    os.replace(temporary, destination)


def speaker_id_from_session(session_id: str) -> str:
    """Recover one stable speaker id from both current and legacy session names."""
    if "_time-" in session_id:
        return session_id.split("_time-", 1)[0]
    if "__" in session_id:
        return session_id.split("__", 1)[0]
    return ""


class FriendRecordingBundleService:
    def __init__(self, catalog: Catalog, audio_root: Path):
        self.catalog = catalog
        self.audio_root = Path(audio_root)

    def export_bundle(
        self,
        destination: Path,
        map_name: str,
        speaker_id: str,
        session_ids: set[str] | None = None,
    ) -> Path:
        lineups = self.catalog.list_lineups(map_name)
        lineup_by_id = {lineup.class_id: lineup for lineup in lineups}
        recordings = [
            recording
            for recording in self.catalog.list_recordings(enabled_only=True)
            if recording.class_id in lineup_by_id
            and recording.path.exists()
            and (session_ids is None or recording.session_id in session_ids)
        ]
        if not recordings:
            raise ValueError("没有可导出的有效录音")

        manifest_recordings: list[dict[str, object]] = []
        for recording in recordings:
            relative = f"audio/{recording.class_id}/{recording.recording_id}.wav"
            manifest_recordings.append(
                {
                    "recording_id": recording.recording_id,
                    "class_id": recording.class_id,
                    "audio_path": relative,
                    "session_id": recording.session_id,
                    "speaker_id": speaker_id,
                    "created_at": recording.created_at,
                    "sample_rate": recording.sample_rate,
                    "duration_seconds": recording.duration_seconds,
                    "sha256": _sha256_file(recording.path),
                    "quality": recording.quality,
                }
            )
        manifest = {
            "schema_version": BUNDLE_SCHEMA_VERSION,
            "bundle_type": "cs_advent_friend_recordings",
            "bundle_id": uuid.uuid4().hex,
            "map": map_name,
            "speaker_id": speaker_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "classes": [
                {
                    "class_id": lineup.class_id,
                    "label": lineup.label,
                    "image_sha256": lineup.file_hash,
                }
                for lineup in lineups
            ],
            "recordings": manifest_recordings,
        }
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        try:
            with zipfile.ZipFile(
                temporary,
                "w",
                compression=zipfile.ZIP_DEFLATED,
                compresslevel=6,
            ) as archive:
                archive.writestr(
                    "manifest.json",
                    json.dumps(manifest, ensure_ascii=False, indent=2),
                )
                for recording, item in zip(recordings, manifest_recordings):
                    archive.write(recording.path, str(item["audio_path"]))
            _atomic_zip_replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        return destination

    def import_bundle(self, source: Path, map_name: str) -> BundleImportSummary:
        source = Path(source)
        with zipfile.ZipFile(source, "r") as archive:
            members: dict[str, zipfile.ZipInfo] = {}
            for info in archive.infolist():
                safe_name = _safe_archive_name(info.filename)
                if safe_name in members:
                    raise ValueError(f"录音包包含重复文件名：{safe_name}")
                if (info.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError(f"录音包不能包含符号链接：{safe_name}")
                members[safe_name] = info
            manifest_info = members.get("manifest.json")
            if manifest_info is None or manifest_info.file_size > 5 * 1024 * 1024:
                raise ValueError("录音包缺少有效 manifest.json")
            manifest = json.loads(archive.read(manifest_info).decode("utf-8"))
            self._validate_manifest(manifest, map_name)
            items = manifest["recordings"]
            if len(items) > MAX_RECORDINGS_PER_BUNDLE:
                raise ValueError("录音包包含过多文件")
            total_size = 0
            for item in items:
                audio_path = _safe_archive_name(str(item["audio_path"]))
                info = members.get(audio_path)
                if info is None:
                    raise ValueError(f"录音包缺少文件：{audio_path}")
                if info.file_size > MAX_SINGLE_AUDIO_BYTES:
                    raise ValueError(f"单个音频文件过大：{audio_path}")
                total_size += info.file_size
            if total_size > MAX_TOTAL_AUDIO_BYTES:
                raise ValueError("录音包总大小超过限制")

            imported = 0
            skipped = 0
            rejected = 0
            for item in items:
                try:
                    outcome = self._import_one(archive, item, map_name)
                except (ValueError, OSError, RuntimeError):
                    rejected += 1
                else:
                    if outcome:
                        imported += 1
                    else:
                        skipped += 1
        return BundleImportSummary(
            imported=imported,
            skipped_existing=skipped,
            rejected_invalid=rejected,
            speaker_id=str(manifest.get("speaker_id", "")),
        )

    def _validate_manifest(self, manifest: object, map_name: str) -> None:
        if not isinstance(manifest, dict):
            raise ValueError("manifest 根节点必须是对象")
        if manifest.get("schema_version") != BUNDLE_SCHEMA_VERSION:
            raise ValueError("不支持的录音包版本")
        if manifest.get("bundle_type") != "cs_advent_friend_recordings":
            raise ValueError("不是朋友录音数据包")
        if manifest.get("map") != map_name:
            raise ValueError("录音包地图与当前地图不一致")
        if not isinstance(manifest.get("recordings"), list):
            raise ValueError("manifest recordings 字段无效")
        known_classes = {
            lineup.class_id: lineup.file_hash
            for lineup in self.catalog.list_lineups(map_name)
        }
        bundle_classes = {
            str(item.get("class_id")): str(item.get("image_sha256", ""))
            for item in manifest.get("classes", [])
            if isinstance(item, dict)
        }
        if bundle_classes != known_classes:
            raise ValueError("录音包类别快照与当前图片数据库不一致")

    def _import_one(
        self,
        archive: zipfile.ZipFile,
        item: object,
        map_name: str,
    ) -> bool:
        if not isinstance(item, dict):
            raise ValueError("录音条目无效")
        recording_id = str(item.get("recording_id", "")).casefold()
        if not RECORDING_ID_PATTERN.fullmatch(recording_id):
            raise ValueError("recording_id 无效")
        existing = self.catalog.get_recording(recording_id)
        if existing is not None:
            return False
        class_id = str(item.get("class_id", ""))
        lineup = self.catalog.get_lineup(class_id)
        if lineup is None or not lineup.active or lineup.map_name != map_name:
            raise ValueError("录音类别不存在")
        audio_path = _safe_archive_name(str(item.get("audio_path", "")))
        if not audio_path.casefold().endswith(".wav"):
            raise ValueError("录音文件必须是 WAV")
        data = archive.read(audio_path)
        if _sha256_bytes(data) != str(item.get("sha256", "")):
            raise ValueError("录音哈希校验失败")

        destination = self.audio_root / map_name / class_id / f"{recording_id}.wav"
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{recording_id}.importing.wav")
        try:
            with temporary.open("wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            samples, sample_rate = sf.read(
                temporary,
                dtype="float32",
                always_2d=True,
            )
            info = sf.info(temporary)
            if (
                sample_rate != 16_000
                or samples.shape[1] != 1
                or info.format != "WAV"
                or info.subtype != "PCM_16"
            ):
                raise ValueError("录音必须为 16kHz 单声道 PCM16 WAV")
            mono = np.asarray(samples[:, 0], dtype=np.float32)
            quality = inspect_audio(mono, sample_rate)
            if (
                quality.silent
                or quality.clipped
                or quality.too_short
                or quality.duration_seconds > 3.05
            ):
                raise ValueError("录音质量不合格")
            os.replace(temporary, destination)
            recording = Recording(
                recording_id=recording_id,
                class_id=class_id,
                path=destination,
                created_at=str(item.get("created_at") or datetime.now(timezone.utc).isoformat()),
                duration_seconds=quality.duration_seconds,
                sample_rate=sample_rate,
                session_id=str(item.get("session_id", ""))[:200],
                enabled=True,
                quality=quality.as_dict(),
            )
            try:
                self.catalog.add_recording(recording)
            except Exception:
                destination.unlink(missing_ok=True)
                raise
        finally:
            temporary.unlink(missing_ok=True)
        return True


class UbuntuTrainingBundleExporter:
    def __init__(
        self,
        catalog: Catalog,
        project_root: Path,
        audio_root: Path,
    ):
        self.catalog = catalog
        self.project_root = Path(project_root)
        self.audio_root = Path(audio_root)

    def export(
        self,
        destination: Path,
        map_name: str,
        include_pretrained: bool = True,
    ) -> Path:
        lineups = self.catalog.list_lineups(map_name)
        class_to_index = {
            lineup.class_id: index for index, lineup in enumerate(lineups)
        }
        quality_service = TrainingDataService(self.catalog)
        recordings = [
            recording
            for recording in self.catalog.list_recordings(enabled_only=True)
            if recording.class_id in class_to_index
            and quality_service.recording_is_usable(recording)
        ]
        manifest_items = []
        for recording in recordings:
            relative = f"audio/{recording.class_id}/{recording.recording_id}.wav"
            speaker_id = speaker_id_from_session(recording.session_id)
            manifest_items.append(
                {
                    "recording_id": recording.recording_id,
                    "class_id": recording.class_id,
                    "audio_path": relative,
                    "session_id": recording.session_id,
                    "speaker_id": speaker_id,
                    "sample_rate": recording.sample_rate,
                    "duration_seconds": recording.duration_seconds,
                    "sha256": _sha256_file(recording.path),
                    "quality": recording.quality,
                }
            )
        revision = "3991242c806928916fff4a8c0e4f76acf661b743"
        manifest = {
            "schema_version": BUNDLE_SCHEMA_VERSION,
            "bundle_type": "cs_advent_training",
            "map": map_name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "model_name": "TencentGameMate/chinese-wav2vec2-base",
            "model_revision": revision,
            "pretrained_model_path": (
                "pretrained/chinese-wav2vec2-base" if include_pretrained else None
            ),
            "classes": [
                {
                    "class_id": lineup.class_id,
                    "index": class_to_index[lineup.class_id],
                    "label": lineup.label,
                }
                for lineup in lineups
            ],
            "recordings": manifest_items,
        }
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        trainer_root = self.project_root / "ubuntu_training"
        if not trainer_root.exists():
            raise ValueError("ubuntu_training 目录尚未生成")
        try:
            with zipfile.ZipFile(
                temporary,
                "w",
                compression=zipfile.ZIP_DEFLATED,
                compresslevel=3,
                allowZip64=True,
            ) as archive:
                archive.writestr(
                    "manifest.json",
                    json.dumps(manifest, ensure_ascii=False, indent=2),
                )
                for recording, item in zip(recordings, manifest_items):
                    archive.write(recording.path, str(item["audio_path"]))
                self._add_tree(archive, trainer_root, "trainer")
                if include_pretrained:
                    snapshot = (
                        self.project_root
                        / "model_artifacts"
                        / "hf_cache"
                        / "hub"
                        / "models--TencentGameMate--chinese-wav2vec2-base"
                        / "snapshots"
                        / revision
                    )
                    if not snapshot.exists():
                        raise ValueError("本机缺少固定 revision 的预训练模型缓存")
                    for name in ("config.json", "pytorch_model.bin"):
                        path = snapshot / name
                        if not path.exists():
                            raise ValueError(f"预训练缓存缺少 {name}")
                        archive.write(
                            path,
                            f"pretrained/chinese-wav2vec2-base/{name}",
                        )
            _atomic_zip_replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        return destination

    @staticmethod
    def _add_tree(
        archive: zipfile.ZipFile,
        source_root: Path,
        archive_root: str,
    ) -> None:
        for path in source_root.rglob("*"):
            if (
                not path.is_file()
                or "__pycache__" in path.parts
                or path.suffix in {".pyc", ".pyo"}
            ):
                continue
            relative = path.relative_to(source_root).as_posix()
            archive.write(path, f"{archive_root}/{relative}")
