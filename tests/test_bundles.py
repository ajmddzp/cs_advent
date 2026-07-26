from pathlib import Path
import json
import zipfile

import numpy as np

from cs_advent.database import Catalog
from cs_advent.services.audio import RecordingService
from cs_advent.services.bundles import (
    FriendRecordingBundleService,
    UbuntuTrainingBundleExporter,
    speaker_id_from_session,
)


def _catalog_with_one_lineup(root: Path) -> tuple[Catalog, str]:
    images = root / "images"
    images.mkdir(parents=True)
    (images / "T-拱门内侧烟__左键_站立投掷.png").write_bytes(b"same-image")
    catalog = Catalog(root / "catalog.sqlite3")
    catalog.scan_images(images, "mirage")
    return catalog, catalog.list_lineups("mirage")[0].class_id


def test_friend_bundle_round_trip_is_idempotent(tmp_path: Path) -> None:
    source_catalog, class_id = _catalog_with_one_lineup(tmp_path / "source")
    source_audio = tmp_path / "source" / "audio"
    recorder = RecordingService(source_catalog, source_audio)
    samples = np.sin(np.linspace(0, 100, 16_000, dtype=np.float32)) * 0.1
    recording = recorder.save(
        samples,
        "mirage",
        class_id,
        "friend_a__session_1",
    )
    bundle = tmp_path / "friend.zip"
    FriendRecordingBundleService(source_catalog, source_audio).export_bundle(
        bundle,
        "mirage",
        "friend_a",
        {recording.session_id},
    )

    target_catalog, target_class_id = _catalog_with_one_lineup(tmp_path / "target")
    assert target_class_id == class_id
    importer = FriendRecordingBundleService(
        target_catalog,
        tmp_path / "target" / "audio",
    )
    first = importer.import_bundle(bundle, "mirage")
    second = importer.import_bundle(bundle, "mirage")

    assert first.imported == 1
    assert first.rejected_invalid == 0
    assert second.imported == 0
    assert second.skipped_existing == 1
    imported = target_catalog.get_recording(recording.recording_id)
    assert imported is not None
    assert imported.path.exists()


def test_speaker_id_supports_current_and_legacy_sessions() -> None:
    assert (
        speaker_id_from_session("speaker-小王_time-20260726-120000_abc123")
        == "speaker-小王"
    )
    assert speaker_id_from_session("friend_a__session_2") == "friend_a"
    assert speaker_id_from_session("session_20260726_120000") == ""


def test_ubuntu_export_keeps_same_speaker_across_sessions(tmp_path: Path) -> None:
    catalog, class_id = _catalog_with_one_lineup(tmp_path / "project")
    audio_root = tmp_path / "project" / "audio"
    recorder = RecordingService(catalog, audio_root)
    samples = np.sin(np.linspace(0, 100, 16_000, dtype=np.float32)) * 0.1
    for suffix in ("20260726-120000_a1b2c3", "20260727-120000_d4e5f6"):
        recorder.save(
            samples,
            "mirage",
            class_id,
            f"speaker-小王_time-{suffix}",
        )
    trainer = tmp_path / "project" / "ubuntu_training"
    trainer.mkdir()
    (trainer / "train.py").write_text("# standalone trainer", encoding="utf-8")
    bundle = tmp_path / "exports" / "nested" / "training.zip"
    UbuntuTrainingBundleExporter(
        catalog,
        tmp_path / "project",
        audio_root,
    ).export(bundle, "mirage", include_pretrained=False)

    with zipfile.ZipFile(bundle) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    assert {
        item["speaker_id"] for item in manifest["recordings"]
    } == {"speaker-小王"}
