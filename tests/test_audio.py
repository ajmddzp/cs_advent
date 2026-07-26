from pathlib import Path

import numpy as np
import pytest

from cs_advent.database import Catalog
from cs_advent.services.audio import AudioCaptureService, RecordingService, inspect_audio


def test_audio_quality_flags() -> None:
    silent = np.zeros(16_000, dtype=np.float32)
    quality = inspect_audio(silent, 16_000)
    assert quality.duration_seconds == 1.0
    assert quality.silent
    assert not quality.too_short


def test_capture_start_failure_resets_state(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("device unavailable")

    monkeypatch.setattr("cs_advent.services.audio.sd.InputStream", fail)
    monkeypatch.setattr(
        "cs_advent.services.audio.sd.query_devices",
        lambda *args, **kwargs: {"default_samplerate": 48_000},
    )
    capture = AudioCaptureService()
    with pytest.raises(RuntimeError, match="device unavailable"):
        capture.start()
    assert not capture.is_recording


def test_stop_raises_if_device_disconnects_without_audio() -> None:
    class BrokenStream:
        def stop(self) -> None:
            raise RuntimeError("unplugged")

        def close(self) -> None:
            pass

    capture = AudioCaptureService()
    capture._recording = True
    capture._stream = BrokenStream()  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="unplugged"):
        capture.stop()
    assert not capture.is_recording


def test_recording_is_saved_and_indexed(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    image = images / "T-拱门烟__左键_站立投掷.png"
    image.write_bytes(b"image")
    catalog = Catalog(tmp_path / "catalog.sqlite3")
    catalog.scan_images(images, "mirage")
    lineup = catalog.list_lineups("mirage")[0]
    service = RecordingService(catalog, tmp_path / "audio")
    tone = np.sin(np.linspace(0, 50, 8_000, dtype=np.float32)) * 0.1

    recording = service.save(tone, "mirage", lineup.class_id, "session_a")

    assert recording.path.exists()
    assert recording.duration_seconds == 0.5
    assert len(catalog.list_recordings(lineup.class_id)) == 1

    assert service.remove(recording.recording_id)
    assert not recording.path.exists()
    assert catalog.list_recordings(lineup.class_id) == []


def test_startup_restores_tombstone_when_database_still_references_file(
    tmp_path: Path,
) -> None:
    images = tmp_path / "images"
    images.mkdir()
    (images / "T-拱门烟.png").write_bytes(b"image")
    catalog = Catalog(tmp_path / "catalog.sqlite3")
    catalog.scan_images(images, "mirage")
    lineup = catalog.list_lineups("mirage")[0]
    service = RecordingService(catalog, tmp_path / "audio")
    samples = np.ones(8_000, dtype=np.float32) * 0.05
    recording = service.save(samples, "mirage", lineup.class_id, "session_a")
    tombstone = recording.path.with_name(
        f".{recording.path.stem}.deleting{recording.path.suffix}"
    )
    recording.path.replace(tombstone)

    RecordingService(catalog, tmp_path / "audio")

    assert recording.path.exists()
    assert not tombstone.exists()
    assert catalog.get_recording(recording.recording_id) is not None
