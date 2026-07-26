from pathlib import Path

from cs_advent.database import Catalog
from cs_advent.services.training_data import TrainingDataService


def test_empty_audio_dataset_is_not_ready(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    (images / "T-长箱闪.png").write_bytes(b"image")
    catalog = Catalog(tmp_path / "catalog.sqlite3")
    catalog.scan_images(images, "mirage")

    report = TrainingDataService(
        catalog,
        minimum_recordings=2,
        minimum_sessions=2,
    ).report("mirage")

    assert not report.ready
    assert report.total_recordings == 0
    assert "录音不足" in report.classes[0].issues[0]
