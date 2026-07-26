from __future__ import annotations

from datetime import datetime
from pathlib import Path

from PyQt6.QtWidgets import QApplication

from cs_advent.collector.window import (
    CollectorProfile,
    CollectorWindow,
    simplified_lineup_name,
    speaker_session_id,
)
from cs_advent.config import AppSettings
from cs_advent.database import Catalog


def test_simplified_lineup_name() -> None:
    assert (
        simplified_lineup_name("T-拱门内侧烟__左键_站立投掷")
        == "T方 · 拱门内侧烟"
    )
    assert simplified_lineup_name("CT-长箱闪__右键") == "CT方 · 长箱闪"


def test_session_id_contains_speaker_and_time() -> None:
    result = speaker_session_id(
        "小 王",
        datetime(2026, 7, 26, 13, 14, 15),
    )
    assert result.startswith("speaker-小-王_time-20260726-131415_")


def test_collector_profile_round_trip(tmp_path: Path) -> None:
    profile = CollectorProfile(tmp_path / "collector.yaml")
    profile.save("朋友A", "USB Mic", "Windows WASAPI")
    assert profile.load() == {
        "speaker": "朋友A",
        "device_name": "USB Mic",
        "device_hostapi": "Windows WASAPI",
    }


def test_collector_window_builds_offscreen(
    tmp_path: Path,
    qapp: QApplication,
) -> None:
    images = tmp_path / "local_dataset" / "images"
    images.mkdir(parents=True)
    # A null pixmap is acceptable here; this test exercises the complete UI wiring.
    (images / "T-VIP快烟__左键_跳投.png").write_bytes(b"not-a-real-image")
    settings = AppSettings.load(tmp_path)
    catalog = Catalog(settings.database_path)
    window = CollectorWindow(
        settings,
        catalog=catalog,
        input_devices=[
            {
                "index": 3,
                "name": "Test microphone",
                "hostapi": "Test API",
                "channels": 1,
                "default_sample_rate": 48_000,
            }
        ],
    )
    assert window.stack.count() == 2
    assert window.device_combo.count() == 2
    assert len(window.lineups) == 1
    window.close()
