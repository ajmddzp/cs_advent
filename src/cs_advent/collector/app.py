from __future__ import annotations

import logging
import sys
from pathlib import Path

from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import QApplication

from cs_advent.collector.window import CollectorWindow
from cs_advent.config import AppSettings


def collector_settings() -> AppSettings:
    """Use bundled images but keep recordings beside the executable."""
    if not getattr(sys, "frozen", False):
        return AppSettings.load()
    writable_root = Path(sys.executable).resolve().parent
    bundled_root = Path(getattr(sys, "_MEIPASS", writable_root)).resolve()
    return AppSettings(
        project_root=writable_root,
        dataset_dir=bundled_root / "local_dataset" / "images",
        audio_dir=writable_root / "audio_dataset",
        runtime_dir=writable_root / "runtime_data",
        model_dir=writable_root / "model_artifacts",
    )


def main() -> int:
    settings = collector_settings()
    settings.ensure_directories()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(
                settings.runtime_dir / "collector.log",
                encoding="utf-8",
            ),
            logging.StreamHandler(),
        ],
    )
    application = QApplication(sys.argv)
    application.setApplicationName("CS2 道具语音采集")
    application.setFont(QFont("Microsoft YaHei UI", 11))
    window = CollectorWindow(settings)
    window.show()
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
