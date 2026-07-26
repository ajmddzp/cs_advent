from __future__ import annotations

import logging
import sys

from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import QApplication

from cs_advent.config import AppSettings
from cs_advent.ui import MainWindow


def configure_logging(settings: AppSettings) -> None:
    settings.ensure_directories()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(
                settings.runtime_dir / "cs_advent.log",
                encoding="utf-8",
            ),
            logging.StreamHandler(),
        ],
    )


def main() -> int:
    settings = AppSettings.load()
    configure_logging(settings)
    application = QApplication(sys.argv)
    application.setApplicationName("CS2 道具语音辅助系统")
    application.setFont(QFont("Microsoft YaHei UI", 10))
    window = MainWindow(settings)
    window.show()
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
