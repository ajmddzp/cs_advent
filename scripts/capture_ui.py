from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QTimer
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import QApplication

from cs_advent.config import AppSettings
from cs_advent.ui import MainWindow


def main() -> int:
    settings = AppSettings.load()
    application = QApplication([])
    application.setFont(QFont("Microsoft YaHei UI", 10))
    window = MainWindow(settings)
    window.show()
    application.processEvents()
    destinations = []
    for index, name in enumerate(("runtime", "dataset", "recording", "settings")):
        window.tabs.setCurrentIndex(index)
        application.processEvents()
        destination = settings.runtime_dir / f"ui_{name}.png"
        if not window.grab().save(str(destination)):
            raise RuntimeError(f"Could not save UI preview: {destination}")
        destinations.append(destination)
    QTimer.singleShot(0, window.close)
    QTimer.singleShot(10, application.quit)
    application.exec()
    print("\n".join(map(str, destinations)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
