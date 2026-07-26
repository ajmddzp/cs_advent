from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QTimer
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import QApplication

from cs_advent.collector.window import CollectorWindow
from cs_advent.config import AppSettings


def main() -> int:
    settings = AppSettings.load()
    application = QApplication([])
    application.setFont(QFont("Microsoft YaHei UI", 11))
    window = CollectorWindow(settings, input_devices=[])
    window.show()
    application.processEvents()

    setup_path = settings.runtime_dir / "collector_setup.png"
    if not window.grab().save(str(setup_path)):
        raise RuntimeError(f"Could not save preview: {setup_path}")

    window.speaker_edit.setText("朋友示例")
    window._begin_session()
    application.processEvents()
    task_path = settings.runtime_dir / "collector_task.png"
    if not window.grab().save(str(task_path)):
        raise RuntimeError(f"Could not save preview: {task_path}")

    QTimer.singleShot(0, window.close)
    QTimer.singleShot(10, application.quit)
    application.exec()
    print(setup_path)
    print(task_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
