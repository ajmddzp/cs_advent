from __future__ import annotations

import re
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml
from PyQt6.QtCore import QObject, Qt, pyqtSignal
from PyQt6.QtGui import QKeyEvent, QPixmap
from PyQt6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from cs_advent.config import AppSettings
from cs_advent.database import Catalog, Lineup, Recording
from cs_advent.services.audio import AudioCaptureService, RecordingService
from cs_advent.services.bundles import FriendRecordingBundleService


def simplified_lineup_name(label: str) -> str:
    """Turn a full image label into the short phrase a volunteer should say."""
    name = label.split("__", 1)[0].strip()
    if name.startswith("CT-"):
        return f"CT方 · {name[3:]}"
    if name.startswith("T-"):
        return f"T方 · {name[2:]}"
    return name


def speaker_session_id(speaker: str, started_at: datetime | None = None) -> str:
    """Create a traceable session id containing both speaker and local time."""
    safe_speaker = re.sub(r"[^\w\u4e00-\u9fff-]+", "-", speaker.strip())
    safe_speaker = safe_speaker.strip("-") or "anonymous"
    timestamp = (started_at or datetime.now()).strftime("%Y%m%d-%H%M%S")
    return f"speaker-{safe_speaker}_time-{timestamp}_{uuid.uuid4().hex[:6]}"


class CollectorProfile:
    """Small, collector-only preference file; it does not alter app settings."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def load(self) -> dict[str, object]:
        if not self.path.exists():
            return {}
        try:
            payload = yaml.safe_load(self.path.read_text(encoding="utf-8")) or {}
            return payload if isinstance(payload, dict) else {}
        except Exception:
            return {}

    def save(
        self,
        speaker: str,
        device_name: str | None,
        device_hostapi: str | None,
    ) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "speaker": speaker,
            "device_name": device_name,
            "device_hostapi": device_hostapi,
        }
        temporary = self.path.with_suffix(".yaml.tmp")
        temporary.write_text(
            yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        temporary.replace(self.path)


class ScaledImageLabel(QLabel):
    def __init__(self) -> None:
        super().__init__("暂无参考图片")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(620, 360)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self._source: QPixmap | None = None

    def show_image(self, path: Path | None) -> None:
        pixmap = QPixmap(str(path)) if path else QPixmap()
        self._source = pixmap if not pixmap.isNull() else None
        self._rescale()

    def _rescale(self) -> None:
        if self._source is None:
            self.setPixmap(QPixmap())
            self.setText("参考图片无法读取")
            return
        self.setText("")
        self.setPixmap(
            self._source.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def resizeEvent(self, event: object) -> None:
        self._rescale()
        super().resizeEvent(event)  # type: ignore[arg-type]


class CollectorSignals(QObject):
    recording_saved = pyqtSignal(object)
    recording_failed = pyqtSignal(str)


class CollectorWindow(QMainWindow):
    def __init__(
        self,
        settings: AppSettings,
        *,
        catalog: Catalog | None = None,
        capture: AudioCaptureService | None = None,
        recordings: RecordingService | None = None,
        input_devices: list[dict[str, object]] | None = None,
    ):
        super().__init__()
        self.settings = settings
        self.settings.ensure_directories()
        self.catalog = catalog or Catalog(settings.database_path)
        self.catalog.scan_images(settings.dataset_dir, settings.map_name)
        self.lineups = self.catalog.list_lineups(settings.map_name)
        self.capture = capture or AudioCaptureService(
            sample_rate=settings.sample_rate,
            max_seconds=settings.max_recording_seconds,
        )
        self.recordings = recordings or RecordingService(
            self.catalog,
            settings.audio_dir,
            settings.sample_rate,
        )
        self.bundle_service = FriendRecordingBundleService(
            self.catalog,
            settings.audio_dir,
        )
        self.profile = CollectorProfile(
            settings.runtime_dir / "collector_settings.yaml"
        )
        self.executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="collector-save",
        )
        self.signals = CollectorSignals()
        self.signals.recording_saved.connect(self._recording_saved)
        self.signals.recording_failed.connect(self._recording_failed)
        self.current_index = 0
        self.session_id = ""
        self.speaker_id = ""
        self.session_counts: dict[str, int] = {}
        self.session_rejected_counts: dict[str, int] = {}
        self.skipped_classes: set[str] = set()
        self.last_recording: Recording | None = None
        self.busy = False
        self.finished = False
        self._closing = False

        self.setWindowTitle("CS2 道具语音采集")
        self.resize(1120, 820)
        self.setMinimumSize(900, 680)
        self.stack = QStackedWidget()
        self.setCentralWidget(self.stack)
        self._build_setup_page(input_devices)
        self._build_collection_page()
        self._apply_style()

    def _build_setup_page(
        self,
        input_devices: list[dict[str, object]] | None,
    ) -> None:
        saved = self.profile.load()
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setContentsMargins(120, 80, 120, 80)
        outer.addStretch(1)

        title = QLabel("帮忙录几句 CS2 道具名称")
        title.setObjectName("setupTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint = QLabel(
            "不用懂电脑：填写名字，选择麦克风，然后按页面提示读出名称即可。"
        )
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint.setWordWrap(True)
        outer.addWidget(title)
        outer.addWidget(hint)
        outer.addSpacing(36)

        name_label = QLabel("你的名字或昵称")
        self.speaker_edit = QLineEdit(str(saved.get("speaker", "")))
        self.speaker_edit.setPlaceholderText("例如：小王")
        self.speaker_edit.setMinimumHeight(48)
        microphone_label = QLabel("使用哪个麦克风")
        self.device_combo = QComboBox()
        self.device_combo.setMinimumHeight(48)
        self.device_combo.addItem("系统默认麦克风", None)
        try:
            devices = (
                input_devices
                if input_devices is not None
                else AudioCaptureService.input_devices()
            )
        except Exception:
            devices = []
        for device in devices:
            self.device_combo.addItem(
                f"{device['name']}（{device['hostapi']}）",
                device,
            )
        saved_name = saved.get("device_name")
        saved_hostapi = saved.get("device_hostapi")
        for index in range(1, self.device_combo.count()):
            device = self.device_combo.itemData(index)
            if (
                isinstance(device, dict)
                and device.get("name") == saved_name
                and device.get("hostapi") == saved_hostapi
            ):
                self.device_combo.setCurrentIndex(index)
                break

        self.start_button = QPushButton("开始录音任务")
        self.start_button.setObjectName("primary")
        self.start_button.setMinimumHeight(62)
        self.start_button.clicked.connect(self._begin_session)
        outer.addWidget(name_label)
        outer.addWidget(self.speaker_edit)
        outer.addSpacing(18)
        outer.addWidget(microphone_label)
        outer.addWidget(self.device_combo)
        outer.addSpacing(30)
        outer.addWidget(self.start_button)
        outer.addStretch(2)
        self.stack.addWidget(page)

    def _build_collection_page(self) -> None:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(28, 20, 28, 24)

        top = QHBoxLayout()
        self.progress_text = QLabel("准备中")
        self.progress_text.setObjectName("progressText")
        self.sample_count = QLabel("")
        top.addWidget(self.progress_text)
        top.addStretch(1)
        top.addWidget(self.sample_count)
        layout.addLayout(top)

        self.progress_bar = QProgressBar()
        self.progress_bar.setTextVisible(False)
        layout.addWidget(self.progress_bar)

        self.lineup_name = QLabel("暂无类别")
        self.lineup_name.setObjectName("lineupName")
        self.lineup_name.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.instruction = QLabel("看图后，按住下方按钮或空格键，说出上面的道具名。")
        self.instruction.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.instruction.setWordWrap(True)
        layout.addWidget(self.lineup_name)
        layout.addWidget(self.instruction)

        self.image = ScaledImageLabel()
        layout.addWidget(self.image, 1)

        self.status = QLabel("按住开始，松开保存")
        self.status.setObjectName("status")
        self.status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.status)

        self.record_button = QPushButton("按住录音\n松开保存")
        self.record_button.setObjectName("record")
        self.record_button.setMinimumHeight(105)
        self.record_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.record_button.pressed.connect(self._start_recording)
        self.record_button.released.connect(self._stop_recording)
        layout.addWidget(self.record_button)

        actions = QHBoxLayout()
        self.delete_button = QPushButton("删除上一条")
        self.export_button = QPushButton("导出本次录音包")
        self.skip_button = QPushButton("跳过这个类别")
        self.next_button = QPushButton("下一个类别 →")
        self.delete_button.clicked.connect(self._delete_last)
        self.export_button.clicked.connect(self._export_bundle)
        self.export_button.setEnabled(False)
        self.skip_button.clicked.connect(lambda: self._advance(skipped=True))
        self.next_button.clicked.connect(lambda: self._advance(skipped=False))
        actions.addWidget(self.delete_button)
        actions.addWidget(self.export_button)
        actions.addStretch(1)
        actions.addWidget(self.skip_button)
        actions.addWidget(self.next_button)
        layout.addLayout(actions)
        self.stack.addWidget(page)

    def _apply_style(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background: #101827;
                color: #e5edf8;
            }
            QLabel#setupTitle {
                font-size: 30px;
                font-weight: 700;
                color: white;
            }
            QLabel#progressText {
                font-size: 18px;
                font-weight: 600;
            }
            QLabel#lineupName {
                font-size: 29px;
                font-weight: 700;
                color: #ffffff;
                padding: 10px;
            }
            QLabel#status {
                font-size: 17px;
                color: #93c5fd;
                padding: 5px;
            }
            QLineEdit, QComboBox {
                background: #172235;
                border: 1px solid #38506f;
                border-radius: 7px;
                padding: 8px 12px;
                font-size: 16px;
            }
            QPushButton {
                background: #334155;
                border: 0;
                border-radius: 8px;
                padding: 11px 18px;
                color: white;
                font-size: 15px;
            }
            QPushButton:hover { background: #475569; }
            QPushButton:disabled { background: #273244; color: #768399; }
            QPushButton#primary {
                background: #2563eb;
                font-size: 20px;
                font-weight: 700;
            }
            QPushButton#primary:hover { background: #3b82f6; }
            QPushButton#record {
                background: #dc2626;
                font-size: 24px;
                font-weight: 700;
            }
            QPushButton#record:hover { background: #ef4444; }
            QPushButton#record:pressed { background: #991b1b; }
            QProgressBar {
                background: #1e293b;
                border: 0;
                border-radius: 5px;
                height: 10px;
            }
            QProgressBar::chunk { background: #3b82f6; border-radius: 5px; }
            """
        )

    def _begin_session(self) -> None:
        speaker = self.speaker_edit.text().strip()
        if not speaker:
            QMessageBox.information(self, "还差一步", "请先填写你的名字或昵称。")
            self.speaker_edit.setFocus()
            return
        selected = self.device_combo.currentData()
        if isinstance(selected, dict):
            self.capture.input_device = int(selected["index"])
            device_name = str(selected["name"])
            device_hostapi = str(selected["hostapi"])
        else:
            self.capture.input_device = None
            device_name = None
            device_hostapi = None
        self.profile.save(speaker, device_name, device_hostapi)
        self.speaker_id = speaker
        self.session_id = speaker_session_id(speaker)
        self.current_index = 0
        self.finished = False
        self.stack.setCurrentIndex(1)
        if not self.lineups:
            self._finish_tasks("没有找到 Mirage 道具图片，请联系数据收集者。")
            return
        self._show_current_lineup()

    @property
    def current_lineup(self) -> Lineup | None:
        if self.finished or not (0 <= self.current_index < len(self.lineups)):
            return None
        return self.lineups[self.current_index]

    def _show_current_lineup(self) -> None:
        lineup = self.current_lineup
        if lineup is None:
            return
        total = len(self.lineups)
        self.progress_text.setText(
            f"第 {self.current_index + 1} / {total} 个道具"
        )
        self.progress_bar.setRange(0, total)
        self.progress_bar.setValue(self.current_index + 1)
        self.lineup_name.setText(simplified_lineup_name(lineup.label))
        self.image.show_image(lineup.image_path)
        self.status.setText("按住红色按钮或空格键开始，说完后松开")
        self._refresh_sample_count()
        self._set_task_controls_enabled(True)

    def _refresh_sample_count(self) -> None:
        lineup = self.current_lineup
        if lineup is None:
            self.sample_count.setText("")
            return
        existing = self.catalog.recording_counts(self.settings.map_name).get(
            lineup.class_id,
            0,
        )
        this_session = self.session_counts.get(lineup.class_id, 0)
        rejected = self.session_rejected_counts.get(lineup.class_id, 0)
        self.sample_count.setText(
            f"本次有效 {this_session} 条"
            + (f" · 待重录 {rejected} 条" if rejected else "")
            + f" · 此类别有效共 {existing} 条"
        )
        self.delete_button.setEnabled(self.last_recording is not None and not self.busy)
        self.export_button.setEnabled(
            not self.busy and sum(self.session_counts.values()) > 0
        )

    def _set_task_controls_enabled(self, enabled: bool) -> None:
        self.record_button.setEnabled(enabled)
        self.skip_button.setEnabled(enabled)
        self.next_button.setEnabled(enabled)
        self.delete_button.setEnabled(
            enabled and self.last_recording is not None
        )
        self.export_button.setEnabled(
            not self.busy and sum(self.session_counts.values()) > 0
        )

    def _start_recording(self) -> None:
        if self.busy or self.finished or self.capture.is_recording:
            return
        if self.current_lineup is None:
            return
        try:
            self.capture.start()
        except Exception as exc:
            self.status.setText(f"麦克风无法启动：{exc}")
            QMessageBox.warning(
                self,
                "麦克风无法使用",
                "无法开始录音。请关闭占用麦克风的软件，或重新打开程序选择其他麦克风。",
            )
            return
        self.status.setText("● 正在录音……说完后松开")
        self.record_button.setText("正在录音……\n松开保存")

    def _stop_recording(self) -> None:
        if not self.capture.is_recording:
            return
        try:
            samples = self.capture.stop()
        except Exception as exc:
            self.status.setText(f"录音停止失败：{exc}")
            self.record_button.setText("按住录音\n松开保存")
            return
        lineup = self.current_lineup
        if lineup is None:
            return
        self.busy = True
        self._set_task_controls_enabled(False)
        self.status.setText("正在保存……")
        self.record_button.setText("正在保存……")
        future = self.executor.submit(
            self.recordings.save,
            samples,
            self.settings.map_name,
            lineup.class_id,
            self.session_id,
        )
        future.add_done_callback(self._save_finished)

    def _save_finished(self, future: Future[Recording]) -> None:
        try:
            recording = future.result()
        except Exception as exc:
            if not self._closing:
                self.signals.recording_failed.emit(str(exc))
        else:
            if not self._closing:
                self.signals.recording_saved.emit(recording)

    def _recording_saved(self, recording: Recording) -> None:
        self.busy = False
        self.last_recording = recording
        flags = [
            text
            for field, text in (
                ("silent", "声音太小"),
                ("clipped", "声音过大"),
                ("too_short", "时间太短"),
            )
            if recording.quality.get(field)
        ]
        if flags:
            self.session_rejected_counts[recording.class_id] = (
                self.session_rejected_counts.get(recording.class_id, 0) + 1
            )
            self.status.setText(
                f"这条不计入有效数据：{'、'.join(flags)}。请直接重新录一条。"
            )
        else:
            self.session_counts[recording.class_id] = (
                self.session_counts.get(recording.class_id, 0) + 1
            )
            self.status.setText(
                f"✓ 已保存 {recording.duration_seconds:.1f} 秒，可以再录或进入下一类"
            )
        self.record_button.setText("按住录音\n松开保存")
        self._set_task_controls_enabled(True)
        self._refresh_sample_count()

    def _recording_failed(self, message: str) -> None:
        self.busy = False
        self.status.setText(f"保存失败：{message}")
        self.record_button.setText("按住录音\n松开保存")
        self._set_task_controls_enabled(True)

    def _delete_last(self) -> None:
        if self.busy or self.last_recording is None:
            return
        recording = self.last_recording
        try:
            removed = self.recordings.remove(recording.recording_id)
        except Exception as exc:
            QMessageBox.warning(self, "删除失败", str(exc))
            return
        if removed:
            counter = (
                self.session_counts
                if recording.enabled
                else self.session_rejected_counts
            )
            counter[recording.class_id] = max(
                0,
                counter.get(recording.class_id, 0) - 1,
            )
            self.last_recording = None
            self.status.setText("上一条录音已删除")
            self._refresh_sample_count()

    def _advance(self, *, skipped: bool) -> None:
        if self.busy or self.capture.is_recording or self.finished:
            return
        lineup = self.current_lineup
        if skipped and lineup is not None:
            self.skipped_classes.add(lineup.class_id)
        self.current_index += 1
        if self.current_index >= len(self.lineups):
            detail = (
                f"全部 {len(self.lineups)} 个类别已完成。"
                f"跳过 {len(self.skipped_classes)} 个类别。"
            )
            self._finish_tasks(detail)
            return
        self._show_current_lineup()

    def _export_bundle(self) -> None:
        if self.busy or not self.session_id or not sum(self.session_counts.values()):
            QMessageBox.information(
                self,
                "还没有可导出的录音",
                "请先至少完成一条质量合格的录音。",
            )
            return
        export_dir = self.settings.project_root / "collector_exports"
        export_dir.mkdir(parents=True, exist_ok=True)
        safe_speaker = re.sub(
            r"[^\w\u4e00-\u9fff-]+",
            "-",
            self.speaker_id,
        ).strip("-") or "anonymous"
        suggested = export_dir / (
            f"mirage_录音包_{safe_speaker}_{datetime.now():%Y%m%d_%H%M%S}.zip"
        )
        selected, _ = QFileDialog.getSaveFileName(
            self,
            "保存录音包",
            str(suggested),
            "ZIP 录音包 (*.zip)",
        )
        if not selected:
            return
        destination = Path(selected)
        if destination.suffix.casefold() != ".zip":
            destination = destination.with_suffix(".zip")
        try:
            result = self.bundle_service.export_bundle(
                destination,
                self.settings.map_name,
                self.speaker_id,
                {self.session_id},
            )
        except Exception as exc:
            QMessageBox.warning(self, "导出失败", str(exc))
            return
        QMessageBox.information(
            self,
            "录音包已导出",
            f"把这个文件发给项目负责人即可：\n{result}",
        )

    def _finish_tasks(self, detail: str) -> None:
        self.finished = True
        self.progress_bar.setRange(0, max(1, len(self.lineups)))
        self.progress_bar.setValue(len(self.lineups))
        self.progress_text.setText("录音任务完成")
        self.lineup_name.setText("谢谢你的帮助！")
        self.instruction.setText(detail)
        self.status.setText("请点击“导出本次录音包”，然后把 ZIP 文件发给项目负责人")
        self.image.show_image(None)
        self.record_button.setText("已完成")
        self._set_task_controls_enabled(False)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if (
            event.key() == Qt.Key.Key_Space
            and not event.isAutoRepeat()
            and self.stack.currentIndex() == 1
        ):
            self.record_button.setDown(True)
            self._start_recording()
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:
        if (
            event.key() == Qt.Key.Key_Space
            and not event.isAutoRepeat()
            and self.stack.currentIndex() == 1
        ):
            self.record_button.setDown(False)
            self._stop_recording()
            event.accept()
            return
        super().keyReleaseEvent(event)

    def closeEvent(self, event: object) -> None:
        self._closing = True
        try:
            self.capture.abort()
        finally:
            self.executor.shutdown(wait=True, cancel_futures=True)
        super().closeEvent(event)  # type: ignore[arg-type]
