from __future__ import annotations

import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QObject, Qt, pyqtSignal
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cs_advent.config import AppSettings
from cs_advent.database import Catalog, Lineup, Recording
from cs_advent.services.audio import (
    AudioCaptureService,
    RecordingService,
    inspect_audio,
)
from cs_advent.services.hotkey import PushToTalkHotkey
from cs_advent.services.inference import ModelService, ModelUnavailableError, Prediction
from cs_advent.services.bundles import FriendRecordingBundleService
from cs_advent.services.training_data import TrainingDataService


LOGGER = logging.getLogger(__name__)


class AppSignals(QObject):
    hotkey_pressed = pyqtSignal()
    hotkey_released = pyqtSignal()
    operation_done = pyqtSignal(object)
    operation_failed = pyqtSignal(str)


class ScaledImageLabel(QLabel):
    def __init__(self, placeholder: str):
        super().__init__(placeholder)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(480, 300)
        self.setStyleSheet(
            "QLabel { background: #111827; color: #94a3b8; border: 1px solid #334155; }"
        )
        self._source: QPixmap | None = None

    def show_image(self, path: Path | None) -> None:
        if path is None or not path.exists():
            self._source = None
            self.setPixmap(QPixmap())
            self.setText("没有可显示的图片")
            return
        pixmap = QPixmap(str(path))
        if pixmap.isNull():
            self._source = None
            self.setText(f"图片加载失败：{path.name}")
            return
        self._source = pixmap
        self.setText("")
        self._apply_scale()

    def resizeEvent(self, event: object) -> None:
        super().resizeEvent(event)  # type: ignore[arg-type]
        self._apply_scale()

    def _apply_scale(self) -> None:
        if self._source is None:
            return
        self.setPixmap(
            self._source.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )


class MainWindow(QMainWindow):
    def __init__(self, settings: AppSettings):
        super().__init__()
        self.settings = settings
        try:
            settings.input_device = AudioCaptureService.resolve_input_device(
                settings.input_device,
                settings.input_device_name,
                settings.input_device_hostapi,
            )
        except Exception:
            settings.input_device = None
        self.catalog = Catalog(settings.database_path)
        self.capture = AudioCaptureService(
            sample_rate=settings.sample_rate,
            max_seconds=settings.max_recording_seconds,
            input_device=settings.input_device,
        )
        self.recordings = RecordingService(
            self.catalog,
            settings.audio_dir,
            settings.sample_rate,
        )
        self.training_data = TrainingDataService(self.catalog)
        self.friend_bundles = FriendRecordingBundleService(
            self.catalog,
            settings.audio_dir,
        )
        self.model = ModelService(settings.inference_device)
        self.executor = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="cs-advent")
        self.signals = AppSignals()
        self.signals.hotkey_pressed.connect(self._start_capture)
        self.signals.hotkey_released.connect(self._stop_capture)
        self.signals.operation_done.connect(self._operation_done)
        self.signals.operation_failed.connect(self._operation_failed)
        self.hotkey: PushToTalkHotkey | None = None
        self._capture_mode = "runtime"
        self._capture_class_id: str | None = None
        self._lineups: list[Lineup] = []
        self._last_runtime_image: Path | None = None
        self._closing = False
        self._busy = False

        self.setWindowTitle("CS2 道具语音辅助系统")
        self.resize(1280, 820)
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)
        self._build_runtime_page()
        self._build_dataset_page()
        self._build_recording_page()
        self._build_settings_page()
        self._apply_style()

        self.refresh_catalog()
        self._try_load_checkpoint()
        self._start_hotkey()

    def _build_runtime_page(self) -> None:
        page = QWidget()
        layout = QVBoxLayout(page)
        top = QHBoxLayout()
        self.map_combo = QComboBox()
        self.map_combo.addItem("Mirage", "mirage")
        self.runtime_status = QLabel("准备中")
        self.runtime_status.setObjectName("status")
        top.addWidget(QLabel("地图"))
        top.addWidget(self.map_combo)
        top.addSpacing(24)
        top.addWidget(QLabel("状态"))
        top.addWidget(self.runtime_status, 1)
        layout.addLayout(top)

        self.result_name = QLabel("模型尚未训练")
        self.result_name.setObjectName("resultName")
        self.result_detail = QLabel("按住 F8 说话，松开后执行分类。")
        layout.addWidget(self.result_name)
        layout.addWidget(self.result_detail)
        self.runtime_image = ScaledImageLabel("训练完成后将在这里显示道具图片")
        layout.addWidget(self.runtime_image, 1)
        self.tabs.addTab(page, "运行")

    def _build_dataset_page(self) -> None:
        page = QWidget()
        layout = QVBoxLayout(page)
        controls = QHBoxLayout()
        self.dataset_summary = QLabel()
        refresh = QPushButton("重新扫描")
        refresh.clicked.connect(self.refresh_catalog)
        controls.addWidget(self.dataset_summary, 1)
        controls.addWidget(refresh)
        layout.addLayout(controls)

        splitter = QSplitter()
        self.lineup_list = QListWidget()
        self.lineup_list.currentItemChanged.connect(
            self._dataset_selection_changed)
        self.dataset_image = ScaledImageLabel("选择左侧类别查看图片")
        splitter.addWidget(self.lineup_list)
        splitter.addWidget(self.dataset_image)
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter, 1)
        self.tabs.addTab(page, "数据集")

    def _build_recording_page(self) -> None:
        page = QWidget()
        layout = QVBoxLayout(page)
        form = QFormLayout()
        self.recording_class_combo = QComboBox()
        self.recording_class_combo.currentIndexChanged.connect(
            self._refresh_recording_table
        )
        self.session_edit = QLineEdit(
            f"speaker-owner_time-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        )
        form.addRow("录音类别", self.recording_class_combo)
        form.addRow("录制批次", self.session_edit)
        layout.addLayout(form)

        self.recording_status = QLabel("选择类别，然后按住热键说话")
        self.recording_status.setObjectName("status")
        self.readiness_status = QLabel()
        layout.addWidget(self.recording_status)
        layout.addWidget(self.readiness_status)

        self.recording_table = QTableWidget(0, 5)
        self.recording_table.setHorizontalHeaderLabels(
            ["时间", "时长", "RMS", "质量", "文件"]
        )
        self.recording_table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows
        )
        self.recording_table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers
        )
        self.recording_table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.recording_table, 1)

        actions = QHBoxLayout()
        play = QPushButton("播放所选录音")
        delete = QPushButton("删除所选录音")
        import_bundle = QPushButton("导入朋友录音包")
        play.clicked.connect(self._play_selected_recording)
        delete.clicked.connect(self._delete_selected_recording)
        import_bundle.clicked.connect(self._choose_friend_bundle)
        actions.addWidget(play)
        actions.addWidget(delete)
        actions.addWidget(import_bundle)
        actions.addStretch(1)
        layout.addLayout(actions)
        self.tabs.addTab(page, "语音采集")

    def _build_settings_page(self) -> None:
        page = QWidget()
        layout = QFormLayout(page)
        self.hotkey_edit = QLineEdit(self.settings.hotkey)
        self.device_combo = QComboBox()
        self.device_combo.addItem("系统默认麦克风", None)
        self._available_input_devices: list[dict[str, object]] = []
        try:
            self._available_input_devices = AudioCaptureService.input_devices()
            for device in self._available_input_devices:
                self.device_combo.addItem(
                    f"{device['name']} [{device['hostapi']}, {device['channels']}ch]",
                    device["index"],
                )
        except Exception as exc:
            LOGGER.warning("Could not enumerate microphones: %s", exc)
        current_device_index = self.device_combo.findData(
            self.settings.input_device)
        self.device_combo.setCurrentIndex(max(0, current_device_index))
        if current_device_index < 0:
            self.settings.input_device = None
            self.capture.input_device = None

        self.compute_combo = QComboBox()
        for label, value in (
            ("自动", "auto"),
            ("CUDA", "cuda"),
            ("CPU", "cpu"),
        ):
            self.compute_combo.addItem(label, value)
        index = self.compute_combo.findData(self.settings.inference_device)
        self.compute_combo.setCurrentIndex(max(0, index))

        save = QPushButton("保存设置")
        save.clicked.connect(self._save_settings)
        layout.addRow("全局按住说话热键", self.hotkey_edit)
        layout.addRow("输入设备", self.device_combo)
        layout.addRow("推理设备", self.compute_combo)
        layout.addRow("图片目录", QLabel(str(self.settings.dataset_dir)))
        layout.addRow("音频目录", QLabel(str(self.settings.audio_dir)))
        layout.addRow("", save)
        self.tabs.addTab(page, "设置")

    def _apply_style(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background: #0f172a; color: #e2e8f0; }
            QTabWidget::pane { border: 1px solid #334155; }
            QTabBar::tab { background: #1e293b; padding: 10px 20px; }
            QTabBar::tab:selected { background: #2563eb; }
            QPushButton { background: #2563eb; border: 0; border-radius: 5px;
                          padding: 8px 14px; color: white; }
            QPushButton:hover { background: #3b82f6; }
            QComboBox, QLineEdit, QListWidget, QTableWidget {
                background: #111827; border: 1px solid #334155;
                padding: 6px; selection-background-color: #2563eb;
            }
            QLabel#status { color: #93c5fd; padding: 8px 0; }
            QLabel#resultName { font-size: 22px; font-weight: 600; padding-top: 10px; }
            QHeaderView::section { background: #1e293b; color: #e2e8f0; padding: 7px; }
            """
        )

    def refresh_catalog(self) -> None:
        try:
            summary = self.catalog.scan_images(
                self.settings.dataset_dir,
                self.settings.map_name,
            )
            self._lineups = self.catalog.list_lineups(self.settings.map_name)
            self.dataset_summary.setText(
                f"Mirage：{len(self._lineups)} 个分类，扫描到 {summary.discovered} 张图片"
                + (
                    f"，另有 {summary.orphaned_recordings} 条录音属于已移除类别"
                    if summary.orphaned_recordings
                    else ""
                )
            )
            self._populate_lineup_widgets()
            self._refresh_readiness()
        except Exception as exc:
            self._operation_failed(f"扫描数据集失败：{exc}")

    def _populate_lineup_widgets(self) -> None:
        previous_dataset = (
            self.lineup_list.currentItem().data(Qt.ItemDataRole.UserRole)
            if self.lineup_list.currentItem()
            else None
        )
        previous_recording = self.recording_class_combo.currentData()
        self.lineup_list.clear()
        self.recording_class_combo.clear()
        counts = self.catalog.recording_counts(self.settings.map_name)
        for lineup in self._lineups:
            item = QListWidgetItem(lineup.label)
            item.setData(Qt.ItemDataRole.UserRole, lineup.class_id)
            item.setToolTip(str(lineup.image_path))
            self.lineup_list.addItem(item)
            self.recording_class_combo.addItem(
                f"{lineup.label}  [{counts.get(lineup.class_id, 0)}]",
                lineup.class_id,
            )
        self._restore_selection(self.lineup_list, previous_dataset)
        index = self.recording_class_combo.findData(previous_recording)
        self.recording_class_combo.setCurrentIndex(max(0, index))
        self._refresh_recording_table()

    @staticmethod
    def _restore_selection(widget: QListWidget, class_id: str | None) -> None:
        for index in range(widget.count()):
            item = widget.item(index)
            if item.data(Qt.ItemDataRole.UserRole) == class_id:
                widget.setCurrentItem(item)
                return
        if widget.count():
            widget.setCurrentRow(0)

    def _dataset_selection_changed(
        self,
        current: QListWidgetItem | None,
        previous: QListWidgetItem | None,
    ) -> None:
        del previous
        if current is None:
            self.dataset_image.show_image(None)
            return
        lineup = self.catalog.get_lineup(
            current.data(Qt.ItemDataRole.UserRole)
        )
        self.dataset_image.show_image(lineup.image_path if lineup else None)

    def _start_hotkey(self) -> None:
        if self.hotkey is not None:
            self.hotkey.stop()
        self.hotkey = PushToTalkHotkey(
            self.settings.hotkey,
            self.signals.hotkey_pressed.emit,
            self.signals.hotkey_released.emit,
        )
        self.hotkey.start()
        self.result_detail.setText(
            f"按住 {self.settings.hotkey.upper()} 说话，松开后执行分类。"
        )

    def _start_capture(self) -> None:
        if self._closing:
            return
        if self._busy:
            if self.tabs.currentIndex() == 2:
                self.recording_status.setText("上一条录音仍在保存，请稍候")
            else:
                self.runtime_status.setText("上一条语音仍在识别，请稍候")
            return
        if self.tabs.currentIndex() not in (0, 2):
            return
        if self.capture.is_recording:
            return
        self._capture_mode = (
            "recording" if self.tabs.currentIndex() == 2 else "runtime"
        )
        self._capture_class_id = self.recording_class_combo.currentData()
        if self._capture_mode == "recording" and not self._capture_class_id:
            self.recording_status.setText("没有可标注的道具类别")
            return
        try:
            self.capture.start()
            if self._capture_mode == "recording":
                self.recording_status.setText("正在录音……松开热键保存")
            else:
                self.runtime_status.setText("正在录音……")
        except Exception as exc:
            self._operation_failed(f"无法启动麦克风：{exc}")

    def _stop_capture(self) -> None:
        if not self.capture.is_recording:
            return
        try:
            samples = self.capture.stop()
        except Exception as exc:
            self._operation_failed(f"停止麦克风失败：{exc}")
            return
        self._busy = True
        mode = self._capture_mode
        class_id = self._capture_class_id
        if mode == "recording":
            self.recording_status.setText("正在保存……")
            session_id = (
                self.session_edit.text().strip()
                or f"speaker-owner_time-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
            )
            future = self.executor.submit(
                self._save_recording,
                samples,
                class_id,
                session_id,
            )
        else:
            self.runtime_status.setText("正在识别……")
            future = self.executor.submit(self._run_inference, samples)
        future.add_done_callback(self._future_done)

    def _save_recording(
        self,
        samples: np.ndarray,
        class_id: str | None,
        session_id: str,
    ) -> dict[str, object]:
        if class_id is None:
            raise ValueError("未选择类别")
        recording = self.recordings.save(
            samples,
            self.settings.map_name,
            class_id,
            session_id,
        )
        return {"kind": "recording", "recording": recording}

    def _run_inference(self, samples: np.ndarray) -> dict[str, object]:
        quality = inspect_audio(samples, self.settings.sample_rate)
        if not self.model.available:
            raise ModelUnavailableError(
                f"模型尚未训练；本次录音 {quality.duration_seconds:.2f} 秒，未执行预测"
            )
        prediction = self.model.predict(samples, self.settings.sample_rate)
        lineup = self.catalog.get_lineup(prediction.class_id)
        if lineup is None:
            raise RuntimeError("模型输出类别不在当前 Mirage 数据库中")
        return {
            "kind": "prediction",
            "prediction": prediction,
            "lineup": lineup,
        }

    def _future_done(self, future: object) -> None:
        try:
            result = future.result()  # type: ignore[attr-defined]
        except Exception as exc:
            if not self._closing:
                self.signals.operation_failed.emit(str(exc))
        else:
            if not self._closing:
                self.signals.operation_done.emit(result)

    def _operation_done(self, payload: object) -> None:
        self._busy = False
        result = payload if isinstance(payload, dict) else {}
        if result.get("kind") == "recording":
            recording: Recording = result["recording"]
            quality = recording.quality
            flags = []
            if quality.get("silent"):
                flags.append("静音")
            if quality.get("clipped"):
                flags.append("削波")
            if quality.get("too_short"):
                flags.append("过短")
            suffix = f"（{','.join(flags)}）" if flags else ""
            self.recording_status.setText(
                f"已保存 {recording.duration_seconds:.2f} 秒录音{suffix}"
            )
            self._populate_lineup_widgets()
            self._refresh_readiness()
            return

        if result.get("kind") == "prediction":
            prediction: Prediction = result["prediction"]
            lineup: Lineup = result["lineup"]
            self.runtime_status.setText("识别完成")
            self.result_name.setText(lineup.label)
            self.result_detail.setText(
                f"置信度 {prediction.confidence:.1%} F8 推理 {prediction.elapsed_ms:.0f} ms"
            )
            self._last_runtime_image = lineup.image_path
            self.runtime_image.show_image(lineup.image_path)
            return

        if result.get("kind") == "model_loaded":
            self.runtime_status.setText(f"模型已加载：{self.model.device}")
            return

        if result.get("kind") == "bundle_import":
            summary = result["summary"]
            self.recording_status.setText(
                f"已导入 {summary.imported} 条，跳过重复 "
                f"{summary.skipped_existing} 条，拒绝无效 "
                f"{summary.rejected_invalid} 条"
            )
            self._populate_lineup_widgets()
            self._refresh_readiness()
            return

    def _operation_failed(self, message: str) -> None:
        self._busy = False
        LOGGER.error(message)
        if "模型尚未训练" in message:
            self.runtime_status.setText("模型不可用")
            self.result_name.setText("模型尚未训练")
            self.result_detail.setText(message)
            return
        self.runtime_status.setText("发生错误")
        self.recording_status.setText(message)
        QMessageBox.warning(self, "操作失败", message)

    def _refresh_recording_table(self) -> None:
        class_id = self.recording_class_combo.currentData()
        rows = self.catalog.list_recordings(class_id) if class_id else []
        self.recording_table.setRowCount(len(rows))
        for row_index, recording in enumerate(rows):
            quality = recording.quality
            flags = [
                label
                for key, label in (
                    ("silent", "静音"),
                    ("clipped", "削波"),
                    ("too_short", "过短"),
                )
                if quality.get(key)
            ]
            values = [
                recording.created_at[:19].replace("T", " "),
                f"{recording.duration_seconds:.2f}s",
                f"{float(quality.get('rms', 0)):.4f}",
                "、".join(flags) if flags else "正常",
                recording.path.name,
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setData(Qt.ItemDataRole.UserRole, recording.recording_id)
                item.setToolTip(str(recording.path))
                self.recording_table.setItem(row_index, column, item)
        self.recording_table.resizeColumnsToContents()

    def _selected_recording(self) -> Recording | None:
        row = self.recording_table.currentRow()
        if row < 0:
            return None
        item = self.recording_table.item(row, 0)
        if item is None:
            return None
        recording_id = item.data(Qt.ItemDataRole.UserRole)
        return next(
            (
                recording
                for recording in self.catalog.list_recordings()
                if recording.recording_id == recording_id
            ),
            None,
        )

    def _play_selected_recording(self) -> None:
        recording = self._selected_recording()
        if recording is not None:
            try:
                self.recordings.play(recording)
            except Exception as exc:
                self._operation_failed(f"播放失败：{exc}")

    def _delete_selected_recording(self) -> None:
        recording = self._selected_recording()
        if recording is None:
            return
        answer = QMessageBox.question(
            self,
            "删除录音",
            f"确定删除 {recording.path.name}？",
        )
        if answer == QMessageBox.StandardButton.Yes:
            try:
                self.recordings.remove(recording.recording_id)
            except Exception as exc:
                self._operation_failed(f"删除录音失败：{exc}")
            else:
                self._populate_lineup_widgets()
                self._refresh_readiness()

    def _choose_friend_bundle(self) -> None:
        if self._busy or self.capture.is_recording:
            QMessageBox.warning(self, "请稍候", "当前有录音或后台任务正在进行")
            return
        source, _ = QFileDialog.getOpenFileName(
            self,
            "选择朋友录音包",
            str(self.settings.project_root),
            "录音数据包 (*.zip)",
        )
        if not source:
            return
        self._busy = True
        self.recording_status.setText("正在验证并导入朋友录音包……")
        future = self.executor.submit(
            self._import_friend_bundle,
            Path(source),
        )
        future.add_done_callback(self._future_done)

    def _import_friend_bundle(self, source: Path) -> dict[str, object]:
        summary = self.friend_bundles.import_bundle(
            source,
            self.settings.map_name,
        )
        return {"kind": "bundle_import", "summary": summary}

    def _refresh_readiness(self) -> None:
        report = self.training_data.report(self.settings.map_name)
        ready_classes = sum(item.ready for item in report.classes)
        self.readiness_status.setText(
            f"训练准备：{ready_classes}/{len(report.classes)} 类达标，"
            f"共 {report.total_recordings} 条录音"
        )

    def _save_settings(self) -> None:
        if self.capture.is_recording:
            QMessageBox.warning(
                self,
                "正在录音",
                "请先松开按住说话热键，再保存设置",
            )
            return
        hotkey = self.hotkey_edit.text().strip().casefold()
        if not PushToTalkHotkey.validate(hotkey):
            QMessageBox.warning(
                self,
                "设置无效",
                "热键必须是一个字符或 F1、F8、space 等单个按键名称",
            )
            return
        self.settings.hotkey = hotkey
        self.settings.input_device = self.device_combo.currentData()
        selected_device = next(
            (
                device
                for device in self._available_input_devices
                if device["index"] == self.settings.input_device
            ),
            None,
        )
        self.settings.input_device_name = (
            str(selected_device["name"]) if selected_device else None
        )
        self.settings.input_device_hostapi = (
            str(selected_device["hostapi"]) if selected_device else None
        )
        if self.settings.input_device is None:
            self.settings.input_device_name = None
            self.settings.input_device_hostapi = None
        self.settings.inference_device = self.compute_combo.currentData()
        self.settings.save()
        self.capture.input_device = self.settings.input_device
        self._start_hotkey()
        QMessageBox.information(
            self,
            "设置",
            "设置已保存；推理设备变更将在下次启动时生效",
        )

    def _try_load_checkpoint(self) -> None:
        if not self.settings.checkpoint_path.exists():
            self.runtime_status.setText("等待模型训练")
            return
        self._busy = True
        self.runtime_status.setText("正在加载模型……")
        future = self.executor.submit(self._load_checkpoint)
        future.add_done_callback(self._future_done)

    def _load_checkpoint(self) -> dict[str, object]:
        self.model.load(self.settings.checkpoint_path)
        return {"kind": "model_loaded"}

    def closeEvent(self, event: object) -> None:
        self._closing = True
        if self.hotkey is not None:
            self.hotkey.stop()
        try:
            self.capture.abort()
        except Exception:
            LOGGER.exception("Failed to close the audio stream")
        try:
            import sounddevice as sd

            sd.stop()
        except Exception:
            LOGGER.exception("Failed to stop audio playback")
        self.executor.shutdown(wait=True, cancel_futures=True)
        super().closeEvent(event)  # type: ignore[arg-type]
