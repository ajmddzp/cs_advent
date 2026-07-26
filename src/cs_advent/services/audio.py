from __future__ import annotations

import os
import math
import logging
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf
from scipy.signal import resample_poly

from cs_advent.database import Catalog, Recording


LOGGER = logging.getLogger(__name__)

@dataclass(frozen=True, slots=True)
class AudioQuality:
    duration_seconds: float
    peak: float
    rms: float
    silent: bool
    clipped: bool
    too_short: bool

    def as_dict(self) -> dict[str, object]:
        return {
            "duration_seconds": self.duration_seconds,
            "peak": self.peak,
            "rms": self.rms,
            "silent": self.silent,
            "clipped": self.clipped,
            "too_short": self.too_short,
        }


def inspect_audio(samples: np.ndarray, sample_rate: int) -> AudioQuality:
    mono = np.asarray(samples, dtype=np.float32).reshape(-1)
    duration = len(mono) / sample_rate if sample_rate else 0.0
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    rms = float(np.sqrt(np.mean(np.square(mono)))) if mono.size else 0.0
    return AudioQuality(
        duration_seconds=duration,
        peak=peak,
        rms=rms,
        silent=rms < 0.001,
        clipped=peak >= 0.995,
        too_short=duration < 0.15,
    )


class AudioCaptureService:
    def __init__(
        self,
        sample_rate: int = 16_000,
        max_seconds: float = 3.0,
        input_device: int | None = None,
    ):
        self.sample_rate = sample_rate
        self.max_seconds = max_seconds
        self.input_device = input_device
        self._lock = threading.Lock()
        self._frames: list[np.ndarray] = []
        self._stream: sd.InputStream | None = None
        self._recording = False
        self._active_sample_rate = sample_rate

    @property
    def is_recording(self) -> bool:
        return self._recording

    @staticmethod
    def input_devices() -> list[dict[str, object]]:
        devices = sd.query_devices()
        host_apis = sd.query_hostapis()
        return [
            {
                "index": index,
                "name": device["name"],
                "hostapi": host_apis[int(device["hostapi"])]["name"],
                "channels": int(device["max_input_channels"]),
                "default_sample_rate": int(device["default_samplerate"]),
            }
            for index, device in enumerate(devices)
            if int(device["max_input_channels"]) > 0
        ]

    @classmethod
    def resolve_input_device(
        cls,
        saved_index: int | None,
        saved_name: str | None,
        saved_hostapi: str | None = None,
    ) -> int | None:
        devices = cls.input_devices()
        if saved_index is not None:
            indexed = next(
                (device for device in devices if device["index"] == saved_index),
                None,
            )
            if (
                indexed
                and (not saved_name or indexed["name"] == saved_name)
                and (not saved_hostapi or indexed["hostapi"] == saved_hostapi)
            ):
                return saved_index
        if saved_name and saved_hostapi:
            named = next(
                (
                    device
                    for device in devices
                    if device["name"] == saved_name
                    and device["hostapi"] == saved_hostapi
                ),
                None,
            )
            if named:
                return int(named["index"])
        elif saved_name:
            named_devices = [
                device for device in devices if device["name"] == saved_name
            ]
            if len(named_devices) == 1:
                return int(named_devices[0]["index"])
        return None

    def start(self) -> None:
        with self._lock:
            if self._recording:
                return
            self._frames.clear()
        try:
            self._start_stream(self.sample_rate)
        except Exception as primary_error:
            try:
                device = sd.query_devices(self.input_device, "input")
                native_rate = int(device["default_samplerate"])
                if native_rate == self.sample_rate:
                    raise primary_error
                self._start_stream(native_rate)
            except Exception:
                raise primary_error

    def _start_stream(self, stream_sample_rate: int) -> None:
        stream: sd.InputStream | None = None
        try:
            stream = sd.InputStream(
                samplerate=stream_sample_rate,
                channels=1,
                dtype="float32",
                device=self.input_device,
                callback=self._callback,
            )
            with self._lock:
                self._stream = stream
                self._recording = True
                self._active_sample_rate = stream_sample_rate
            stream.start()
        except Exception:
            with self._lock:
                self._recording = False
                self._stream = None
                self._frames.clear()
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
            raise

    def _callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: object,
        status: sd.CallbackFlags,
    ) -> None:
        del frames, time_info, status
        with self._lock:
            if not self._recording:
                return
            current_samples = sum(len(frame) for frame in self._frames)
            remaining = int(self._active_sample_rate * self.max_seconds) - current_samples
            if remaining > 0:
                self._frames.append(indata[:remaining, 0].copy())

    def stop(self) -> np.ndarray:
        with self._lock:
            if not self._recording:
                return np.empty(0, dtype=np.float32)
            self._recording = False
            stream = self._stream
            self._stream = None
        stream_error: Exception | None = None
        if stream is not None:
            try:
                stream.stop()
            except Exception as exc:
                stream_error = exc
            finally:
                try:
                    stream.close()
                except Exception as exc:
                    stream_error = stream_error or exc
        with self._lock:
            samples = (
                np.concatenate(self._frames).astype(np.float32, copy=False)
                if self._frames
                else np.empty(0, dtype=np.float32)
            )
            self._frames.clear()
            source_rate = self._active_sample_rate
        if source_rate != self.sample_rate and samples.size:
            divisor = math.gcd(int(source_rate), int(self.sample_rate))
            samples = resample_poly(
                samples,
                self.sample_rate // divisor,
                source_rate // divisor,
            ).astype(np.float32)
        if stream_error is not None and not samples.size:
            raise stream_error
        return samples

    def abort(self) -> None:
        self.stop()


class RecordingService:
    def __init__(
        self,
        catalog: Catalog,
        audio_root: Path,
        sample_rate: int = 16_000,
    ):
        self.catalog = catalog
        self.audio_root = Path(audio_root)
        self.sample_rate = sample_rate
        self.audio_root.mkdir(parents=True, exist_ok=True)
        self._cleanup_tombstones()

    def save(
        self,
        samples: np.ndarray,
        map_name: str,
        class_id: str,
        session_id: str,
    ) -> Recording:
        lineup = self.catalog.get_lineup(class_id)
        if not lineup or lineup.map_name != map_name:
            raise ValueError(f"Unknown class_id for {map_name}: {class_id}")

        recording_id = uuid.uuid4().hex
        destination = self.audio_root / map_name / class_id
        destination.mkdir(parents=True, exist_ok=True)
        path = destination / f"{recording_id}.wav"
        temporary = destination / f".{recording_id}.tmp.wav"
        mono = np.asarray(samples, dtype=np.float32).reshape(-1)
        quality = inspect_audio(mono, self.sample_rate)
        enabled = not (quality.silent or quality.clipped or quality.too_short)
        recording = Recording(
            recording_id=recording_id,
            class_id=class_id,
            path=path,
            created_at=datetime.now(timezone.utc).isoformat(),
            duration_seconds=quality.duration_seconds,
            sample_rate=self.sample_rate,
            session_id=session_id,
            enabled=enabled,
            quality=quality.as_dict(),
        )
        try:
            sf.write(temporary, mono, self.sample_rate, subtype="PCM_16")
            os.replace(temporary, path)
            try:
                self.catalog.add_recording(recording)
            except Exception:
                path.unlink(missing_ok=True)
                raise
        finally:
            temporary.unlink(missing_ok=True)
        return recording

    def remove(self, recording_id: str) -> bool:
        recording = self.catalog.get_recording(recording_id)
        if recording is None:
            return False
        path = recording.path
        tombstone = path.with_name(f".{path.stem}.deleting{path.suffix}")
        moved = False
        if path.exists():
            os.replace(path, tombstone)
            moved = True
        try:
            self.catalog.delete_recording(recording_id)
        except Exception:
            if moved and tombstone.exists():
                os.replace(tombstone, path)
            raise
        if moved:
            try:
                tombstone.unlink(missing_ok=True)
            except OSError:
                LOGGER.warning("Could not remove recording tombstone: %s", tombstone)
        return True

    def _cleanup_tombstones(self) -> None:
        referenced_paths = {
            str(recording.path.resolve()).casefold()
            for recording in self.catalog.list_recordings()
        }
        for tombstone in self.audio_root.rglob(".*.deleting.wav"):
            try:
                stem = tombstone.stem
                original_stem = (
                    stem[1 : -len(".deleting")]
                    if stem.startswith(".") and stem.endswith(".deleting")
                    else ""
                )
                original = tombstone.with_name(original_stem + tombstone.suffix)
                if (
                    original_stem
                    and str(original.resolve()).casefold() in referenced_paths
                ):
                    if original.exists():
                        tombstone.unlink()
                    else:
                        os.replace(tombstone, original)
                else:
                    tombstone.unlink()
            except OSError:
                LOGGER.warning("Could not clean recording tombstone: %s", tombstone)

    @staticmethod
    def play(recording: Recording) -> None:
        samples, sample_rate = sf.read(recording.path, dtype="float32", always_2d=False)
        sd.play(samples, sample_rate, blocking=False)
