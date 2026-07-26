from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import soundfile as sf

from cs_advent.database import Catalog, Recording


@dataclass(frozen=True, slots=True)
class ClassReadiness:
    class_id: str
    label: str
    recordings: int
    sessions: int
    ready: bool
    issues: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ReadinessReport:
    map_name: str
    classes: tuple[ClassReadiness, ...]

    @property
    def ready(self) -> bool:
        return bool(self.classes) and all(item.ready for item in self.classes)

    @property
    def total_recordings(self) -> int:
        return sum(item.recordings for item in self.classes)


class TrainingDataService:
    def __init__(
        self,
        catalog: Catalog,
        minimum_recordings: int = 20,
        minimum_sessions: int = 2,
    ):
        self.catalog = catalog
        self.minimum_recordings = minimum_recordings
        self.minimum_sessions = minimum_sessions

    def report(self, map_name: str) -> ReadinessReport:
        recordings = [
            recording
            for recording in self.catalog.list_recordings(enabled_only=True)
            if self.recording_is_usable(recording)
        ]
        by_class = Counter(recording.class_id for recording in recordings)
        sessions: dict[str, set[str]] = defaultdict(set)
        for recording in recordings:
            sessions[recording.class_id].add(recording.session_id)

        class_reports: list[ClassReadiness] = []
        for lineup in self.catalog.list_lineups(map_name):
            count = by_class[lineup.class_id]
            session_count = len(sessions[lineup.class_id])
            issues: list[str] = []
            if count < self.minimum_recordings:
                issues.append(f"录音不足：{count}/{self.minimum_recordings}")
            if session_count < self.minimum_sessions:
                issues.append(f"录制批次不足：{session_count}/{self.minimum_sessions}")
            class_reports.append(
                ClassReadiness(
                    class_id=lineup.class_id,
                    label=lineup.label,
                    recordings=count,
                    sessions=session_count,
                    ready=not issues,
                    issues=tuple(issues),
                )
            )
        return ReadinessReport(map_name=map_name, classes=tuple(class_reports))

    @staticmethod
    def recording_is_usable(recording: Recording) -> bool:
        path = recording.path
        quality = recording.quality
        if not path.exists():
            return False
        if any(quality.get(flag) for flag in ("silent", "clipped", "too_short")):
            return False
        try:
            info = sf.info(path)
        except Exception:
            return False
        return info.frames > 0 and info.samplerate > 0
