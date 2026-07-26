from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


@dataclass(frozen=True, slots=True)
class Lineup:
    class_id: str
    map_name: str
    label: str
    image_path: Path
    file_hash: str
    file_size: int
    modified_ns: int
    active: bool = True


@dataclass(frozen=True, slots=True)
class Recording:
    recording_id: str
    class_id: str
    path: Path
    created_at: str
    duration_seconds: float
    sample_rate: int
    session_id: str
    enabled: bool
    quality: dict[str, object]


@dataclass(frozen=True, slots=True)
class ScanSummary:
    discovered: int
    inserted_or_updated: int
    deactivated: int
    orphaned_recordings: int


def stable_class_id(map_name: str, label: str) -> str:
    raw = f"{map_name.casefold()}\0{label}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:20]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Catalog:
    def __init__(self, database_path: Path):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        return connection

    def initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS lineups (
                    class_id TEXT PRIMARY KEY,
                    map_name TEXT NOT NULL,
                    label TEXT NOT NULL,
                    image_path TEXT NOT NULL,
                    file_hash TEXT NOT NULL,
                    file_size INTEGER NOT NULL,
                    modified_ns INTEGER NOT NULL,
                    active INTEGER NOT NULL DEFAULT 1,
                    indexed_at TEXT NOT NULL,
                    UNIQUE(map_name, label)
                );

                CREATE INDEX IF NOT EXISTS idx_lineups_map_active
                    ON lineups(map_name, active);

                CREATE TABLE IF NOT EXISTS recordings (
                    recording_id TEXT PRIMARY KEY,
                    class_id TEXT NOT NULL REFERENCES lineups(class_id),
                    path TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL,
                    duration_seconds REAL NOT NULL,
                    sample_rate INTEGER NOT NULL,
                    session_id TEXT NOT NULL,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    quality_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE INDEX IF NOT EXISTS idx_recordings_class_enabled
                    ON recordings(class_id, enabled);
                """
            )

    def scan_images(self, dataset_dir: Path, map_name: str) -> ScanSummary:
        dataset_dir = Path(dataset_dir).resolve()
        paths = sorted(
            (
                path
                for path in dataset_dir.iterdir()
                if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS
            ),
            key=lambda path: path.name.casefold(),
        ) if dataset_dir.exists() else []
        labels: dict[str, Path] = {}
        for path in paths:
            previous = labels.get(path.stem)
            if previous is not None:
                raise ValueError(
                    "同一地图存在重复文件名类别："
                    f"{previous.name} 与 {path.name}"
                )
            labels[path.stem] = path

        now = datetime.now(timezone.utc).isoformat()
        active_ids: set[str] = set()
        with self._connect() as connection:
            existing = {
                row["class_id"]: row
                for row in connection.execute(
                    "SELECT class_id, file_hash, file_size, modified_ns FROM lineups "
                    "WHERE map_name = ?",
                    (map_name,),
                ).fetchall()
            }
            previous_active = connection.execute(
                "SELECT COUNT(*) FROM lineups WHERE map_name = ? AND active = 1",
                (map_name,),
            ).fetchone()[0]

            for path in paths:
                label = path.stem
                class_id = stable_class_id(map_name, label)
                active_ids.add(class_id)
                stat = path.stat()
                old = existing.get(class_id)
                file_hash = (
                    old["file_hash"]
                    if old
                    and int(old["file_size"]) == stat.st_size
                    and int(old["modified_ns"]) == stat.st_mtime_ns
                    else sha256_file(path)
                )
                connection.execute(
                    """
                    INSERT INTO lineups (
                        class_id, map_name, label, image_path, file_hash,
                        file_size, modified_ns, active, indexed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)
                    ON CONFLICT(class_id) DO UPDATE SET
                        label = excluded.label,
                        image_path = excluded.image_path,
                        file_hash = excluded.file_hash,
                        file_size = excluded.file_size,
                        modified_ns = excluded.modified_ns,
                        active = 1,
                        indexed_at = excluded.indexed_at
                    """,
                    (
                        class_id,
                        map_name,
                        label,
                        str(path.resolve()),
                        file_hash,
                        stat.st_size,
                        stat.st_mtime_ns,
                        now,
                    ),
                )

            if active_ids:
                placeholders = ",".join("?" for _ in active_ids)
                connection.execute(
                    f"""
                    UPDATE lineups SET active = 0
                    WHERE map_name = ? AND class_id NOT IN ({placeholders})
                    """,
                    (map_name, *sorted(active_ids)),
                )
            else:
                connection.execute(
                    "UPDATE lineups SET active = 0 WHERE map_name = ?",
                    (map_name,),
                )

            current_active = connection.execute(
                "SELECT COUNT(*) FROM lineups WHERE map_name = ? AND active = 1",
                (map_name,),
            ).fetchone()[0]
            orphaned_recordings = connection.execute(
                """
                SELECT COUNT(*) FROM recordings r
                JOIN lineups l ON l.class_id = r.class_id
                WHERE l.map_name = ? AND l.active = 0
                """,
                (map_name,),
            ).fetchone()[0]

        return ScanSummary(
            discovered=len(paths),
            inserted_or_updated=len(paths),
            deactivated=max(0, previous_active - current_active),
            orphaned_recordings=int(orphaned_recordings),
        )

    def list_lineups(self, map_name: str, active_only: bool = True) -> list[Lineup]:
        sql = "SELECT * FROM lineups WHERE map_name = ?"
        parameters: list[object] = [map_name]
        if active_only:
            sql += " AND active = 1"
        sql += " ORDER BY label COLLATE NOCASE"
        with self._connect() as connection:
            rows = connection.execute(sql, parameters).fetchall()
        return [self._row_to_lineup(row) for row in rows]

    def get_lineup(self, class_id: str) -> Lineup | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM lineups WHERE class_id = ?",
                (class_id,),
            ).fetchone()
        return self._row_to_lineup(row) if row else None

    def add_recording(self, recording: Recording) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO recordings (
                    recording_id, class_id, path, created_at, duration_seconds,
                    sample_rate, session_id, enabled, quality_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    recording.recording_id,
                    recording.class_id,
                    str(recording.path.resolve()),
                    recording.created_at,
                    recording.duration_seconds,
                    recording.sample_rate,
                    recording.session_id,
                    int(recording.enabled),
                    json.dumps(recording.quality, ensure_ascii=False),
                ),
            )

    def list_recordings(
        self,
        class_id: str | None = None,
        enabled_only: bool = False,
    ) -> list[Recording]:
        clauses: list[str] = []
        parameters: list[object] = []
        if class_id:
            clauses.append("class_id = ?")
            parameters.append(class_id)
        if enabled_only:
            clauses.append("enabled = 1")
        sql = "SELECT * FROM recordings"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY created_at"
        with self._connect() as connection:
            rows = connection.execute(sql, parameters).fetchall()
        return [self._row_to_recording(row) for row in rows]

    def get_recording(self, recording_id: str) -> Recording | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM recordings WHERE recording_id = ?",
                (recording_id,),
            ).fetchone()
        return self._row_to_recording(row) if row else None

    def set_recording_enabled(self, recording_id: str, enabled: bool) -> None:
        with self._connect() as connection:
            connection.execute(
                "UPDATE recordings SET enabled = ? WHERE recording_id = ?",
                (int(enabled), recording_id),
            )

    def delete_recording(self, recording_id: str) -> Path | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT path FROM recordings WHERE recording_id = ?",
                (recording_id,),
            ).fetchone()
            if not row:
                return None
            connection.execute(
                "DELETE FROM recordings WHERE recording_id = ?",
                (recording_id,),
            )
        return Path(row["path"])

    def recording_counts(self, map_name: str) -> dict[str, int]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT l.class_id, COUNT(r.recording_id) AS recording_count
                FROM lineups l
                LEFT JOIN recordings r
                  ON r.class_id = l.class_id AND r.enabled = 1
                WHERE l.map_name = ? AND l.active = 1
                GROUP BY l.class_id
                """,
                (map_name,),
            ).fetchall()
        return {row["class_id"]: int(row["recording_count"]) for row in rows}

    @staticmethod
    def _row_to_lineup(row: sqlite3.Row) -> Lineup:
        return Lineup(
            class_id=row["class_id"],
            map_name=row["map_name"],
            label=row["label"],
            image_path=Path(row["image_path"]),
            file_hash=row["file_hash"],
            file_size=int(row["file_size"]),
            modified_ns=int(row["modified_ns"]),
            active=bool(row["active"]),
        )

    @staticmethod
    def _row_to_recording(row: sqlite3.Row) -> Recording:
        return Recording(
            recording_id=row["recording_id"],
            class_id=row["class_id"],
            path=Path(row["path"]),
            created_at=row["created_at"],
            duration_seconds=float(row["duration_seconds"]),
            sample_rate=int(row["sample_rate"]),
            session_id=row["session_id"],
            enabled=bool(row["enabled"]),
            quality=json.loads(row["quality_json"] or "{}"),
        )

    def create_class_index(self, map_name: str) -> dict[str, int]:
        return {
            lineup.class_id: index
            for index, lineup in enumerate(self.list_lineups(map_name))
        }

    def iter_missing_files(self) -> Iterable[Lineup]:
        for lineup in self.list_lineups(map_name="mirage", active_only=False):
            if not lineup.image_path.exists():
                yield lineup
