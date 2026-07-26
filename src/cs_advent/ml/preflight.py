from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from cs_advent.config import AppSettings, PROJECT_ROOT
from cs_advent.database import Catalog
from cs_advent.services.training_data import TrainingDataService


def create_report(project_root: Path = PROJECT_ROOT) -> dict[str, object]:
    settings = AppSettings.load(project_root)
    catalog = Catalog(settings.database_path)
    catalog.scan_images(settings.dataset_dir, settings.map_name)
    training_config_path = settings.project_root / "configs" / "training.yaml"
    training_config = yaml.safe_load(training_config_path.read_text(encoding="utf-8"))
    service = TrainingDataService(
        catalog,
        minimum_recordings=int(training_config["minimum_recordings_per_class"]),
        minimum_sessions=int(training_config["minimum_sessions_per_class"]),
    )
    report = service.report(settings.map_name)
    return {
        "ready": report.ready,
        "map": report.map_name,
        "classes": len(report.classes),
        "total_recordings": report.total_recordings,
        "model_name": training_config["model_name"],
        "details": [
            {
                "class_id": item.class_id,
                "label": item.label,
                "recordings": item.recordings,
                "sessions": item.sessions,
                "ready": item.ready,
                "issues": list(item.issues),
            }
            for item in report.classes
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="检查 CS2 语音数据训练就绪状态")
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    args = parser.parse_args()
    report = create_report()
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"地图：{report['map']}")
        print(f"类别：{report['classes']}")
        print(f"录音：{report['total_recordings']}")
        print(f"训练就绪：{'是' if report['ready'] else '否'}")
        for item in report["details"]:
            if not item["ready"]:
                print(f"- {item['label']}: {', '.join(item['issues'])}")
    return 0 if report["ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
