from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from cs_advent.config import AppSettings
from cs_advent.database import Catalog
from cs_advent.services.bundles import UbuntuTrainingBundleExporter


def main() -> int:
    parser = argparse.ArgumentParser(
        description="导出可复制到 Ubuntu 22.04 的独立训练包"
    )
    parser.add_argument("--output", type=Path, help="输出 ZIP 路径")
    parser.add_argument(
        "--without-pretrained",
        action="store_true",
        help="不打包本地预训练权重，Ubuntu 训练时从 Hugging Face 下载",
    )
    args = parser.parse_args()
    settings = AppSettings.load()
    catalog = Catalog(settings.database_path)
    catalog.scan_images(settings.dataset_dir, settings.map_name)
    recordings = catalog.list_recordings(enabled_only=True)
    default_output = (
        settings.project_root
        / "exports"
        / f"{settings.map_name}_ubuntu_training_{datetime.now():%Y%m%d_%H%M%S}.zip"
    )
    destination = (args.output or default_output).resolve()
    exporter = UbuntuTrainingBundleExporter(
        catalog,
        settings.project_root,
        settings.audio_dir,
    )
    result = exporter.export(
        destination,
        settings.map_name,
        include_pretrained=not args.without_pretrained,
    )
    print(f"已导出：{result}")
    print(f"有效录音：{len(recordings)}")
    if not recordings:
        print("警告：当前没有录音，训练器会拒绝开始训练。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
