from pathlib import Path

import pytest

from cs_advent.database import Catalog


def test_scan_uses_complete_filename_as_label(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    first = images / "T-快VIP烟1__左键_站立W+跳投.png"
    second = images / "T-快VIP烟2__左键_站立W+跳投.png"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    catalog = Catalog(tmp_path / "catalog.sqlite3")

    summary = catalog.scan_images(images, "mirage")
    lineups = catalog.list_lineups("mirage")

    assert summary.discovered == 2
    assert [item.label for item in lineups] == sorted([first.stem, second.stem])
    assert len({item.class_id for item in lineups}) == 2


def test_scan_is_idempotent_and_deactivates_removed_files(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    path = images / "T-拱门内侧烟__左键_站立投掷.png"
    path.write_bytes(b"image")
    catalog = Catalog(tmp_path / "catalog.sqlite3")

    catalog.scan_images(images, "mirage")
    catalog.scan_images(images, "mirage")
    assert len(catalog.list_lineups("mirage")) == 1

    path.unlink()
    summary = catalog.scan_images(images, "mirage")
    assert summary.deactivated == 1
    assert catalog.list_lineups("mirage") == []
    assert len(catalog.list_lineups("mirage", active_only=False)) == 1


def test_duplicate_stems_are_rejected(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    (images / "T-拱门烟.png").write_bytes(b"one")
    (images / "T-拱门烟.jpg").write_bytes(b"two")
    catalog = Catalog(tmp_path / "catalog.sqlite3")

    with pytest.raises(ValueError, match="重复文件名类别"):
        catalog.scan_images(images, "mirage")
