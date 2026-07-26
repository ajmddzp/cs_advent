from pathlib import Path

from cs_advent.config import AppSettings


def test_settings_round_trip(tmp_path: Path) -> None:
    settings = AppSettings.load(tmp_path)
    settings.hotkey = "f9"
    settings.input_device = 7
    settings.save()

    loaded = AppSettings.load(tmp_path)
    assert loaded.hotkey == "f9"
    assert loaded.input_device == 7
    assert loaded.database_path == tmp_path / "runtime_data" / "catalog.sqlite3"


def test_invalid_settings_are_backed_up_and_reset(tmp_path: Path) -> None:
    settings = AppSettings.load(tmp_path)
    settings.settings_path.write_text("not: [valid", encoding="utf-8")

    recovered = AppSettings.load(tmp_path)

    assert recovered.hotkey == "F8"
    assert list(recovered.runtime_dir.glob("settings.invalid-*.yaml"))
