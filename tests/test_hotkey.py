from cs_advent.services.hotkey import PushToTalkHotkey


def test_hotkey_validation_accepts_only_single_keys() -> None:
    assert PushToTalkHotkey.validate("F8")
    assert PushToTalkHotkey.validate("space")
    assert PushToTalkHotkey.validate("v")
    assert not PushToTalkHotkey.validate("")
    assert not PushToTalkHotkey.validate("ctrl+F8")
    assert not PushToTalkHotkey.validate("not-a-key")
