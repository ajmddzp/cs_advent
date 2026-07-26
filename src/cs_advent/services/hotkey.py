from __future__ import annotations

import threading
from collections.abc import Callable

from pynput import keyboard


def _key_name(key: keyboard.Key | keyboard.KeyCode) -> str:
    if isinstance(key, keyboard.KeyCode):
        return (key.char or "").casefold()
    return (key.name or "").casefold()


class PushToTalkHotkey:
    def __init__(
        self,
        hotkey: str,
        on_pressed: Callable[[], None],
        on_released: Callable[[], None],
    ):
        self.hotkey = hotkey.casefold().strip()
        self.on_pressed = on_pressed
        self.on_released = on_released
        self._pressed = False
        self._lock = threading.Lock()
        self._listener: keyboard.Listener | None = None

    @staticmethod
    def validate(hotkey: str) -> bool:
        normalized = hotkey.casefold().strip()
        return len(normalized) == 1 or normalized in keyboard.Key.__members__

    def start(self) -> None:
        if self._listener is not None:
            return
        self._listener = keyboard.Listener(
            on_press=self._handle_press,
            on_release=self._handle_release,
        )
        self._listener.start()

    def stop(self) -> None:
        listener = self._listener
        self._listener = None
        if listener is not None:
            listener.stop()
            listener.join(timeout=1)
        with self._lock:
            self._pressed = False

    def _handle_press(self, key: keyboard.Key | keyboard.KeyCode) -> None:
        if _key_name(key) != self.hotkey:
            return
        with self._lock:
            if self._pressed:
                return
            self._pressed = True
        self.on_pressed()

    def _handle_release(self, key: keyboard.Key | keyboard.KeyCode) -> None:
        if _key_name(key) != self.hotkey:
            return
        with self._lock:
            if not self._pressed:
                return
            self._pressed = False
        self.on_released()
