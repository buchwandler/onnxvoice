from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from threading import RLock
from typing import Any

from ..runtime import OnnxSession


@dataclass
class _Entry:
    session: OnnxSession
    references: int = 0


class KittenTTS2SessionPool:
    def __init__(self) -> None:
        self._entries: dict[tuple[Any, ...], _Entry] = {}
        self._lock = RLock()

    def acquire(
        self,
        key: tuple[Any, ...],
        create: Callable[[], OnnxSession],
    ) -> OnnxSession:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                session = create()
                try:
                    _ = session.input_names
                except Exception:
                    session.close()
                    raise
                entry = _Entry(session)
                self._entries[key] = entry
            entry.references += 1
            return entry.session

    def release(self, key: tuple[Any, ...], session: OnnxSession) -> None:
        with self._lock:
            entry = self._entries[key]
            if entry.session is not session:
                raise RuntimeError("Kitten TTS 2 session lease does not match its pool entry")
            entry.references -= 1
            if entry.references:
                return
            del self._entries[key]
        session.close()


_SESSION_POOL = KittenTTS2SessionPool()


def acquire_shared_kitten2_session(
    key: tuple[Any, ...],
    create: Callable[[], OnnxSession],
) -> OnnxSession:
    return _SESSION_POOL.acquire(key, create)


def release_shared_kitten2_session(key: tuple[Any, ...], session: OnnxSession) -> None:
    _SESSION_POOL.release(key, session)
