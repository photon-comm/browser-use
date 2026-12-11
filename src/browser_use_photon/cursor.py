"""Atomic file-backed persistence for the Photon event-stream cursor."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)


def write_json_atomic(path: Path, payload: object) -> None:
    """Write JSON atomically with fsync so restarts never observe truncated files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


class FileCursorStore:
    """Persist the latest handled Photon event sequence atomically on disk."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = asyncio.Lock()
        self._last_seq = 0

    async def load(self) -> int:
        async with self._lock:
            seq = await asyncio.to_thread(self._read_sync)
            self._last_seq = seq
            return seq

    async def save(self, seq: int) -> None:
        if seq < 0:
            raise ValueError(f"Cursor sequence must be non-negative, got {seq}")
        async with self._lock:
            if seq < self._last_seq:
                return
            await asyncio.to_thread(write_json_atomic, self._path, {"seq": seq})
            self._last_seq = seq

    def _read_sync(self) -> int:
        if not self._path.exists():
            return 0
        try:
            payload = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Could not read cursor file %s (%s); starting from 0", self._path, exc)
            return 0
        seq = payload.get("seq") if isinstance(payload, dict) else None
        if isinstance(seq, int) and not isinstance(seq, bool) and seq >= 0:
            return seq
        logger.warning("Invalid cursor payload in %s; starting from 0", self._path)
        return 0
