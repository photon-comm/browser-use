"""Fail-closed sender allowlist with normalized handle matching."""

from __future__ import annotations

import contextlib
import json
import logging
import re
from collections import OrderedDict
from enum import Enum, auto
from typing import Any, Protocol

from photon_api import ApiError, AsyncPhoton, TransportError
from photon_api.rpc_generated import GetUserInput, GetUserPath

logger = logging.getLogger(__name__)

_PHONE_LIKE_RE = re.compile(r"^[\d\s().+-]+$")
_NON_PHONE_CHARS_RE = re.compile(r"[^\d+]")
_MAX_CACHE_SIZE = 512


class AllowDecision(Enum):
    """Result of evaluating an inbound sender against the allowlist."""

    ALLOW = auto()
    DENY = auto()
    RETRY = auto()


def normalize_handle(handle: str) -> str:
    """Normalize phone numbers to digits/+ and other handles to lowercase."""
    value = handle.strip().lower()
    if not value:
        return ""
    if _PHONE_LIKE_RE.match(value):
        return _NON_PHONE_CHARS_RE.sub("", value)
    return value


def parse_handles(raw: str | None) -> frozenset[str]:
    """Parse a comma-separated string or JSON array of handles into normalized values."""
    if not raw:
        return frozenset()
    text = raw.strip()
    if not text:
        return frozenset()
    items: list[str]
    if text.startswith("["):
        items = []
        with contextlib.suppress(ValueError):
            parsed: Any = json.loads(text)
            if isinstance(parsed, list):
                items = [str(item) for item in parsed]
    else:
        items = text.split(",")
    return frozenset(norm for item in items if (norm := normalize_handle(item)))


class HandleLookup(Protocol):
    """Resolves a Photon user ID to a normalized platform handle."""

    async def lookup_handle(self, user_id: str) -> str | None: ...


class PhotonHandleLookup:
    """Resolve and cache Photon user handles via the Photon API."""

    def __init__(
        self,
        sdk: AsyncPhoton,
        project_id: str,
        *,
        cache_size: int = _MAX_CACHE_SIZE,
    ) -> None:
        self._sdk = sdk
        self._project_id = project_id
        self._cache_size = cache_size
        self._cache: OrderedDict[str, str | None] = OrderedDict()

    async def lookup_handle(self, user_id: str) -> str | None:
        if user_id in self._cache:
            self._cache.move_to_end(user_id)
            return self._cache[user_id]

        user = await self._sdk.projects.get_user(
            GetUserInput(path=GetUserPath(id=self._project_id, userId=user_id))
        )
        handle = _extract_handle(user)
        self._cache[user_id] = handle
        self._cache.move_to_end(user_id)
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return handle


def _extract_handle(user: object) -> str | None:
    if user is None:
        return None
    inner = getattr(user, "root", user)
    nested = getattr(inner, "root", inner)
    handle = getattr(nested, "handle", None)
    if isinstance(handle, str) and handle.strip():
        return normalize_handle(handle)
    return None


class AllowlistGuard:
    """Fail-closed allowlist guard.

    Because the browser agent executes model-written Python against a live browser,
    unconfigured allowlists deny all senders rather than opening access to strangers.
    """

    def __init__(
        self,
        allowed_users: frozenset[str],
        lookup: HandleLookup | None = None,
    ) -> None:
        self._allowed = allowed_users
        self._lookup = lookup

    @property
    def is_empty(self) -> bool:
        return not self._allowed

    async def check(self, sender_id: str, sender_handle: str | None = None) -> AllowDecision:
        if not self._allowed:
            hint = normalize_handle(sender_handle) if sender_handle else sender_id
            logger.info(
                "Denied sender %s (handle=%s): no allowlist configured. "
                "Set ALLOWED_SENDERS=%s to allow this sender.",
                sender_id,
                hint,
                hint,
            )
            return AllowDecision.DENY

        if sender_handle:
            normalized = normalize_handle(sender_handle)
            if normalized in self._allowed:
                return AllowDecision.ALLOW
            logger.info(
                "Denied sender %s (handle=%s): not in allowlist.",
                sender_id,
                normalized,
            )
            return AllowDecision.DENY

        if normalize_handle(sender_id) in self._allowed:
            return AllowDecision.ALLOW

        if self._lookup is None:
            return AllowDecision.DENY

        try:
            resolved = await self._lookup.lookup_handle(sender_id)
        except ApiError as exc:
            if 400 <= exc.status < 500 and exc.status != 429:
                logger.warning("Handle lookup for %s returned %s; denying", sender_id, exc.status)
                return AllowDecision.DENY
            logger.warning("Transient error looking up handle for %s: %s", sender_id, exc)
            return AllowDecision.RETRY
        except TransportError as exc:
            logger.warning("Transport error looking up handle for %s: %s", sender_id, exc)
            return AllowDecision.RETRY

        if resolved and resolved in self._allowed:
            return AllowDecision.ALLOW
        logger.info(
            "Denied sender %s (resolved handle=%s): not in allowlist.",
            sender_id,
            resolved or "<unknown>",
        )
        return AllowDecision.DENY
