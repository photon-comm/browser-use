"""Tests for configuration loading, allowlist enforcement, and cursor persistence."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from photon_api import ApiError, TransportError

from browser_use_photon.allowlist import (
    AllowDecision,
    AllowlistGuard,
    normalize_handle,
    parse_handles,
)
from browser_use_photon.config import Config, ConfigError
from browser_use_photon.cursor import FileCursorStore


def _valid_env(**overrides: str) -> dict[str, str]:
    base = {
        "PHOTON_PROJECT_ID": "pho_prj_123",
        "PHOTON_API_KEY": "test_project_key",
        "OPENROUTER_API_KEY": "sk-or-v1-testkey",
        "PHOTON_ALLOWED_USERS": "+1 (415) 555-0100",
    }
    base.update(overrides)
    return base


def test_config_from_env_parses_defaults_and_merges_allowlists(tmp_path: Path) -> None:
    (tmp_path / "instructions.md").write_text("Prefer direct flights.", encoding="utf-8")
    cfg = Config.from_env(
        _valid_env(
            PHOTON_ALLOWED_USERS='["+1 (415) 555-0100"]',
            ALLOWED_SENDERS="Alice@Example.com, +1 415-555-0199",
            SEND_SCREENSHOTS="false",
            PERSIST_BROWSER_PROFILE="true",
            PROGRESS_UPDATES="false",
            AGENT_INSTRUCTIONS="Quote prices in USD.",
            ALLOWED_DOMAINS=" *.github.com , news.ycombinator.com ",
            PROHIBITED_DOMAINS="evil.example",
            DATA_DIR=str(tmp_path),
        )
    )
    assert cfg.photon_project_id == "pho_prj_123"
    assert cfg.photon_api_url == "https://api.photon.codes"
    assert cfg.allowed_users == frozenset({"+14155550100", "alice@example.com", "+14155550199"})
    assert cfg.send_screenshots is False
    assert cfg.persist_browser_profile is True
    assert cfg.progress_updates is False
    assert cfg.allowed_domains == ("*.github.com", "news.ycombinator.com")
    assert cfg.prohibited_domains == ("evil.example",)
    assert cfg.effective_instructions() == "Quote prices in USD.\n\nPrefer direct flights."
    assert cfg.browser_use_api_key is None


def test_config_missing_required_raises_without_leaking_values() -> None:
    with pytest.raises(ConfigError, match="OPENROUTER_API_KEY"):
        Config.from_env({"PHOTON_PROJECT_ID": "pho_prj_1", "PHOTON_API_KEY": "secret"})


def test_config_rejects_bad_openrouter_prefix() -> None:
    with pytest.raises(ConfigError, match="sk-or-"):
        Config.from_env(_valid_env(OPENROUTER_API_KEY="bad-prefix"))


def test_normalize_and_parse_handles() -> None:
    assert normalize_handle(" +1 (415) 555-0123 ") == "+14155550123"
    assert normalize_handle(" User@Example.COM ") == "user@example.com"
    assert parse_handles('["+1 415 555 0100", "BOB@example.com"]') == frozenset(
        {"+14155550100", "bob@example.com"}
    )


async def test_allowlist_fails_closed_when_empty() -> None:
    guard = AllowlistGuard(frozenset())
    assert guard.is_empty
    assert await guard.check("pho_usr_1", "+14155550100") is AllowDecision.DENY


async def test_allowlist_checks_handle_and_falls_back_to_lookup() -> None:
    class FakeLookup:
        def __init__(self, result: str | None = None, error: Exception | None = None) -> None:
            self.result = result
            self.error = error
            self.calls = 0

        async def lookup_handle(self, user_id: str) -> str | None:
            self.calls += 1
            if self.error:
                raise self.error
            return self.result

    lookup = FakeLookup(result="+14155550100")
    guard = AllowlistGuard(frozenset({"+14155550100"}), lookup=lookup)

    # Inline handle avoids lookup
    assert await guard.check("pho_usr_1", "+1 (415) 555-0100") is AllowDecision.ALLOW
    assert lookup.calls == 0

    # Missing inline handle triggers lookup
    assert await guard.check("pho_usr_1", None) is AllowDecision.ALLOW
    assert lookup.calls == 1

    # Transient lookup errors request retry instead of silently dropping
    transient = FakeLookup(error=TransportError("network down"))
    guard_retry = AllowlistGuard(frozenset({"+14155550100"}), lookup=transient)
    assert await guard_retry.check("pho_usr_1", None) is AllowDecision.RETRY

    # 404 from API denies cleanly
    not_found = FakeLookup(
        error=ApiError(
            "not found",
            status=404,
            headers={},
            body=SimpleNamespace(),
            raw_body="{}",
            operation_id="get_user",
            request_id="req_1",
        )
    )
    guard_deny = AllowlistGuard(frozenset({"+14155550100"}), lookup=not_found)
    assert await guard_deny.check("pho_usr_missing", None) is AllowDecision.DENY

    # 503 from API requests retry
    unavailable = FakeLookup(
        error=ApiError(
            "unavailable",
            status=503,
            headers={},
            body=SimpleNamespace(),
            raw_body="{}",
            operation_id="get_user",
            request_id="req_2",
        )
    )
    guard_503 = AllowlistGuard(frozenset({"+14155550100"}), lookup=unavailable)
    assert await guard_503.check("pho_usr_1", None) is AllowDecision.RETRY


async def test_cursor_store_persists_monotonically(tmp_path: Path) -> None:
    store = FileCursorStore(tmp_path / "cursor.json")
    assert await store.load() == 0

    await store.save(10)
    await store.save(5)  # ignored regression
    assert await store.load() == 10

    reloaded = FileCursorStore(tmp_path / "cursor.json")
    assert await reloaded.load() == 10
