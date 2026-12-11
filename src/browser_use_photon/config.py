"""Environment configuration for Browser Use on Photon."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from browser_use_photon.allowlist import parse_handles

logger = logging.getLogger(__name__)

API_VERSION = "2026-07-01"
DEFAULT_API_URL = "https://api.photon.codes"
DEFAULT_MODEL = "anthropic/claude-sonnet-4.5"
DEFAULT_MAX_STEPS = 20
DEFAULT_TASK_TIMEOUT_S = 180.0
DEFAULT_MAX_HISTORY_TURNS = 10
MAX_INSTRUCTIONS_CHARS = 8000


class ConfigError(ValueError):
    """Raised when required environment variables are missing or invalid."""


def _parse_bool(raw: str | None, *, default: bool, name: str) -> bool:
    if raw is None or not raw.strip():
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ConfigError(f"{name} must be a boolean (true or false).")


def _parse_positive_int(raw: str | None, *, default: int, name: str) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"{name} must be a positive integer.") from exc
    if value < 1:
        raise ConfigError(f"{name} must be at least 1.")
    return value


def _parse_positive_float(raw: str | None, *, default: float, name: str) -> float:
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"{name} must be a positive number.") from exc
    if value <= 0:
        raise ConfigError(f"{name} must be greater than 0.")
    return value


def _parse_csv(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    return tuple(item for part in raw.split(",") if (item := part.strip()))


@dataclass(frozen=True)
class Config:
    """Validated runtime settings loaded from the environment."""

    photon_project_id: str
    photon_api_key: str
    photon_api_url: str
    allowed_users: frozenset[str]
    openrouter_api_key: str
    openrouter_model: str
    browser_use_api_key: str | None
    send_screenshots: bool
    data_dir: Path
    agent_instructions: str = ""
    allowed_domains: tuple[str, ...] = ()
    prohibited_domains: tuple[str, ...] = ()
    persist_browser_profile: bool = False
    progress_updates: bool = True
    max_steps: int = DEFAULT_MAX_STEPS
    task_timeout_s: float = DEFAULT_TASK_TIMEOUT_S
    max_history_turns: int = DEFAULT_MAX_HISTORY_TURNS

    def effective_instructions(self) -> str:
        """Combine AGENT_INSTRUCTIONS with optional <data_dir>/instructions.md."""
        parts: list[str] = []
        if self.agent_instructions:
            parts.append(self.agent_instructions)
        file_path = self.data_dir / "instructions.md"
        if file_path.is_file():
            try:
                content = file_path.read_text(encoding="utf-8").strip()
                if content:
                    parts.append(content)
            except OSError as exc:
                logger.warning("Could not read %s: %s", file_path, exc)
        combined = "\n\n".join(parts).strip()
        return combined[:MAX_INSTRUCTIONS_CHARS]

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Config:
        source = os.environ if env is None else env

        missing = [
            name
            for name in ("PHOTON_PROJECT_ID", "PHOTON_API_KEY", "OPENROUTER_API_KEY")
            if not source.get(name, "").strip()
        ]
        if missing:
            raise ConfigError(f"Missing required environment variables: {', '.join(missing)}")

        openrouter_key = source["OPENROUTER_API_KEY"].strip()
        if not openrouter_key.startswith("sk-or-"):
            raise ConfigError("OPENROUTER_API_KEY must start with 'sk-or-'.")

        api_url = (source.get("PHOTON_API_URL") or DEFAULT_API_URL).strip().rstrip("/")
        if not api_url.startswith(("https://", "http://")):
            raise ConfigError("PHOTON_API_URL must start with https:// or http://.")

        allowed = frozenset(
            parse_handles(source.get("PHOTON_ALLOWED_USERS"))
            | parse_handles(source.get("ALLOWED_SENDERS"))
        )

        model = (source.get("OPENROUTER_MODEL") or DEFAULT_MODEL).strip() or DEFAULT_MODEL
        browser_use_key = source.get("BROWSER_USE_API_KEY", "").strip() or None
        send_screenshots = _parse_bool(
            source.get("SEND_SCREENSHOTS"),
            default=True,
            name="SEND_SCREENSHOTS",
        )
        persist_browser_profile = _parse_bool(
            source.get("PERSIST_BROWSER_PROFILE"),
            default=False,
            name="PERSIST_BROWSER_PROFILE",
        )
        progress_updates = _parse_bool(
            source.get("PROGRESS_UPDATES"),
            default=True,
            name="PROGRESS_UPDATES",
        )
        data_dir = Path((source.get("DATA_DIR") or "./data").strip() or "./data")
        agent_instructions = source.get("AGENT_INSTRUCTIONS", "").strip()[:MAX_INSTRUCTIONS_CHARS]
        allowed_domains = _parse_csv(source.get("ALLOWED_DOMAINS"))
        prohibited_domains = _parse_csv(source.get("PROHIBITED_DOMAINS"))
        max_steps = _parse_positive_int(
            source.get("BROWSER_MAX_STEPS"),
            default=DEFAULT_MAX_STEPS,
            name="BROWSER_MAX_STEPS",
        )
        task_timeout_s = _parse_positive_float(
            source.get("BROWSER_TASK_TIMEOUT_S"),
            default=DEFAULT_TASK_TIMEOUT_S,
            name="BROWSER_TASK_TIMEOUT_S",
        )

        return cls(
            photon_project_id=source["PHOTON_PROJECT_ID"].strip(),
            photon_api_key=source["PHOTON_API_KEY"].strip(),
            photon_api_url=api_url,
            allowed_users=allowed,
            openrouter_api_key=openrouter_key,
            openrouter_model=model,
            browser_use_api_key=browser_use_key,
            send_screenshots=send_screenshots,
            data_dir=data_dir,
            agent_instructions=agent_instructions,
            allowed_domains=allowed_domains,
            prohibited_domains=prohibited_domains,
            persist_browser_profile=persist_browser_profile,
            progress_updates=progress_updates,
            max_steps=max_steps,
            task_timeout_s=task_timeout_s,
        )
