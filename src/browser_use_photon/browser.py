"""Browser Use 1.0 task runner with serialized execution and final screenshot capture."""

from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import shutil
import tempfile
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image
from pydantic_ai.messages import BinaryContent

from browser_use_photon.config import Config

logger = logging.getLogger(__name__)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
FINAL_SCREENSHOT_TIMEOUT_S = 10.0
MAX_SCREENSHOT_BYTES = 4 * 1024 * 1024  # Keep well below Photon's 10 MB attachment limit.
BLANK_PREFIXES = ("about:", "chrome:", "chrome-", "devtools:", "edge:", "brave:")

BROWSER_SYSTEM_EXTENSION = (
    "Your reply will be read in a messaging app (iMessage, WhatsApp, SMS, or Telegram). "
    "Return concise, plain-text results with key facts, prices, dates, or direct URLs clearly "
    "stated. Avoid markdown tables and heavy formatting."
)


@dataclass(frozen=True)
class BrowserTaskResult:
    """Outcome of one Browser Use run."""

    text: str
    status: str
    steps: int
    duration_s: float
    final_url: str | None = None
    partial: str | None = None
    screenshot: bytes | None = None
    screenshot_media_type: str = "image/jpeg"


def _extract_last_image(messages: list[Any]) -> tuple[bytes, str] | None:
    """Fallback: find the last image screenshot captured during the agent's run."""
    for message in reversed(messages):
        parts = getattr(message, "parts", None)
        if not parts:
            continue
        for part in reversed(parts):
            content = getattr(part, "content", None)
            items = content if isinstance(content, (list, tuple)) else [content]
            for item in reversed(items):
                if isinstance(item, BinaryContent) and item.media_type.startswith("image/"):
                    return bytes(item.data), item.media_type
    return None


def _current_page_url(browser: Any) -> str | None:
    """Return the active tab URL from browser-harness, or None if unavailable."""
    try:
        from browser_use.browser.browser import _daemon_request

        result = _daemon_request(
            browser._daemon_name(),
            {
                "method": "Runtime.evaluate",
                "params": {"expression": "window.location.href", "returnByValue": True},
                "session_id": None,
            },
            timeout=3.0,
        )
        value = result.get("result", {}).get("result", {}).get("value")
        return str(value) if isinstance(value, str) else None
    except Exception:
        return None


def _is_real_page(url: str | None) -> bool:
    return bool(url) and not url.lower().startswith(BLANK_PREFIXES)


def _prepare_profile_dir(path: Path) -> Path:
    """Ensure the persistent Chromium profile directory exists and has no stale lock files."""
    path.mkdir(parents=True, exist_ok=True)
    for lock_name in ("SingletonLock", "SingletonCookie", "SingletonSocket"):
        lock_file = path / lock_name
        with contextlib.suppress(OSError):
            lock_file.unlink(missing_ok=True)
    return path


def _compress_image_if_needed(data: bytes, media_type: str) -> tuple[bytes, str]:
    """Re-encode oversized screenshots as JPEG so they stay fast and under attachment limits."""
    if len(data) <= MAX_SCREENSHOT_BYTES:
        return data, media_type
    try:
        with Image.open(io.BytesIO(data)) as img:
            rgb = img.convert("RGB")
            rgb.thumbnail((1440, 1440))
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=75, optimize=True)
            return buf.getvalue(), "image/jpeg"
    except Exception:
        logger.warning("Could not compress oversized screenshot (%d bytes); dropping it", len(data))
        return b"", media_type


class BrowserRunner:
    """Runs Browser Use tasks one at a time so Chromium never exhausts container memory."""

    def __init__(self, config: Config) -> None:
        self._config = config
        self._semaphore = asyncio.Semaphore(1)

    @property
    def is_busy(self) -> bool:
        return self._semaphore.locked()

    async def run(
        self,
        task: str,
        *,
        include_screenshot: bool | None = None,
        on_start: Callable[[bool], Awaitable[None]] | None = None,
    ) -> BrowserTaskResult:
        """Execute a browser task and optionally capture the final webpage screenshot."""
        want_screenshot = self._config.send_screenshots and (
            True if include_screenshot is None else include_screenshot
        )

        if on_start is not None:
            with contextlib.suppress(Exception):
                await on_start(self._semaphore.locked())

        async with self._semaphore:
            return await self._execute(task, want_screenshot=want_screenshot)

    async def _execute(self, task: str, *, want_screenshot: bool) -> BrowserTaskResult:
        # Lazy import so ANONYMIZED_TELEMETRY=false is already applied and unit tests stay light.
        from browser_use import Agent, Browser, ChatOpenAI

        workspace = Path(tempfile.mkdtemp(prefix="bu-workspace-"))
        browser: Any = None
        try:
            domain_kwargs: dict[str, Any] = {}
            if self._config.allowed_domains:
                domain_kwargs["allowed_domains"] = list(self._config.allowed_domains)
            if self._config.prohibited_domains:
                domain_kwargs["prohibited_domains"] = list(self._config.prohibited_domains)

            if self._config.browser_use_api_key:
                browser = Browser(
                    "cloud",
                    api_key=self._config.browser_use_api_key,
                    keep_alive=True,
                    **domain_kwargs,
                )
            else:
                local_kwargs: dict[str, Any] = {}
                if self._config.persist_browser_profile:
                    profile_dir = _prepare_profile_dir(self._config.data_dir / "chrome-profile")
                    local_kwargs["user_data_dir"] = profile_dir
                browser = Browser(
                    "chromium",
                    headless=True,
                    keep_alive=True,
                    **local_kwargs,
                    **domain_kwargs,
                )

            llm = ChatOpenAI(
                self._config.openrouter_model,
                api_key=self._config.openrouter_api_key,
                base_url=OPENROUTER_BASE_URL,
            )
            custom = self._config.effective_instructions()
            extension = (
                f"{BROWSER_SYSTEM_EXTENSION}\n\nAdditional user instructions:\n{custom}"
                if custom
                else BROWSER_SYSTEM_EXTENSION
            )
            agent = Agent(
                task=task,
                llm=llm,
                browser=browser,
                workspace=workspace,
                judge=False,
                extend_system_message=extension,
            )

            history = await agent.run(
                max_steps=self._config.max_steps,
                timeout=self._config.task_timeout_s,
            )

            raw_url = await asyncio.to_thread(_current_page_url, browser)
            final_url = raw_url if _is_real_page(raw_url) else None

            screenshot: bytes | None = None
            media_type = "image/jpeg"
            if want_screenshot and history.steps > 0:
                screenshot, media_type = await self._capture_screenshot(
                    browser,
                    history,
                    has_real_page=final_url is not None,
                )

            partial_text = str(history.partial).strip() if history.partial else None
            answer = (history.final_result() or "").strip()
            if not answer:
                if history.error:
                    answer = f"Browser task failed: {history.error}"
                elif partial_text:
                    answer = partial_text
                else:
                    answer = (
                        f"Browser task ended with status '{history.status}' without a final answer."
                    )

            return BrowserTaskResult(
                text=answer,
                status=history.status,
                steps=history.steps,
                duration_s=history.duration_s,
                final_url=final_url,
                partial=partial_text,
                screenshot=screenshot or None,
                screenshot_media_type=media_type,
            )
        finally:
            if browser is not None:
                with contextlib.suppress(Exception):
                    await browser.stop()
            shutil.rmtree(workspace, ignore_errors=True)

    async def _capture_screenshot(
        self,
        browser: Any,
        history: Any,
        *,
        has_real_page: bool,
    ) -> tuple[bytes | None, str]:
        """Capture the final live page if it navigated somewhere real, else reuse the last shot."""
        raw: bytes | None = None
        media_type = "image/jpeg"

        if has_real_page:
            with contextlib.suppress(Exception):
                raw = await asyncio.to_thread(browser._screenshot, FINAL_SCREENSHOT_TIMEOUT_S)

        if not raw:
            fallback = _extract_last_image(getattr(history, "messages", []) or [])
            if fallback is not None:
                raw, media_type = fallback

        if not raw:
            return None, media_type

        compressed, media_type = _compress_image_if_needed(raw, media_type)
        return (compressed or None), media_type
