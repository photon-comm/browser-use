"""Entrypoint for Browser Use on Photon."""

from __future__ import annotations

import os

# Disable Browser Use's background PostHog telemetry before importing browser_use.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")

import asyncio
import logging
import signal
import sys

from dotenv import load_dotenv

from browser_use_photon.agent import ConversationController, SessionStore, build_chat_agent
from browser_use_photon.browser import BrowserRunner
from browser_use_photon.config import Config, ConfigError
from browser_use_photon.runtime import PhotonRuntime


async def _run(config: Config) -> None:
    runner = BrowserRunner(config)
    sessions = SessionStore(config.data_dir / "sessions.json", max_turns=config.max_history_turns)
    chat_agent = build_chat_agent(config)
    controller = ConversationController(
        runner=runner,
        sessions=sessions,
        chat_agent=chat_agent,
        send_screenshots=config.send_screenshots,
    )
    runtime = PhotonRuntime(config, controller)

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, lambda: asyncio.create_task(runtime.stop()))
        except NotImplementedError:
            pass

    await runtime.start()


def main() -> None:
    load_dotenv()
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        config = Config.from_env()
    except ConfigError as exc:
        print(f"browser-use-photon: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    asyncio.run(_run(config))


if __name__ == "__main__":
    main()
