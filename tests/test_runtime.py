"""Tests for the conversation controller, browser runner helpers, and Photon 2.0 runtime."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import (
    BinaryContent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from browser_use_photon.agent import (
    ConversationController,
    SessionStore,
    _TurnDeps,
    format_for_messaging,
)
from browser_use_photon.allowlist import AllowlistGuard
from browser_use_photon.browser import (
    BrowserTaskResult,
    _extract_last_image,
    _is_real_page,
    _prepare_profile_dir,
)
from browser_use_photon.config import Config
from browser_use_photon.runtime import PhotonRuntime, extract_content, extract_text, split_message


def _make_config(tmp_path: Path, **overrides: str) -> Config:
    env = {
        "PHOTON_PROJECT_ID": "pho_prj_test",
        "PHOTON_API_KEY": "test_key",
        "OPENROUTER_API_KEY": "sk-or-v1-test",
        "PHOTON_ALLOWED_USERS": "+14155550100",
        "DATA_DIR": str(tmp_path),
    }
    env.update(overrides)
    return Config.from_env(env)


def _make_event(
    *,
    message_id: str = "pho_msg_1",
    space_id: str = "pho_spc_1",
    platform: str = "imessage",
    sender_id: str = "pho_usr_human",
    sender_kind: str = "human",
    sender_handle: str | None = "+14155550100",
    agent_id: str | None = "pho_usr_agent",
    text: str = "Hi",
    content: dict[str, Any] | None = None,
) -> dict[str, Any]:
    received_by = {"id": agent_id, "kind": "agent"} if agent_id else None
    return {
        "id": f"evt_{message_id}",
        "type": "message.received",
        "data": {
            "object": {
                "id": message_id,
                "status": "received",
                "platform": platform,
                "space": {"id": space_id, "kind": "direct"},
                "sentBy": {
                    "id": sender_id,
                    "kind": sender_kind,
                    **({"handle": sender_handle} if sender_handle is not None else {}),
                },
                "receivedBy": received_by,
                "content": content if content is not None else {"type": "text", "text": text},
            }
        },
    }


class FakeProjectsApi:
    def __init__(self) -> None:
        self.sent: list[Any] = []
        self.uploads: list[Any] = []
        self.downloads: list[str] = []
        self.attachments: dict[str, tuple[str, bytes]] = {}

    async def send_message(self, inp: Any) -> dict[str, Any]:
        self.sent.append(inp)
        return {"id": f"sent_{len(self.sent)}"}

    async def upload_attachment(self, inp: Any) -> SimpleNamespace:
        self.uploads.append(inp)
        return SimpleNamespace(id=f"pho_att_{len(self.uploads)}")

    async def get_attachment(self, inp: Any) -> SimpleNamespace:
        att_id = inp.path.attachment_id
        content_type, data = self.attachments[att_id]
        return SimpleNamespace(id=att_id, contentType=content_type, sizeBytes=len(data))

    async def download_attachment(self, inp: Any) -> bytes:
        att_id = inp.path.attachment_id
        self.downloads.append(att_id)
        return self.attachments[att_id][1]


class FakeSdk:
    def __init__(self) -> None:
        self.projects = FakeProjectsApi()

    async def close(self) -> None:
        pass


class FakeBrowserRunner:
    def __init__(self, result: BrowserTaskResult, delay_s: float = 0.0) -> None:
        self.result = result
        self.delay_s = delay_s
        self.tasks: list[str] = []

    async def run(
        self,
        task: str,
        *,
        include_screenshot: bool | None = None,
        on_start: Any = None,
    ) -> BrowserTaskResult:
        self.tasks.append(task)
        if on_start is not None:
            await on_start(False)
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        return self.result


def _make_fake_chat_agent(*, trigger_browse: bool) -> Agent[_TurnDeps, str]:
    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        # If the browse tool already returned, summarize it.
        has_tool_return = any(
            isinstance(part, ToolReturnPart)
            for msg in messages
            if isinstance(msg, ModelRequest)
            for part in msg.parts
        )
        if trigger_browse and not has_tool_return:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="browse", args={"task": "Visit example.com"})]
            )
        if has_tool_return:
            return ModelResponse(parts=[TextPart(content="Top story is Example Title.")])
        return ModelResponse(parts=[TextPart(content="Hello! Tell me what to browse.")])

    agent: Agent[_TurnDeps, str] = Agent(
        model=FunctionModel(model_fn),
        deps_type=_TurnDeps,
    )

    @agent.tool
    async def browse(ctx: RunContext[_TurnDeps], task: str, capture_screenshot: bool = True) -> str:
        res = await ctx.deps.runner.run(
            task,
            include_screenshot=capture_screenshot,
            on_start=ctx.deps.on_browse_start,
        )
        if res.screenshot:
            ctx.deps.screenshot = res.screenshot
            ctx.deps.screenshot_media_type = res.screenshot_media_type
        return res.text

    return agent


def test_extract_text_and_split_message() -> None:
    assert extract_text({"type": "text", "text": "  hello  "}) == "hello"
    assert (
        extract_text(
            {
                "type": "group",
                "parts": [{"type": "text", "text": "line 1"}, {"type": "text", "text": "line 2"}],
            }
        )
        == "line 1\nline 2"
    )
    assert extract_text({"type": "typing", "active": True}) == ""

    chunks = split_message("word " * 40, limit=50)
    assert len(chunks) > 1
    assert all(len(c) <= 50 for c in chunks)


def test_browser_helpers() -> None:
    assert _is_real_page("https://news.ycombinator.com") is True
    assert _is_real_page("about:blank") is False
    assert _is_real_page("chrome://newtab") is False
    assert _is_real_page(None) is False

    img = BinaryContent(data=b"\xff\xd8\xff\xe0fakejpeg", media_type="image/jpeg")
    msg = ModelRequest(parts=[ToolReturnPart(tool_name="exec", content=[img], tool_call_id="1")])
    assert _extract_last_image([msg]) == (b"\xff\xd8\xff\xe0fakejpeg", "image/jpeg")


async def test_runtime_blocks_unauthorized_sender_before_side_effects(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    sdk = FakeSdk()
    runner = FakeBrowserRunner(BrowserTaskResult("ok", "completed", 1, 1.0))
    controller = ConversationController(
        runner=runner,
        sessions=SessionStore(tmp_path / "sessions.json"),
        chat_agent=_make_fake_chat_agent(trigger_browse=False),
    )
    runtime = PhotonRuntime(
        cfg,
        controller,
        sdk=sdk,  # type: ignore[arg-type]
        guard=AllowlistGuard(cfg.allowed_users),
    )

    assert await runtime.handle_event(_make_event(sender_handle="+19995550199", text="Hi")) is True
    assert sdk.projects.sent == []
    assert runner.tasks == []


async def test_runtime_skips_non_human_messages(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    sdk = FakeSdk()
    runner = FakeBrowserRunner(BrowserTaskResult("ok", "completed", 1, 1.0))
    controller = ConversationController(
        runner=runner,
        sessions=SessionStore(tmp_path / "sessions.json"),
        chat_agent=_make_fake_chat_agent(trigger_browse=False),
    )
    runtime = PhotonRuntime(
        cfg,
        controller,
        sdk=sdk,  # type: ignore[arg-type]
        guard=AllowlistGuard(cfg.allowed_users),
    )

    assert await runtime.handle_event(_make_event(sender_kind="agent", text="echo")) is True
    assert sdk.projects.sent == []


async def test_runtime_sends_text_and_screenshot_separately(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    sdk = FakeSdk()
    runner = FakeBrowserRunner(
        BrowserTaskResult(
            text="Example Title",
            status="completed",
            steps=3,
            duration_s=2.5,
            screenshot=b"\xff\xd8\xff\xe0jpegbytes",
            screenshot_media_type="image/jpeg",
        )
    )
    controller = ConversationController(
        runner=runner,
        sessions=SessionStore(tmp_path / "sessions.json"),
        chat_agent=_make_fake_chat_agent(trigger_browse=True),
    )
    runtime = PhotonRuntime(
        cfg,
        controller,
        sdk=sdk,  # type: ignore[arg-type]
        guard=AllowlistGuard(cfg.allowed_users),
    )

    await runtime.handle_event(_make_event(message_id="pho_msg_42", text="Check example.com"))
    await asyncio.gather(*list(runtime._inflight))

    assert runner.tasks == ["Visit example.com"]
    assert len(sdk.projects.uploads) == 1
    assert sdk.projects.uploads[0].headers.idempotency_key == "reply:pho_msg_42:shot-up"

    types_sent = [item.body.content.type for item in sdk.projects.sent]
    assert "message.read" in types_sent
    assert "typing" in types_sent
    assert "text" in types_sent
    assert "attachment" in types_sent

    text_msgs = [i for i in sdk.projects.sent if i.body.content.type == "text"]
    assert any(
        m.headers.idempotency_key == "reply:pho_msg_42:ack"
        and "Opening the browser" in m.body.content.text
        for m in text_msgs
    )
    final_msg = next(m for m in text_msgs if m.headers.idempotency_key == "reply:pho_msg_42")
    assert final_msg.body.content.text == "Top story is Example Title."

    att_msg = next(i for i in sdk.projects.sent if i.body.content.type == "attachment")
    assert att_msg.headers.idempotency_key == "reply:pho_msg_42:shot"
    assert att_msg.body.content.attachmentId == "pho_att_1"


async def test_cancel_command_interrupts_inflight_browser_task(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    sdk = FakeSdk()
    runner = FakeBrowserRunner(BrowserTaskResult("slow", "completed", 1, 5.0), delay_s=5.0)
    controller = ConversationController(
        runner=runner,
        sessions=SessionStore(tmp_path / "sessions.json"),
        chat_agent=_make_fake_chat_agent(trigger_browse=True),
    )
    runtime = PhotonRuntime(
        cfg,
        controller,
        sdk=sdk,  # type: ignore[arg-type]
        guard=AllowlistGuard(cfg.allowed_users),
    )

    await runtime.handle_event(_make_event(message_id="pho_msg_1", text="Slow task"))
    await asyncio.sleep(0.05)
    assert controller.has_active_task("pho_spc_1")

    await runtime.handle_event(_make_event(message_id="pho_msg_2", text="/cancel"))
    await asyncio.gather(*list(runtime._inflight), return_exceptions=True)

    assert not controller.has_active_task("pho_spc_1")
    texts = [i.body.content.text for i in sdk.projects.sent if i.body.content.type == "text"]
    assert "Cancelling the current task." in texts


async def test_build_chat_agent_and_commands(tmp_path: Path) -> None:
    from browser_use_photon.agent import build_chat_agent

    cfg = _make_config(tmp_path)
    runner = FakeBrowserRunner(BrowserTaskResult("Found it", "completed", 1, 0.5))
    sessions = SessionStore(tmp_path / "sessions.json")
    chat_agent = build_chat_agent(cfg)
    controller = ConversationController(
        runner=runner,
        sessions=sessions,
        chat_agent=chat_agent,
    )

    help_reply = await controller.handle_command("pho_spc_1", "/help")
    assert help_reply is not None and "/cancel" in help_reply.text

    await sessions.append("pho_spc_1", "hi", "hello")
    assert "Recent conversation:" in await sessions.recent_context("pho_spc_1")

    reset_reply = await controller.handle_command("pho_spc_1", "/reset")
    assert reset_reply is not None and "cleared" in reset_reply.text.lower()
    assert await sessions.recent_context("pho_spc_1") == ""


async def test_socketio_stream_handshake_and_delivery(tmp_path: Path) -> None:
    import socketio as sio_lib
    from aiohttp import web

    sio_server = sio_lib.AsyncServer(async_mode="aiohttp")
    app = web.Application()
    sio_server.attach(app, socketio_path="/v1/projects/pho_prj_test/events/ws")

    subscribed = asyncio.Event()
    received_subscribe: dict[str, Any] = {}
    client_sid: list[str] = []

    @sio_server.on("subscribe")
    async def on_subscribe(sid: str, data: dict[str, Any]) -> dict[str, Any]:
        client_sid.append(sid)
        received_subscribe.update(data)
        subscribed.set()
        return {"ok": True, "apiVersion": "2026-07-01", "startSeq": 5}

    runner_web = web.AppRunner(app)
    await runner_web.setup()
    site = web.TCPSite(runner_web, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

    cfg = _make_config(tmp_path, PHOTON_API_URL=f"http://127.0.0.1:{port}")
    sdk = FakeSdk()
    browser_runner = FakeBrowserRunner(
        BrowserTaskResult(
            text="Example Title",
            status="completed",
            steps=2,
            duration_s=1.0,
            screenshot=b"\xff\xd8\xff\xe0jpegbytes",
        )
    )
    controller = ConversationController(
        runner=browser_runner,
        sessions=SessionStore(tmp_path / "sessions.json"),
        chat_agent=_make_fake_chat_agent(trigger_browse=True),
    )
    runtime = PhotonRuntime(
        cfg,
        controller,
        sdk=sdk,  # type: ignore[arg-type]
        guard=AllowlistGuard(cfg.allowed_users),
    )

    runtime_task = asyncio.create_task(runtime.start())
    try:
        await asyncio.wait_for(subscribed.wait(), timeout=5.0)
        assert received_subscribe == {"startSeq": 0, "apiVersion": "2026-07-01"}

        await sio_server.emit(
            "delivery",
            (_make_event(message_id="pho_msg_ws", text="Check example.com"), {"seq": 6}),
            to=client_sid[0],
        )

        # Wait until both text and screenshot replies are sent.
        for _ in range(50):
            sent_types = {i.body.content.type for i in sdk.projects.sent}
            if {"text", "attachment"}.issubset(sent_types):
                break
            await asyncio.sleep(0.05)

        assert {"message.read", "typing", "text", "attachment"}.issubset(
            {i.body.content.type for i in sdk.projects.sent}
        )
        assert await runtime._cursor_store.load() == 6
    finally:
        await runtime.stop()
        await asyncio.wait_for(runtime_task, timeout=5.0)
        await runner_web.cleanup()


def test_format_for_messaging_and_profile_dir(tmp_path: Path) -> None:
    raw = (
        "### Top Results\n"
        "- **AirPods Pro** at [Apple Store](https://apple.com/airpods)\n"
        "- Direct link: [https://example.com](https://example.com)\n"
        "- Use `coupon` code\n"
    )
    formatted = format_for_messaging(raw, platform="imessage")
    assert "###" not in formatted
    assert "**" not in formatted
    assert "`" not in formatted
    assert "Apple Store: https://apple.com/airpods" in formatted
    assert "Direct link: https://example.com" in formatted
    assert "](https://" not in formatted

    profile_dir = tmp_path / "chrome-profile"
    profile_dir.mkdir()
    (profile_dir / "SingletonLock").write_text("stale", encoding="utf-8")
    _prepare_profile_dir(profile_dir)
    assert not (profile_dir / "SingletonLock").exists()


async def test_email_threading_inbound_images_and_custom_tools(tmp_path: Path) -> None:
    from browser_use_photon.agent import build_chat_agent

    cfg = _make_config(tmp_path)
    registered: list[str] = []

    def register_custom(agent: Agent[_TurnDeps, str]) -> None:
        @agent.tool_plain
        async def custom_ping() -> str:
            return "pong"

        registered.append("custom_ping")

    chat_agent = build_chat_agent(cfg, register_tools=register_custom)
    assert registered == ["custom_ping"]
    assert "custom_ping" in chat_agent._function_toolset.tools

    sdk = FakeSdk()
    sdk.projects.attachments["pho_att_in"] = ("image/png", b"\x89PNG\r\n\x1a\nfake")
    seen_binary: list[BinaryContent] = []

    def capture_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        for msg in messages:
            if isinstance(msg, ModelRequest):
                for part in msg.parts:
                    content = getattr(part, "content", None)
                    if isinstance(content, (list, tuple)):
                        for item in content:
                            if isinstance(item, BinaryContent):
                                seen_binary.append(item)
        return ModelResponse(
            parts=[TextPart(content="Saw **your image** at [Site](https://ex.io)")]
        )

    fake_agent: Agent[_TurnDeps, str] = Agent(
        model=FunctionModel(capture_model),
        deps_type=_TurnDeps,
    )
    controller = ConversationController(
        runner=FakeBrowserRunner(BrowserTaskResult("ok", "completed", 1, 0.5)),
        sessions=SessionStore(tmp_path / "sessions.json"),
        chat_agent=fake_agent,
    )
    runtime = PhotonRuntime(
        cfg,
        controller,
        sdk=sdk,  # type: ignore[arg-type]
        guard=AllowlistGuard(cfg.allowed_users),
    )

    text, ids = extract_content(
        {
            "type": "group",
            "parts": [
                {"type": "text", "text": "What is this?"},
                {"type": "attachment", "attachmentId": "pho_att_in"},
            ],
        }
    )
    assert text == "What is this?" and ids == ["pho_att_in"]

    # Unauthorized sender must not trigger attachment download
    await runtime.handle_event(
        _make_event(
            message_id="pho_msg_deny",
            sender_handle="+19995550199",
            content={"type": "attachment", "attachmentId": "pho_att_in"},
        )
    )
    assert sdk.projects.downloads == []

    # Authorized email with image preserves email thread via parentMessageId
    await runtime.handle_event(
        _make_event(
            message_id="pho_msg_email",
            platform="email",
            content={
                "type": "group",
                "parts": [
                    {"type": "text", "text": "Check this"},
                    {"type": "attachment", "attachmentId": "pho_att_in"},
                ],
            },
        )
    )
    await asyncio.gather(*list(runtime._inflight))

    assert sdk.projects.downloads == ["pho_att_in"]
    assert len(seen_binary) == 1
    assert seen_binary[0].media_type == "image/png"
    reply_msg = next(i for i in sdk.projects.sent if i.body.content.type == "text")
    assert reply_msg.body.parentMessageId == "pho_msg_email"
    assert "Site: https://ex.io" in reply_msg.body.content.text
