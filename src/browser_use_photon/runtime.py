"""Photon 2.0 Socket.IO event stream and messaging runtime."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import uuid
from pathlib import Path
from typing import Any, cast

import socketio
from photon_api import ApiError, PhotonError, TransportError
from photon_api.uploads import UploadFile
from photon_api.v2026_07_01 import API_VERSION, AsyncPhoton
from photon_api.v2026_07_01.generated.models import (
    SendAttachmentContent,
    SendMessageReadContent,
    SendMessageRequest,
    SendTextContent,
    SendTypingContent,
)
from photon_api.v2026_07_01.rpc_generated import (
    DownloadAttachmentInput,
    DownloadAttachmentPath,
    GetAttachmentInput,
    GetAttachmentPath,
    MarkSpaceReadHeader,
    MarkSpaceReadInput,
    MarkSpaceReadPath,
    MarkSpaceReadQuery,
    SendMessageHeader,
    SendMessageInput,
    SendMessagePath,
    UploadAttachmentHeader,
    UploadAttachmentInput,
    UploadAttachmentPath,
)
from pydantic_ai.messages import BinaryContent

from browser_use_photon import __version__
from browser_use_photon.agent import AgentReply, ConversationController
from browser_use_photon.allowlist import (
    AllowDecision,
    AllowlistGuard,
    PhotonHandleLookup,
    SetupReminders,
)
from browser_use_photon.config import Config
from browser_use_photon.cursor import FileCursorStore, write_json_atomic

logger = logging.getLogger(__name__)

USER_AGENT = f"browser-use-photon/{__version__}"
SUBSCRIBE_TIMEOUT_S = 10.0
QUEUE_LIMIT = 128
TYPING_REFRESH_S = 6.0
MAX_MESSAGE_CHARS = 3800
MAX_INBOUND_IMAGE_BYTES = 8 * 1024 * 1024
MAX_INBOUND_IMAGES = 3
_TEXT_TYPES = frozenset({"text"})
_ATTACHMENT_TYPES = frozenset({"attachment"})
_SETUP_HINT = (
    "This agent only answers people on its allowed list. If this is your agent, "
    "add your number or email to ALLOWED_SENDERS in Railway service variables, then redeploy."
)


def extract_content(content: dict[str, Any] | None) -> tuple[str, list[str]]:
    """Extract plain text and attachment IDs from a Photon message content object."""
    if not content:
        return "", []
    kind = content.get("type")
    if kind == "group":
        texts: list[str] = []
        attachment_ids: list[str] = []
        for item in cast(list[Any], content.get("parts") or []):
            if isinstance(item, dict):
                piece, ids = extract_content(cast(dict[str, Any], item))
                if piece:
                    texts.append(piece)
                attachment_ids.extend(ids)
        return "\n".join(texts), attachment_ids
    if kind in _TEXT_TYPES:
        text = content.get("text")
        if isinstance(text, str):
            return text.strip(), []
    if kind in _ATTACHMENT_TYPES:
        attachment_id = content.get("attachmentId")
        if isinstance(attachment_id, str) and attachment_id:
            return "", [attachment_id]
    return "", []


def extract_text(content: dict[str, Any] | None) -> str:
    """Extract plain text from a Photon message content object."""
    text, _ = extract_content(content)
    return text


def split_message(text: str, *, limit: int = MAX_MESSAGE_CHARS) -> list[str]:
    """Split long replies cleanly on paragraph/line boundaries under the channel character limit."""
    stripped = text.strip()
    if not stripped:
        return []
    if len(stripped) <= limit:
        return [stripped]
    chunks: list[str] = []
    remaining = stripped
    while len(remaining) > limit:
        cut = remaining.rfind("\n\n", 0, limit)
        if cut < limit // 2:
            cut = remaining.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = remaining.rfind(" ", 0, limit)
        if cut < limit // 2:
            cut = limit
        chunks.append(remaining[:cut].rstrip())
        remaining = remaining[cut:].lstrip()
    if remaining:
        chunks.append(remaining)
    return chunks


class SpaceStore:
    """Remember which agent ID speaks in each space (for group chats that omit receivedBy)."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._spaces: dict[str, str] = {}
        with contextlib.suppress(FileNotFoundError, ValueError, OSError):
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self._spaces = {str(k): str(v) for k, v in data.items() if isinstance(v, str)}

    def get(self, space_id: str) -> str | None:
        return self._spaces.get(space_id)

    def remember(self, space_id: str, agent_id: str) -> None:
        if self._spaces.get(space_id) == agent_id:
            return
        self._spaces[space_id] = agent_id
        with contextlib.suppress(OSError):
            write_json_atomic(self._path, self._spaces)


class PhotonRuntime:
    """Owns the Photon 2.0 Socket.IO stream, allowlist screening, and reply delivery."""

    def __init__(
        self,
        config: Config,
        controller: ConversationController,
        *,
        sdk: AsyncPhoton | None = None,
        guard: AllowlistGuard | None = None,
        cursor_store: FileCursorStore | None = None,
        space_store: SpaceStore | None = None,
    ) -> None:
        self._config = config
        self._controller = controller
        self._sdk = sdk or AsyncPhoton(
            base_url=config.photon_api_url,
            headers={"Authorization": f"Bearer {config.photon_api_key}"},
            user_agent=USER_AGENT,
        )
        self._guard = guard or AllowlistGuard(
            config.allowed_users,
            PhotonHandleLookup(self._sdk, config.photon_project_id),
        )
        self._cursor_store = cursor_store or FileCursorStore(config.data_dir / "cursor.json")
        self._spaces = space_store or SpaceStore(config.data_dir / "spaces.json")
        self._reminders = SetupReminders(config.data_dir / "setup_reminders.json")

        self._cursor = 0
        self._last_queued = 0
        self._queue: asyncio.Queue[tuple[dict[str, Any], int]] = asyncio.Queue(maxsize=QUEUE_LIMIT)
        self._sio: socketio.AsyncClient | None = None
        self._worker: asyncio.Task[None] | None = None
        self._restart_task: asyncio.Task[None] | None = None
        self._inflight: set[asyncio.Task[None]] = set()
        self._stopped = asyncio.Event()
        self._running = False

    async def start(self) -> None:
        self._config.data_dir.mkdir(parents=True, exist_ok=True)
        self._cursor = await self._cursor_store.load()
        self._last_queued = self._cursor

        if self._guard.is_empty:
            logger.error(
                "No allowed senders. Set ALLOWED_SENDERS and redeploy to enable browser tasks."
            )

        self._sio = self._build_socket()
        self._stopped.clear()
        self._running = True
        self._worker = asyncio.create_task(self._work(), name="photon-deliveries")
        try:
            await self._connect()
            logger.info(
                "Connected to Photon project %s (cursor=%d, browser=%s)",
                self._config.photon_project_id,
                self._cursor,
                "cloud" if self._config.browser_use_api_key else "local-chromium",
            )
            await self._stopped.wait()
        finally:
            await self.stop()

    async def stop(self) -> None:
        self._running = False
        self._stopped.set()
        for task in (*list(self._inflight), self._restart_task, self._worker):
            if task and task is not asyncio.current_task():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        self._inflight.clear()
        self._restart_task = self._worker = None
        if self._sio is not None:
            with contextlib.suppress(Exception):
                await self._sio.shutdown()
            self._sio = None
        with contextlib.suppress(Exception):
            await self._sdk.close()

    def _build_socket(self) -> socketio.AsyncClient:
        sio = socketio.AsyncClient(reconnection=True, logger=False, engineio_logger=False)

        @sio.event
        async def connect() -> None:
            acknowledged = asyncio.Event()
            failure: list[str] = []

            def on_subscribe(result: dict[str, Any]) -> None:
                if not result.get("ok"):
                    failure.append(str((result.get("error") or {}).get("code") or "unknown"))
                elif result.get("apiVersion") not in (None, API_VERSION):
                    failure.append(f"apiVersion {result.get('apiVersion')}")
                else:
                    start_seq = int(result.get("startSeq") or 0)
                    if self._cursor == 0 and start_seq > 0:
                        self._cursor = start_seq
                        self._last_queued = max(self._last_queued, start_seq)
                        asyncio.get_running_loop().create_task(self._cursor_store.save(start_seq))
                acknowledged.set()

            await sio.emit(
                "subscribe",
                {"startSeq": self._cursor, "apiVersion": API_VERSION},
                callback=on_subscribe,
            )
            try:
                await asyncio.wait_for(acknowledged.wait(), timeout=SUBSCRIBE_TIMEOUT_S)
            except TimeoutError:
                logger.error("Photon subscribe timed out; reconnecting from saved cursor")
                self._schedule_restart()
                return
            if failure:
                logger.error("Photon refused subscription: %s", failure[0])
                self._schedule_restart()

        @sio.event
        async def disconnect(reason: Any = None) -> None:
            logger.warning("Photon stream disconnected (%s); waiting for reconnect", reason)

        @sio.event
        async def connect_error(data: Any) -> None:
            logger.error("Photon stream refused connection: %s", data)

        @sio.on("delivery")
        async def delivery(event: dict[str, Any], metadata: dict[str, Any]) -> None:
            seq = int(metadata.get("seq") or 0)
            if seq <= self._last_queued:
                return
            try:
                self._queue.put_nowait((event, seq))
                self._last_queued = seq
            except asyncio.QueueFull:
                logger.error("Delivery queue full; resubscribing from saved cursor")
                self._schedule_restart()

        @sio.on("delivery_error")
        async def delivery_error(error: Any) -> None:
            logger.error("Photon delivery error: %s", error)

        return sio

    async def _connect(self) -> None:
        assert self._sio is not None
        await self._sio.connect(
            self._config.photon_api_url,
            socketio_path=f"/v1/projects/{self._config.photon_project_id}/events/ws",
            transports=["websocket"],
            headers={"Authorization": f"Bearer {self._config.photon_api_key}"},
            wait_timeout=20,
            retry=True,
        )

    def _schedule_restart(self) -> None:
        if self._restart_task is None or self._restart_task.done():
            self._restart_task = asyncio.create_task(self._restart(), name="photon-resubscribe")

    async def _restart(self) -> None:
        while not self._queue.empty():
            self._queue.get_nowait()
        self._last_queued = self._cursor
        if self._sio is not None:
            with contextlib.suppress(Exception):
                await self._sio.disconnect()
        await asyncio.sleep(1.0)
        if self._running and self._sio is not None:
            await self._connect()

    async def _work(self) -> None:
        while True:
            event, seq = await self._queue.get()
            if seq <= self._cursor:
                continue
            try:
                should_advance = await self.handle_event(event)
            except Exception:
                logger.exception("Unhandled error processing event %s", event.get("id"))
                should_advance = True
            if should_advance:
                self._cursor = seq
                await self._cursor_store.save(seq)
            else:
                self._schedule_restart()

    async def handle_event(self, event: dict[str, Any]) -> bool:
        """Screen and dispatch one Photon event. Returns False only when a retry is needed."""
        if event.get("type") != "message.received":
            return True
        data = cast(dict[str, Any], event.get("data") or {})
        message = cast(dict[str, Any], data.get("object") or {})
        if message.get("status") != "received":
            return True

        sent_by = cast(dict[str, Any], message.get("sentBy") or {})
        received_by = cast(dict[str, Any] | None, message.get("receivedBy"))
        space = cast(dict[str, Any], message.get("space") or {})

        platform = str(message.get("platform") or "")
        space_id = str(space.get("id") or "")
        message_id = str(message.get("id") or "")
        sender_id = str(sent_by.get("id") or "")
        if not space_id or not message_id or not sender_id:
            return True

        # Answer humans only: never self-echo or loop with another agent.
        if sent_by.get("kind") != "human":
            return True

        if received_by is not None:
            if received_by.get("kind") != "agent" or received_by.get("id") == sender_id:
                return True
            agent_id = str(received_by.get("id") or "")
        else:
            agent_id = self._spaces.get(space_id) or ""
            if not agent_id or agent_id == sender_id:
                return True
        if not agent_id:
            return True

        text, attachment_ids = extract_content(cast(dict[str, Any] | None, message.get("content")))
        if not text and not attachment_ids:
            return True

        # An unconfigured service can only send this fixed reminder, never execute a request.
        reply_parent = message_id if platform == "email" else None
        if self._guard.is_empty:
            if await self._reminders.reserve(sender_id):
                await self._send_text(
                    space_id,
                    agent_id,
                    _SETUP_HINT,
                    idempotency_key=f"setup:{message_id}",
                    parent_message_id=reply_parent,
                )
            return True

        # Authorize before read receipts, downloads, typing, or browsing.
        raw_handle = sent_by.get("handle")
        decision = await self._guard.check(
            sender_id,
            raw_handle if isinstance(raw_handle, str) else None,
        )
        if decision is AllowDecision.RETRY:
            return False
        if decision is AllowDecision.DENY:
            return True

        self._spaces.remember(space_id, agent_id)

        # Commands execute immediately, even if a browser task is currently running.
        if text:
            cmd_reply = await self._controller.handle_command(space_id, text)
            if cmd_reply is not None:
                await self._send_reply(
                    space_id,
                    agent_id,
                    message_id,
                    cmd_reply,
                    parent_message_id=reply_parent,
                )
                return True

        if self._controller.has_active_task(space_id):
            await self._send_text(
                space_id,
                agent_id,
                "Still working on your previous request. Send /cancel to stop it.",
                idempotency_key=f"reply:{message_id}",
                parent_message_id=reply_parent,
            )
            return True

        # Dispatch asynchronously so /cancel or other spaces are never blocked by a long browse.
        task = asyncio.create_task(
            self._process_turn(
                space_id=space_id,
                agent_id=agent_id,
                message_id=message_id,
                platform=platform,
                text=text,
                attachment_ids=attachment_ids,
                parent_message_id=reply_parent,
            ),
            name=f"turn-{message_id}",
        )
        self._inflight.add(task)
        task.add_done_callback(self._inflight.discard)
        return True

    async def _call_with_attachment_retry(self, fn: Any) -> Any:
        """Retry once when an inbound attachment is still being ingested (409/429/503)."""
        for attempt in range(2):
            try:
                return await fn()
            except ApiError as exc:
                if attempt == 0 and exc.status in {409, 429, 503}:
                    retry_after = 1.5
                    raw = exc.headers.get("retry-after") or exc.headers.get("Retry-After")
                    if raw:
                        with contextlib.suppress(ValueError):
                            retry_after = min(max(float(raw), 0.2), 5.0)
                    await asyncio.sleep(retry_after)
                    continue
                raise
            except TransportError:
                if attempt == 0:
                    await asyncio.sleep(1.0)
                    continue
                raise

    async def _download_inbound_images(self, attachment_ids: list[str]) -> list[BinaryContent]:
        """Download up to MAX_INBOUND_IMAGES image attachments safely after allowlist check."""
        images: list[BinaryContent] = []
        for attachment_id in attachment_ids[:MAX_INBOUND_IMAGES]:
            try:
                meta = await self._call_with_attachment_retry(
                    lambda aid=attachment_id: self._sdk.projects.get_attachment(
                        GetAttachmentInput(
                            path=GetAttachmentPath(
                                id=self._config.photon_project_id,
                                attachmentId=aid,
                            )
                        )
                    )
                )
                content_type = str(getattr(meta, "contentType", "") or "")
                size_bytes = int(getattr(meta, "sizeBytes", 0) or 0)
                if not content_type.startswith("image/"):
                    continue
                if size_bytes > MAX_INBOUND_IMAGE_BYTES:
                    logger.info(
                        "Skipping oversized inbound image %s (%d bytes)",
                        attachment_id,
                        size_bytes,
                    )
                    continue
                data = await self._call_with_attachment_retry(
                    lambda aid=attachment_id: self._sdk.projects.download_attachment(
                        DownloadAttachmentInput(
                            path=DownloadAttachmentPath(
                                id=self._config.photon_project_id,
                                attachmentId=aid,
                            )
                        )
                    )
                )
                if data and len(data) <= MAX_INBOUND_IMAGE_BYTES:
                    images.append(BinaryContent(data=data, media_type=content_type))
            except PhotonError as exc:
                logger.warning("Could not download inbound attachment %s: %s", attachment_id, exc)
            except Exception as exc:
                logger.warning("Could not download inbound attachment %s: %s", attachment_id, exc)
        return images

    async def _process_turn(
        self,
        *,
        space_id: str,
        agent_id: str,
        message_id: str,
        platform: str,
        text: str,
        attachment_ids: list[str],
        parent_message_id: str | None,
    ) -> None:
        await self._mark_read(space_id, agent_id, message_id, platform)
        stop_typing = asyncio.Event()
        typing_started = [False]
        typing_task = asyncio.create_task(
            self._typing_loop(space_id, agent_id, stop_typing, typing_started),
            name=f"typing-{message_id}",
        )
        ack_sent = [False]

        async def _cleanup_typing() -> None:
            if stop_typing.is_set():
                return
            stop_typing.set()
            typing_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await typing_task
            if typing_started[0]:
                typing_started[0] = False
                await self._set_typing(space_id, agent_id, active=False)

        async def _on_browse_start(queued: bool) -> None:
            # Skip standalone progress emails so we don't spam the user's inbox.
            if not self._config.progress_updates or platform == "email" or ack_sent[0]:
                return
            ack_sent[0] = True
            notice = (
                "Another browser task is running — yours is up next."
                if queued
                else "Opening the browser..."
            )
            with contextlib.suppress(Exception):
                await self._send_text(
                    space_id,
                    agent_id,
                    notice,
                    idempotency_key=f"reply:{message_id}:ack",
                    parent_message_id=parent_message_id,
                )

        try:
            images = await self._download_inbound_images(attachment_ids) if attachment_ids else []
            if not text and not images:
                await _cleanup_typing()
                await self._send_text(
                    space_id,
                    agent_id,
                    "Please send a text task or an image I can inspect.",
                    idempotency_key=f"reply:{message_id}",
                    parent_message_id=parent_message_id,
                )
                return
            reply = await self._controller.run_message(
                space_id,
                text,
                images=images,
                platform=platform,
                on_browse_start=_on_browse_start,
            )
            # Stop the typing refresh loop before sending the final reply to avoid post-reply races.
            await _cleanup_typing()
            await self._send_reply(
                space_id,
                agent_id,
                message_id,
                reply,
                parent_message_id=parent_message_id,
            )
        except asyncio.CancelledError:
            logger.info("Turn %s in space %s was cancelled", message_id, space_id)
        except Exception as exc:
            logger.exception("Turn %s failed: %s", message_id, exc)
            await _cleanup_typing()
            with contextlib.suppress(Exception):
                await self._send_text(
                    space_id,
                    agent_id,
                    "Sorry, something went wrong while handling that request. Please try again.",
                    idempotency_key=f"reply:{message_id}:error",
                    parent_message_id=parent_message_id,
                )
        finally:
            await _cleanup_typing()

    async def _typing_loop(
        self,
        space_id: str,
        agent_id: str,
        stop_event: asyncio.Event,
        typing_started: list[bool],
    ) -> None:
        while not stop_event.is_set():
            supported = await self._set_typing(space_id, agent_id, active=True)
            if not supported:
                return
            typing_started[0] = True
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop_event.wait(), timeout=TYPING_REFRESH_S)

    async def _mark_read(
        self,
        space_id: str,
        agent_id: str,
        message_id: str,
        platform: str,
    ) -> None:
        try:
            if platform == "imessage":
                # iMessage marks the whole conversation read via Space read receipts.
                await self._sdk.projects.mark_space_read(
                    MarkSpaceReadInput(
                        path=MarkSpaceReadPath(
                            id=self._config.photon_project_id,
                            spaceId=space_id,
                        ),
                        query=MarkSpaceReadQuery(actorId=agent_id),
                        headers=MarkSpaceReadHeader(idempotency_key=f"read:{message_id}"),
                    )
                )
            else:
                await self._sdk.projects.send_message(
                    SendMessageInput(
                        path=SendMessagePath(id=self._config.photon_project_id),
                        headers=SendMessageHeader(idempotency_key=f"read:{message_id}"),
                        body=SendMessageRequest(
                            spaceId=space_id,
                            senderId=agent_id,
                            parentMessageId=message_id,
                            content=SendMessageReadContent(type="message.read"),
                        ),
                    )
                )
        except ApiError as exc:
            logger.debug("Read receipt not sent for %s: %s", message_id, exc)
        except Exception as exc:
            logger.debug("Read receipt error for %s: %s", message_id, exc)

    async def _set_typing(self, space_id: str, agent_id: str, *, active: bool) -> bool:
        try:
            await self._sdk.projects.send_message(
                SendMessageInput(
                    path=SendMessagePath(id=self._config.photon_project_id),
                    headers=SendMessageHeader(idempotency_key=uuid.uuid4().hex),
                    body=SendMessageRequest(
                        spaceId=space_id,
                        senderId=agent_id,
                        content=SendTypingContent(type="typing", active=active),
                    ),
                )
            )
            return True
        except ApiError as exc:
            logger.debug("Typing indicator not supported or failed: %s", exc)
            return False
        except Exception as exc:
            logger.debug("Typing indicator error: %s", exc)
            return False

    async def _send_reply(
        self,
        space_id: str,
        agent_id: str,
        message_id: str,
        reply: AgentReply,
        *,
        parent_message_id: str | None = None,
    ) -> None:
        chunks = split_message(reply.text)
        for idx, chunk in enumerate(chunks):
            key = f"reply:{message_id}" if idx == 0 else f"reply:{message_id}:{idx}"
            await self._send_text(
                space_id,
                agent_id,
                chunk,
                idempotency_key=key,
                parent_message_id=parent_message_id,
            )

        if reply.screenshot:
            await self._send_screenshot(
                space_id,
                agent_id,
                reply.screenshot,
                reply.screenshot_media_type,
                message_id=message_id,
                parent_message_id=parent_message_id,
            )

    async def _send_text(
        self,
        space_id: str,
        agent_id: str,
        text: str,
        *,
        idempotency_key: str,
        parent_message_id: str | None = None,
    ) -> None:
        kwargs: dict[str, Any] = {}
        if parent_message_id:
            kwargs["parentMessageId"] = parent_message_id
        await self._sdk.projects.send_message(
            SendMessageInput(
                path=SendMessagePath(id=self._config.photon_project_id),
                headers=SendMessageHeader(idempotency_key=idempotency_key),
                body=SendMessageRequest(
                    spaceId=space_id,
                    senderId=agent_id,
                    content=SendTextContent(type="text", format="plain", text=text),
                    **kwargs,
                ),
            )
        )

    async def _send_screenshot(
        self,
        space_id: str,
        agent_id: str,
        data: bytes,
        media_type: str,
        *,
        message_id: str,
        parent_message_id: str | None = None,
    ) -> None:
        ext = "png" if media_type == "image/png" else "jpg"
        try:
            uploaded = await self._sdk.projects.upload_attachment(
                UploadAttachmentInput(
                    path=UploadAttachmentPath(id=self._config.photon_project_id),
                    headers=UploadAttachmentHeader(idempotency_key=f"reply:{message_id}:shot-up"),
                    body=UploadFile(
                        data=data,
                        content_type=media_type,
                        filename=f"screenshot.{ext}",
                    ),
                )
            )
            attachment_id = str(getattr(uploaded, "id", ""))
            if not attachment_id:
                logger.warning("Upload response had no attachment id; skipping screenshot")
                return
            kwargs: dict[str, Any] = {}
            if parent_message_id:
                kwargs["parentMessageId"] = parent_message_id
            await self._sdk.projects.send_message(
                SendMessageInput(
                    path=SendMessagePath(id=self._config.photon_project_id),
                    headers=SendMessageHeader(idempotency_key=f"reply:{message_id}:shot"),
                    body=SendMessageRequest(
                        spaceId=space_id,
                        senderId=agent_id,
                        content=SendAttachmentContent(
                            type="attachment",
                            attachmentId=attachment_id,
                        ),
                        **kwargs,
                    ),
                )
            )
        except Exception as exc:
            logger.warning("Could not send screenshot for %s: %s", message_id, exc)
