# Browser Use on Photon

Control a real browser from **iMessage, WhatsApp Business, Telegram, SMS, and email** through [Photon](https://photon.codes), powered by [Browser Use](https://github.com/browser-use/browser-use) 1.0.

Text a task — or send a photo/screenshot with a question — like *"Check the top 3 stories on Hacker News"* or *"Look up flights from SFO to NRT next Friday"*. The agent drives Chromium, replies with a clean plain-text summary plus the visited URL, and attaches a screenshot of the final page right in the chat.

## How it works

- **Instant chat + on-demand browsing:** A lightweight Pydantic AI conversation layer answers greetings, image questions, and follow-ups immediately, and launches Browser Use (`browser-use==1.0.12`) only when a task needs a live browser.
- **Messaging-first replies:** Strips markdown links/headings on plain-text channels (iMessage, SMS) so native link previews work cleanly, preserves email reply threads via `parentMessageId`, sends a short progress update when opening a browser, and includes the final visited URL.
- **Zero-config local Chromium, optional Cloud stealth:** Runs headless Chromium inside the container by default. Set `BROWSER_USE_API_KEY` to switch to Browser Use Cloud stealth browsers instead.
- **No public URL required:** Connects outbound to Photon's Socket.IO event stream (`Photon-Version: 2026-07-01`), persists the stream cursor and conversation history under `/data`, and sends replies, typing indicators, read receipts, and screenshot attachments through `photonhq-api`.
- **Single-browser serialization:** Browser runs execute one at a time inside the container so Chromium stays within Railway memory limits.
- **Telemetry off by default:** `ANONYMIZED_TELEMETRY=false` is set in both the `Dockerfile` and entrypoint before `browser_use` is imported.

## Commands

- `/help` — Show example tasks and commands.
- `/cancel` — Stop an in-flight browser task immediately.
- `/reset` — Cancel any active task and clear conversation history for the chat.

## Access control and trust model

Browser Use 1.0 runs model-written Python against a real browser, so this template **fails closed**:

- **Shared iMessage line:** Photon automatically injects your paired number into `PHOTON_ALLOWED_USERS`, so you can text right away.
- **Dedicated line, WhatsApp Business, Telegram, SMS, or email:** Set `ALLOWED_SENDERS` to your E.164 phone number or email address before deployment. With both lists empty, the agent sends only a setup reminder, at most once per sender per hour. It never runs browser tasks or calls a model in this state. Once a list is set, unlisted senders receive no reply.
- Sender authorization runs before read receipts, attachment downloads, typing indicators, or browser execution. Only human-sent messages (`sentBy.kind === "human"`) are answered.
- Use `ALLOWED_DOMAINS` / `PROHIBITED_DOMAINS` to restrict which websites the browser may visit.
- Treat untrusted websites as potentially adversarial (prompt injection). Keep the container dedicated to this agent and scoped to a single Photon project key (`project:read`, `project:write`).

## Environment variables

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `PHOTON_PROJECT_ID` | Yes | — | Photon project ID (`pho_prj_…`). |
| `PHOTON_API_KEY` | Yes | — | Photon project API key (`project:read`, `project:write`). |
| `OPENROUTER_API_KEY` | Yes | — | [OpenRouter API key](https://openrouter.ai/settings/keys) (`sk-or-…`). |
| `PHOTON_API_URL` | No | `https://api.photon.codes` | Photon API origin (no `/v1`). |
| `PHOTON_ALLOWED_USERS` | No | — | Owner handles set by Photon on a shared line (CSV or JSON array). |
| `ALLOWED_SENDERS` | Unless Photon supplies a paired owner | — | Trusted phone numbers (E.164) or emails, comma-separated. |
| `OPENROUTER_MODEL` | No | `anthropic/claude-sonnet-4.5` | OpenRouter model ID supporting vision and tool calling. |
| `AGENT_INSTRUCTIONS` | No | — | Extra instructions appended to the system prompt (also reads `$DATA_DIR/instructions.md`). |
| `ALLOWED_DOMAINS` | No | — | Comma-separated domain allowlist passed to Browser Use (e.g. `*.github.com,example.com`). |
| `PROHIBITED_DOMAINS` | No | — | Comma-separated domain blocklist passed to Browser Use. |
| `BROWSER_USE_API_KEY` | No | — | Optional [Browser Use Cloud](https://cloud.browser-use.com/new-api-key) key for stealth cloud browsers. |
| `SEND_SCREENSHOTS` | No | `true` | Attach a screenshot of the final page to browser task replies. |
| `PERSIST_BROWSER_PROFILE` | No | `false` | Persist local Chromium profile under `$DATA_DIR/chrome-profile` across runs. |
| `PROGRESS_UPDATES` | No | `true` | Send a brief notice when opening the browser or waiting in queue. |
| `DATA_DIR` | No | `./data` (`/data` in Docker) | Stores the stream cursor, conversation history, setup reminder limits (hashed sender IDs and expiry times), and optional browser profile. |

## Extending this template

- **Customize behavior with zero code:** Set `AGENT_INSTRUCTIONS` (or mount `/data/instructions.md`) and `ALLOWED_DOMAINS` to turn this template into a focused workflow (price tracker, flight scout, docs checker, or internal portal helper).
- **Add custom tools:** Pass a `register_tools` callback to `build_chat_agent()` in `src/browser_use_photon/__main__.py`:

  ```python
  def register_custom_tools(agent):
      @agent.tool_plain
      async def save_note(title: str, body: str) -> str:
          """Save extracted results to your own backend or database."""
          ...
          return f"Saved {title}"


  chat_agent = build_chat_agent(config, register_tools=register_custom_tools)
  ```

## Run it yourself

You need Docker (recommended, bundles Chromium) or Python 3.11–3.13 + `uv` + local Chrome/Chromium, plus a Photon project with a connected channel and an OpenRouter API key.

### Option 1: Docker (recommended)

1. In this template's directory, create `.env` from `.env.example` and fill in your credentials (`PHOTON_PROJECT_ID`, `PHOTON_API_KEY`, `OPENROUTER_API_KEY`, and `ALLOWED_SENDERS` or `PHOTON_ALLOWED_USERS`):

   ```sh
   cp .env.example .env
   ```

2. Build the image and run it with a persistent volume for `/data`:

   ```sh
   docker build -t browser-use-photon .
   docker run --rm --name browser-use-photon --env-file .env -v browser-use-data:/data browser-use-photon
   ```

### Option 2: Local Python with `uv`

1. Copy `.env.example` to `.env` and fill in your values.
2. Install locked dependencies and start the agent (requires Chrome or Chromium installed locally, unless `BROWSER_USE_API_KEY` is set):

   ```sh
   uv sync --frozen --no-dev
   uv run python -m browser_use_photon
   ```

Keep a single running instance per Photon project so two workers do not answer the same message twice.
