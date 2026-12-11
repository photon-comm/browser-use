# Browser Use on Photon (iMessage, WhatsApp Business, Telegram, SMS, and email).
# Both base images are pinned by multi-arch manifest digest for reproducible builds.
FROM ghcr.io/astral-sh/uv:0.13.12@sha256:9a080616fc96583cc7014041433121eec66b0e00d255a25b4d9ba81397716fbb AS uv

FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

COPY --from=uv /uv /uvx /usr/local/bin/

RUN apt-get update -qq \
  && apt-get install -y --no-install-recommends \
    ca-certificates \
    chromium \
    fonts-dejavu-core \
    fonts-freefont-ttf \
    fonts-liberation \
    fonts-noto-core \
  && rm -rf /var/lib/apt/lists/* \
  && ln -s /usr/bin/chromium /usr/bin/chromium-browser

RUN groupadd --gid 1000 app \
  && useradd --uid 1000 --gid 1000 --create-home --shell /usr/sbin/nologin app

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    IN_DOCKER=True \
    ANONYMIZED_TELEMETRY=false \
    DATA_DIR=/data \
    PATH="/app/.venv/bin:$PATH"

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY README.md LICENSE ./
COPY src ./src
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN uv sync --frozen --no-dev --no-editable \
  && chmod 0755 /usr/local/bin/entrypoint.sh \
  && install -d -m 0755 -o app -g app /data

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["python", "-m", "browser_use_photon"]
