# The example control system. A participant may run their own in its place.
FROM ghcr.io/astral-sh/uv:0.13.5-python3.13-trixie-slim

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project
COPY . .
RUN uv sync --frozen

ENV PATH=/app/.venv/bin:$PATH
# The memory embedder, in the image so a run needs no download.
ENV FASTEMBED_CACHE_PATH=/opt/fastembed
RUN python -c "from fastembed import TextEmbedding; from ludius_agent.memory import EMBEDDER; TextEmbedding(EMBEDDER['model'])"
