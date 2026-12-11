# The benchmark: serve, scoring, and the fetch that installs a week.
FROM ghcr.io/astral-sh/uv:0.13.5-python3.13-trixie-slim

# Blender's shared libraries; gcc and libc6-dev build quickjs, which has no
# cp313 wheel.
RUN apt-get update -qq \
    && apt-get install -y -qq --no-install-recommends \
        libx11-6 libxi6 libxxf86vm1 libxfixes3 libxrender1 libxkbcommon0 libsm6 libice6 \
        libxext6 libxrandr2 libxinerama1 libxcursor1 libgl1 libegl1 libgomp1 libdbus-1-3 \
        gcc libc6-dev ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --group ui --no-install-project
COPY . .
RUN uv sync --frozen --group ui

ENV PATH=/app/.venv/bin:$PATH \
    LUDIUS_SCRATCH=/data/scratch \
    LUDIUS_RENDER_DEVICE=CPU
