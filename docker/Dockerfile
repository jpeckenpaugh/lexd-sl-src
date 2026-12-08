FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-dev

COPY config ./config
COPY *.ipynb ./

CMD ["uv", "run", "python", "-c", "print('lexd-sl-src container ready')"]
