FROM python:3.12-slim

ENV UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml README.md ./
COPY src ./src
COPY data ./data
COPY app ./app

RUN uv sync --frozen --no-dev --extra ui || uv sync --no-dev --extra ui

COPY artifacts ./artifacts

EXPOSE 8000 8501

CMD ["uv", "run", "--no-sync", "usedcar-api"]
