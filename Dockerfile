FROM ghcr.io/astral-sh/uv:0.11-python3.13-trixie-slim AS build
WORKDIR /app
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev
# Models go into the image: containers start without downloading anything.
COPY app/__init__.py app/config.py app/models.py app/
COPY app/retrieval/__init__.py app/retrieval/encoders.py app/retrieval/
RUN .venv/bin/python -c "from app.config import Settings; from app.retrieval.encoders import Encoders; Encoders(Settings())"

FROM python:3.13-slim-trixie
WORKDIR /app
RUN useradd --create-home app && mkdir storage && chown app storage
COPY --from=build --chown=app /app/.venv .venv
COPY --from=build --chown=app /app/.cache .cache
COPY app app
COPY data data
USER app
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=40s \
  CMD ["python", "-c", "import urllib.request as r; r.urlopen('http://127.0.0.1:8000/api/health')"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
