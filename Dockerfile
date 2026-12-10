# Multi-stage: wheels are built once, the runtime image carries no toolchain.
FROM python:3.12-slim AS builder

WORKDIR /build
COPY requirements.txt .
RUN pip wheel --no-cache-dir --wheel-dir /wheels -r requirements.txt


FROM python:3.12-slim

# Run as a non-root user. The app only ever reads its data directory, so
# there is no reason for the process to be able to write anywhere else.
RUN useradd --create-home --uid 10001 appuser

WORKDIR /app
COPY --from=builder /wheels /wheels
COPY requirements.txt .
RUN pip install --no-cache-dir --no-index --find-links=/wheels -r requirements.txt \
    && rm -rf /wheels

COPY src/ ./src/
COPY evals/ ./evals/
COPY scripts/ ./scripts/

# Seed the fixture corpus at build time so the image runs with no setup.
# Replace with the real NPPES extract by mounting a volume over /app/data.
RUN mkdir -p data && python scripts/seed_db.py && chown -R appuser:appuser /app

USER appuser

ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    DB_PATH=/app/data/providers.db

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health', timeout=2).status==200 else 1)"

CMD ["uvicorn", "care_navigator.api:app", "--host", "0.0.0.0", "--port", "8000"]
