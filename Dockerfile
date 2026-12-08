FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CABCAST_BASE_DIR=/app \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    PORT=8000

WORKDIR /app

# LightGBM requires OpenMP runtime (libgomp.so.1) on Debian slim images.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN python -m pip install --upgrade pip \
    && python -m pip install -r requirements.txt

COPY src ./src
COPY data/bronze/reference ./data/bronze/reference
COPY data/features ./data/features
COPY output/mlflow.db ./output/mlflow.db
COPY output/models ./output/models
COPY mlruns/1/models/m-5f5efa4ac501417998a1beebf5de7e0d ./mlruns/1/models/m-5f5efa4ac501417998a1beebf5de7e0d

RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8000\")}/health', timeout=3)"

CMD ["sh", "-c", "python -m uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
