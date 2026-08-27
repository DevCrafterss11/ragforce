FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    RAGFORGE_DB=/app/data/ragforge_official_500.db \
    RAGFORGE_UPLOAD_DIR=/app/data/uploads \
    RAGFORGE_MODEL_CACHE=/app/data/models

WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m pip install --no-cache-dir '.[documents,retrieval,media]'

EXPOSE 8090
HEALTHCHECK --interval=30s --timeout=3s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8090/ready', timeout=2).read()"]
CMD ["python", "-m", "uvicorn", "ragforge.api:app", "--host", "0.0.0.0", "--port", "8090"]
