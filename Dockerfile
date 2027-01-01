
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/tmp \
    TMPDIR=/tmp \
    XDG_CACHE_HOME=/tmp/.cache \
    APP_ENV=production \
    MODEL_URI=models:/FinTech-Fraud-Xgboost-Candidate/1 \
    MODEL_VERSION=1 \
    PREDICTION_THRESHOLD=0.5 \
    INFERENCE_THREADS=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --gid 10001 mlservice \
    && useradd --uid 10001 \
       --gid 10001 \
       --home-dir /tmp \
       --no-create-home \
       --shell /usr/sbin/nologin \
       mlservice

COPY requirements.lock .

RUN python -m pip install --no-cache-dir --only-binary=:all: --require-hashes -r requirements.lock \
    && python -m pip check

COPY app/ ./app/
COPY scripts/ ./scripts/

USER 10001:10001

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
