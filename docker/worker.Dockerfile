# syntax=docker/dockerfile:1
# Celery worker with torch and the models: the "worker" dependency group

FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PROJECT_ROOT=/app \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app
RUN useradd --create-home --uid 10001 appuser

# Runtime libraries for OpenCV and torch
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# CPU wheels by default; compose.gpu.yaml passes the CUDA index
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu

# Installed before the group so ultralytics does not resolve torch itself
RUN pip install pip==26.3 && pip install --index-url ${TORCH_INDEX} \
        torch==2.13.0 \
        torchvision==0.28.0

COPY pyproject.toml ./
RUN pip install --group worker

COPY settings.yaml ./
COPY src ./src

# Weights are mounted at run time; ultralytics writes to runs/ even when
# only predicting
RUN mkdir -p models runs && chown appuser:appuser models runs
USER appuser

# The pool's parent answers a ping while its child runs a job, so a missed ping
# means the worker lost the broker or hung. Holds for the advisor too, which runs
# this image with its own app: the ping goes to this container's node by name
HEALTHCHECK --interval=60s --timeout=30s --start-period=60s --retries=3 \
    CMD celery -A src.worker.celery_app inspect ping --destination "celery@$HOSTNAME" --timeout 10

# One pool child runs the jobs, so the parent can enforce jobs.time_limit and
# survive a child that dies
CMD ["celery", "-A", "src.worker.celery_app", "worker", "--loglevel=info", "--pool=prefork", "--concurrency=1"]
