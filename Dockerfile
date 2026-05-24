FROM python:3.11-slim

# System libs for OpenCV + MediaPipe on headless Linux
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies before copying source for better layer caching.
# We copy only pyproject.toml first, install with a stub src/, then overwrite.
COPY pyproject.toml .
RUN mkdir -p src/web/static && touch src/__init__.py
RUN pip install --no-cache-dir . \
    && pip uninstall -y opencv-python \
    && pip install --no-cache-dir opencv-python-headless

# Copy the actual source
COPY src/  src/
COPY config/ config/

# Persistent data dirs (override with volume mounts)
RUN mkdir -p models audio data/raw data/processed data/labeled

EXPOSE 8000

# Download MediaPipe model at build time so first connection is instant.
# model_complexity 1 = full model, good accuracy/speed balance.
RUN python -c "\
from src.pose.extractor import _ensure_model; \
from pathlib import Path; \
_ensure_model(1, Path('models'))"

CMD ["python", "-m", "src.main", "web", "--host", "0.0.0.0", "--port", "8000"]
