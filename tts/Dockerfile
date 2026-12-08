FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TORCH_DISABLE_CUDA=1 \
    CUDA_VISIBLE_DEVICES="" \
    HF_HUB_OFFLINE=1 \
    MODEL_DIR=/models \
    VOICES_DIR=/voices \
    WEB_CONCURRENCY=8 \
    TORCH_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    git \
    build-essential \
    libjemalloc2 \
    && ln -s "/usr/lib/$(uname -m)-linux-gnu/libjemalloc.so.2" /usr/local/lib/libjemalloc.so.2 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# PyTorch CPU wheels first (largest layer, rarely changes)
RUN pip install --upgrade pip && \
    pip install torch==2.10.0 torchaudio==2.10.0 \
      --index-url https://download.pytorch.org/whl/cpu

COPY app/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY app/pocket-tts /app/pocket-tts
RUN pip install --no-cache-dir -e /app/pocket-tts

COPY app/main.py app/cache.py app/entrypoint.sh /app/

EXPOSE 8000

# Worker count, threads and load limits come from the environment (see .env.example).
CMD ["/app/entrypoint.sh"]