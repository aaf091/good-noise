# Silsila on Hugging Face Spaces (GPU).
#
# Adapted from silsila/Dockerfile for HF Spaces conventions:
#   * port 7860 (HF default)
#   * non-root user (HF runs containers as uid 1000)
#   * model cache at /models so the baked weights survive
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models \
    PORT=7860

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3-pip ffmpeg libsndfile1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3.11 /usr/bin/python

WORKDIR /app

RUN pip install --index-url https://download.pytorch.org/whl/cu124 \
        torch torchaudio

COPY silsila/requirements.txt /app/silsila/requirements.txt
RUN pip install -r /app/silsila/requirements.txt

COPY . /app

# Bake the speaker encoder so the first request does not wait on a download.
RUN mkdir -p /models && chmod 777 /models && \
    python -c "import compat; \
from speechbrain.inference.speaker import EncoderClassifier as E; \
E.from_hparams(source='speechbrain/spkrec-ecapa-voxceleb', savedir='/models/ecapa')" \
    || echo 'WARN: model prefetch failed; first request will download it'

# HF Spaces runs containers as uid 1000. The work dir and model cache must be
# writable, but the code itself does not need to be.
RUN useradd -m -u 1000 user && \
    chown -R user:user /models && \
    mkdir -p /tmp/silsila_jobs && chown user:user /tmp/silsila_jobs && \
    chown -R user:user /app/experiments
USER user

EXPOSE 7860

CMD ["python", "-m", "uvicorn", "silsila.server:app", \
     "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
