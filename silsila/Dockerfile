# Silsila service image.
#
# Base is a CUDA runtime rather than a plain python image because the attack is
# GPU-bound: on CPU the combine attack takes minutes per clip instead of
# seconds. ffmpeg is a system package, not pip -- without it MP3, M4A and Opus
# uploads fail at decode, which is most of what real users will bring.
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3-pip ffmpeg libsndfile1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3.11 /usr/bin/python

WORKDIR /app

# Torch first, matched to the CUDA base, so the later resolve does not pull a
# CPU wheel over it.
RUN pip install --index-url https://download.pytorch.org/whl/cu124 \
        torch torchaudio

COPY silsila/requirements.txt /app/silsila/requirements.txt
RUN pip install -r /app/silsila/requirements.txt

COPY . /app

# Bake the speaker encoder into the image. Otherwise the first request of every
# fresh container waits on a HuggingFace download, and a cold deploy looks
# broken to whoever is watching.
RUN python -c "import compat; \
from speechbrain.inference.speaker import EncoderClassifier as E; \
E.from_hparams(source='speechbrain/spkrec-ecapa-voxceleb', savedir='/models/ecapa')" \
    || echo 'WARN: model prefetch failed; first request will download it'

EXPOSE 8000

# One worker on purpose: the GPU model is loaded per process, and the job queue
# is already single-consumer. More workers would multiply VRAM use and race for
# the same device.
CMD ["python", "-m", "uvicorn", "silsila.server:app", \
     "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
