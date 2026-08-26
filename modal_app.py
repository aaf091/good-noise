"""Deploy Silsila on Modal with a T4 GPU.

Usage:
    modal deploy modal_app.py          # persistent deployment (gets a URL)
    modal serve modal_app.py           # ephemeral dev server (hot-reload)
"""

import modal

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04",
        add_python="3.11",
    )
    .apt_install("ffmpeg", "libsndfile1", "clang", "python3.11-dev")
    .pip_install(
        "torch", "torchaudio",
        index_url="https://download.pytorch.org/whl/cu124",
    )
    .pip_install(
        "speechbrain>=1.0.0",
        "transformers>=4.40.0",
        "openai-whisper>=20231117",
        "librosa>=0.10.0",
        "soundfile>=0.12.1",
        "numpy>=1.24.0",
        "scipy>=1.11.0",
        "pesq>=0.0.4",
        "pystoi>=0.3.3",
        "fastapi>=0.110.0",
        "uvicorn[standard]>=0.29.0",
        "python-multipart>=0.0.9",
        "pyyaml>=6.0",
        "matplotlib>=3.8.0",
        "tqdm>=4.66.0",
    )
    .add_local_dir(".", "/app", copy=True, ignore=[
        ".git", "__pycache__", "samples", "outputs",
        "pretrained_models", ".venv", "venv", ".claude",
    ])
    .run_commands(
        "cd /app && python -c \""
        "import compat; "
        "from speechbrain.inference.speaker import EncoderClassifier as E; "
        "E.from_hparams(source='speechbrain/spkrec-ecapa-voxceleb', "
        "savedir='/root/.cache/good-noise/ecapa-tdnn')\" "
        "|| echo 'WARN: model prefetch failed'",
    )
)

app = modal.App("silsila", image=image)


@app.function(
    gpu="T4",
    timeout=3600,
    scaledown_window=300,
)
@modal.concurrent(max_inputs=15)
@modal.asgi_app()
def serve():
    import sys
    sys.path.insert(0, "/app")

    import compat  # noqa: F401
    from silsila.server import app as fastapi_app, init_engine, worker_loop, \
        retention_loop, restore_jobs, WORK_DIR
    import threading

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    init_engine()
    threading.Thread(target=worker_loop, daemon=True).start()
    threading.Thread(target=retention_loop, daemon=True).start()
    restore_jobs()

    return fastapi_app
