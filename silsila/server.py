#!/usr/bin/env python3
"""Silsila - web service wrapping good-noise.

Foundational capability: upload audio, apply adversarial perturbation, and show
the two things a user must be able to verify for themselves --

  1. QUALITY IS UNCHANGED   - A/B the audio, compare waveforms, read SNR/PESQ/STOI
  2. THE AI SEES SOMEONE ELSE - speaker-embedding similarity flips from +1 to ~-0.97

Design notes that matter operationally:
  * The speaker encoder is loaded ONCE at startup. Cold start is ~4.8s on a
    5090; paying that per request would double the wall time of a short clip.
  * One job at a time (single worker thread), matching the beta spec. The queue
    is explicit so a second uploader gets an honest "position 2" instead of a
    silent stall.
  * Progress is real, not a fake timer: we hook the attack's tqdm loop so the
    UI reports actual PGD iterations completed.
  * Audio is written to a temp dir and evicted; the ledger keeps only hashes,
    parameters, and metrics - never the audio.

Run:
    pip install fastapi uvicorn python-multipart
    python silsila/server.py            # http://127.0.0.1:8000
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import io
import json
import os
import queue
import shutil
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import compat  # noqa: F401  applies dependency shims before speechbrain imports

import numpy as np
import soundfile as sf
import torch
import yaml
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_DURATION_S = 15 * 60
RETENTION_SECONDS = 48 * 3600
STATIC_DIR = Path(__file__).resolve().parent / "static"
WORK_DIR = Path(tempfile.gettempdir()) / "silsila_jobs"
LEDGER_PATH = ROOT / "experiments" / "silsila_ledger.jsonl"

app = FastAPI(title="Silsila", description="For the sake of good noise.")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

JOBS: Dict[str, Dict[str, Any]] = {}
JOB_QUEUE: "queue.Queue[str]" = queue.Queue()
STATE_LOCK = threading.Lock()
ENGINE: Dict[str, Any] = {"ready": False, "error": None}


# ----------------------------------------------------------------------------
# audio helpers
# ----------------------------------------------------------------------------

def load_audio_any(path: Path, target_sr: int) -> tuple[np.ndarray, int, dict]:
    """Load wav/flac/mp3 -> mono float32 at target_sr. Returns (audio, sr, source_info)."""
    info: dict = {}
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=False)
        info["decoder"] = "soundfile"
    except Exception:
        # MP3 and friends: librosa falls through to audioread/ffmpeg.
        import librosa

        data, sr = librosa.load(str(path), sr=None, mono=False)
        data = np.asarray(data, dtype=np.float32)
        if data.ndim > 1:
            data = data.T
        info["decoder"] = "librosa"

    info["source_sample_rate"] = int(sr)
    info["source_channels"] = int(data.ndim if data.ndim == 1 else data.shape[-1])
    if data.ndim > 1:
        data = data.mean(axis=-1)
    if sr != target_sr:
        import scipy.signal as ssig

        data = ssig.resample(data, int(len(data) * target_sr / sr)).astype(np.float32)
    peak = float(np.abs(data).max())
    if peak > 1e-6:
        data = data / peak
    return data.astype(np.float32), target_sr, info


def jsonable(value: Any) -> Any:
    """Make a value strict-JSON safe.

    Silence, DC offset and other degenerate inputs produce SNR = -inf or NaN.
    Starlette serialises with strict JSON, which rejects those, so a single
    pathological upload used to 500 the /api/jobs endpoint FOREVER for that job
    - the client could never learn what happened. Non-finite becomes null.
    """
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        return f if np.isfinite(f) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    return value


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def envelope(audio: np.ndarray, buckets: int = 900) -> list:
    """Min/max envelope for waveform drawing."""
    n = len(audio)
    if n == 0:
        return []
    step = max(1, n // buckets)
    trimmed = audio[: (n // step) * step].reshape(-1, step)
    return [[round(float(v), 4), round(float(w), 4)]
            for v, w in zip(trimmed.min(axis=1), trimmed.max(axis=1))]


def spectrogram_png(audio: np.ndarray, sr: int, title: str, cmap: str = "magma",
                    diff: bool = False) -> str:
    """Render a mel spectrogram to a base64 PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import librosa
    import librosa.display

    fig, ax = plt.subplots(figsize=(4.6, 2.5), dpi=110)
    if diff:
        S = librosa.amplitude_to_db(np.abs(librosa.stft(audio, n_fft=1024)), ref=np.max)
        img = ax.imshow(S, aspect="auto", origin="lower", cmap="viridis")
    else:
        M = librosa.feature.melspectrogram(y=audio, sr=sr, n_fft=1024, n_mels=96)
        S = librosa.power_to_db(M, ref=np.max)
        img = ax.imshow(S, aspect="auto", origin="lower", cmap=cmap, vmin=-80, vmax=0)
    ax.set_title(title, fontsize=9, color="#d8d2c4", pad=5)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#3a3630")
    fig.patch.set_facecolor("#14120f")
    fig.tight_layout(pad=0.4)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


# ----------------------------------------------------------------------------
# engine
# ----------------------------------------------------------------------------

def init_engine() -> None:
    """Load config + attack once. Called on startup in a background thread."""
    try:
        cfg = yaml.safe_load(open(ROOT / "config" / "default.yaml"))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        from attacks import ATTACK_REGISTRY
        from metrics.audio_metrics import compute_all_metrics

        attack = ATTACK_REGISTRY["combine"](cfg, device)
        # Warm the kernels so the first real job isn't penalised.
        attack.apply(torch.zeros(1, 16000, device=device) + 1e-4, 16000)

        ENGINE.update(
            cfg=cfg, device=device, attack=attack,
            compute_all_metrics=compute_all_metrics,
            sample_rate=cfg.get("audio", {}).get("sample_rate", 16000),
            attack_cfg=cfg.get("attacks", {}).get("combine", {}),
            gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            ready=True,
        )
        print(f"[silsila] engine ready on {device}")
    except Exception as exc:  # surfaced via /api/health
        ENGINE["error"] = f"{type(exc).__name__}: {exc}"
        print(f"[silsila] ENGINE INIT FAILED: {ENGINE['error']}")


class ProgressTqdm:
    """Stand-in for tqdm that reports real iteration counts into the job record."""

    def __init__(self, job_id: str):
        self.job_id = job_id

    def __call__(self, iterable=None, total=None, **kwargs):
        job_id = self.job_id
        seq = list(iterable) if iterable is not None else range(total or 0)
        n = len(seq) or 1

        def gen():
            for i, item in enumerate(seq):
                with STATE_LOCK:
                    job = JOBS.get(job_id)
                    if job:
                        # attack occupies 10%..85% of the visible progress bar
                        job["progress"] = 0.10 + 0.75 * (i / n)
                        job["step"] = i
                        job["total_steps"] = n
                yield item

        return gen()


def run_job(job_id: str) -> None:
    job = JOBS[job_id]
    jdir = WORK_DIR / job_id
    t_start = time.perf_counter()
    try:
        with STATE_LOCK:
            job.update(status="processing", progress=0.02, stage="loading audio")

        sr_target = ENGINE["sample_rate"]
        audio, sr, src = load_audio_any(Path(job["input_path"]), sr_target)
        duration = len(audio) / sr
        if duration > MAX_DURATION_S:
            raise ValueError(f"audio is {duration/60:.1f} min; limit is {MAX_DURATION_S/60:.0f} min")

        original_path = jdir / "original.wav"
        sf.write(str(original_path), audio, sr)

        with STATE_LOCK:
            job.update(progress=0.08, stage="weaving the thread",
                       duration_s=round(duration, 2), source=src)

        device = ENGINE["device"]
        waveform = torch.from_numpy(audio).unsqueeze(0).to(device)

        # Hook the attack's progress bar for honest reporting.
        import attacks.combine as combine_mod

        real_tqdm = combine_mod.tqdm
        combine_mod.tqdm = ProgressTqdm(job_id)
        try:
            protected = ENGINE["attack"].apply(waveform, sr)
        finally:
            combine_mod.tqdm = real_tqdm

        protected_np = protected.squeeze().detach().cpu().float().numpy()
        protected_path = jdir / "protected.wav"
        sf.write(str(protected_path), protected_np, sr)

        with STATE_LOCK:
            job.update(progress=0.88, stage="measuring disruption")

        metrics = ENGINE["compute_all_metrics"](
            waveform.cpu(), protected.cpu(), sr, device, ENGINE["cfg"]
        )
        metrics = jsonable(metrics)

        with STATE_LOCK:
            job.update(progress=0.94, stage="rendering comparison")

        m = min(len(audio), len(protected_np))
        perturbation = protected_np[:m] - audio[:m]
        analysis = {
            "waveform_original": envelope(audio),
            "waveform_protected": envelope(protected_np),
            "waveform_perturbation": envelope(perturbation),
            "perturbation_peak": round(float(np.abs(perturbation).max()), 5),
            "perturbation_rms": round(float(np.sqrt((perturbation ** 2).mean())), 5),
            "spec_original": spectrogram_png(audio, sr, "Original"),
            "spec_protected": spectrogram_png(protected_np, sr, "Protected"),
            "spec_perturbation": spectrogram_png(perturbation, sr, "The woven thread (perturbation only)", diff=True),
        }

        elapsed = time.perf_counter() - t_start
        receipt = {
            "job_id": job_id,
            "filename": job["filename"],
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "original_sha256": job["input_sha256"],
            "protected_sha256": sha256_file(protected_path),
            "duration_s": round(duration, 2),
            "sample_rate": sr,
            "source_sample_rate": src.get("source_sample_rate"),
            "source_channels": src.get("source_channels"),
            "attack": "combine",
            "attack_params": ENGINE["attack_cfg"],
            "metrics": metrics,
            "processing_seconds": round(elapsed, 2),
            "device": str(ENGINE["device"]),
            "gpu": ENGINE.get("gpu"),
            "engine_commit": job.get("engine_commit"),
            "audio_retention": "deleted after 48h; never retained long-term",
        }
        receipt = jsonable(receipt)
        analysis = jsonable(analysis)
        append_ledger(receipt)

        with STATE_LOCK:
            job.update(status="done", progress=1.0, stage="complete",
                       metrics=metrics, analysis=analysis, receipt=receipt,
                       finished_at=time.time())
    except Exception as exc:
        with STATE_LOCK:
            job.update(status="error", error=f"{type(exc).__name__}: {exc}",
                       progress=1.0, stage="failed", finished_at=time.time())


def worker_loop() -> None:
    while True:
        job_id = JOB_QUEUE.get()
        try:
            run_job(job_id)
        finally:
            JOB_QUEUE.task_done()


def append_ledger(receipt: dict) -> None:
    """Append one receipt as STRICT JSON.

    json.dumps happily emits `-Infinity` and `NaN`, which Python reads back but
    every other JSON parser rejects. The ledger is the proof-of-protection
    record and will be read by databases and other languages, so it must never
    contain a token they cannot parse. allow_nan=False converts a silent
    corruption into a loud failure; jsonable() has already removed the cause.
    """
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(jsonable(receipt), allow_nan=False)
    with open(LEDGER_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def evict_expired() -> None:
    """Delete audio older than the retention window; ledger records survive."""
    now = time.time()
    for job_id, job in list(JOBS.items()):
        if job.get("finished_at") and now - job["finished_at"] > RETENTION_SECONDS:
            shutil.rmtree(WORK_DIR / job_id, ignore_errors=True)
            JOBS.pop(job_id, None)


# ----------------------------------------------------------------------------
# api
# ----------------------------------------------------------------------------

@app.on_event("startup")
def _startup() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=init_engine, daemon=True).start()
    threading.Thread(target=worker_loop, daemon=True).start()


@app.get("/api/health")
def health():
    return {
        "ready": ENGINE.get("ready", False),
        "error": ENGINE.get("error"),
        "device": str(ENGINE.get("device", "?")),
        "gpu": ENGINE.get("gpu"),
        "queued": JOB_QUEUE.qsize(),
    }


@app.post("/api/protect")
async def protect(file: UploadFile = File(...)):
    if not ENGINE.get("ready"):
        raise HTTPException(503, ENGINE.get("error") or "engine still warming up")

    suffix = Path(file.filename or "upload.wav").suffix.lower()
    if suffix not in {".wav", ".mp3", ".flac", ".ogg", ".m4a"}:
        raise HTTPException(400, f"unsupported file type '{suffix}'")

    job_id = uuid.uuid4().hex[:12]
    jdir = WORK_DIR / job_id
    jdir.mkdir(parents=True, exist_ok=True)
    input_path = jdir / f"input{suffix}"

    size = 0
    with open(input_path, "wb") as out:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                out.close()
                shutil.rmtree(jdir, ignore_errors=True)
                raise HTTPException(413, "file exceeds 50 MB")
            out.write(chunk)

    try:
        from run import get_git_commit
        commit = get_git_commit()
    except Exception:
        commit = "unknown"

    with STATE_LOCK:
        JOBS[job_id] = {
            "id": job_id, "filename": file.filename, "status": "queued",
            "progress": 0.0, "stage": "queued", "input_path": str(input_path),
            "input_sha256": sha256_file(input_path), "bytes": size,
            "engine_commit": commit, "created_at": time.time(),
        }
    JOB_QUEUE.put(job_id)
    evict_expired()
    return {"job_id": job_id, "queue_position": JOB_QUEUE.qsize()}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    with STATE_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(404, "unknown or expired job")
        payload = {k: v for k, v in job.items()
                   if k not in {"analysis", "input_path"}}
    return JSONResponse(jsonable(payload))


@app.get("/api/jobs/{job_id}/analysis")
def job_analysis(job_id: str):
    with STATE_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(404, "unknown or expired job")
        if job["status"] != "done":
            raise HTTPException(409, "job not finished")
        return JSONResponse(jsonable({"analysis": job["analysis"],
                                      "metrics": job["metrics"],
                                      "receipt": job["receipt"]}))


@app.get("/api/jobs/{job_id}/audio/{which}")
def job_audio(job_id: str, which: str):
    if which not in {"original", "protected"}:
        raise HTTPException(400, "which must be original|protected")
    path = WORK_DIR / job_id / f"{which}.wav"
    if not path.exists():
        raise HTTPException(404, "audio expired or not ready")
    stem = Path(JOBS.get(job_id, {}).get("filename", "audio")).stem
    name = f"{stem}_protected.wav" if which == "protected" else f"{stem}_original.wav"
    return FileResponse(str(path), media_type="audio/wav", filename=name)


@app.get("/api/ledger")
def ledger(limit: int = 50):
    if not LEDGER_PATH.exists():
        return {"entries": []}
    lines = LEDGER_PATH.read_text(encoding="utf-8").strip().splitlines()
    entries = []
    for x in lines[-limit:]:
        try:
            entries.append(jsonable(json.loads(x)))
        except Exception:
            continue  # skip a legacy malformed line rather than 500 the endpoint
    return JSONResponse({"entries": entries[::-1]})


@app.get("/", response_class=HTMLResponse)
def index():
    page = STATIC_DIR / "index.html"
    if not page.exists():
        return HTMLResponse("<h1>Silsila</h1><p>UI not found.</p>", status_code=500)
    return HTMLResponse(page.read_text(encoding="utf-8"))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8000)))
