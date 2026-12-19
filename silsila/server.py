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
import subprocess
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
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

MAX_UPLOAD_BYTES = 200 * 1024 * 1024
MAX_DURATION_S = 60 * 60
RETENTION_SECONDS = 48 * 3600
# GPU memory is ~37 MB per audio-second, so long uploads must be chunked or a
# 10-minute podcast OOMs a 16 GB T4. 60s chunks cap peak use near 2.5 GB.
CHUNK_SECONDS = 60          # floor: safe on small cards
MAX_CHUNK_SECONDS = 420     # ceiling: beyond this the win flattens
MB_PER_AUDIO_SECOND = 37    # measured on the combine attack
CHUNK_OVERLAP_S = 0.5
STATIC_DIR = Path(__file__).resolve().parent / "static"
SAMPLE_DIR = ROOT / "samples"
WORK_DIR = Path(tempfile.gettempdir()) / "silsila_jobs"
LEDGER_PATH = ROOT / "experiments" / "silsila_ledger.jsonl"

MODE_PRESETS = {
    "vocals": {
        "weights": {},
        "params": {},
    },
    "full_mix": {
        "weights": {"w_emb": 2.5, "w_mel": 0.3, "w_kl": 0.0, "w_psy": 1.5},
        "params": {"eps": 0.010},
    },
    "instrumental": {
        "weights": {"w_emb": 1.0, "w_mel": 0.0, "w_kl": 0.0, "w_psy": 2.5},
        "params": {"eps": 0.006, "alpha": 0.0006, "iterations": 100},
    },
}
VALID_MODES = set(MODE_PRESETS.keys())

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


def wav_to_mp3(wav_path: Path, mp3_path: Path, bitrate: str = "192k") -> bool:
    """Convert a WAV file to MP3 for streaming playback. Returns True on success."""
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(wav_path), "-codec:a", "libmp3lame",
             "-b:a", bitrate, str(mp3_path)],
            capture_output=True, check=True, timeout=120,
        )
        return True
    except Exception as exc:
        print(f"[silsila] mp3 encode failed: {exc}")
        return False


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

def friendly_error(exc: Exception) -> str:
    """Translate an internal exception into something an artist can act on.

    The raw text leaks straight to the UI, and 'NoBackendError:' tells a user
    with a corrupt upload precisely nothing. Anything unrecognised keeps its
    class name so the failure is still diagnosable from the logs.
    """
    name = type(exc).__name__
    msg = str(exc)
    if name in {"NoBackendError", "LibsndfileError", "SoundFileError"} or \
            "format not recognised" in msg.lower():
        return ("Could not read this file. It may be corrupt, empty, or not "
                "actually the audio format its name suggests.")
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return ("This recording is too large to process right now. Try a "
                "shorter clip, or retry in a few minutes.")
    if isinstance(exc, ValueError) and "limit is" in msg:
        return msg  # already written for humans (duration cap)
    if "sample" in msg.lower() and "0" in msg:
        return "This file appears to contain no audio."
    return f"{name}: {msg}" if msg else name


def auto_chunk_seconds(device) -> int:
    """Size chunks to the GPU actually present.

    Memory cost is ~37 MB per audio-second (measured). A fixed 60s chunk is safe
    everywhere but leaves big cards idle: 60s does not saturate a 25 GB device,
    and throughput measured ~3x worse than processing the file whole. Sizing the
    chunk to ~55% of free memory keeps the OOM guarantee on a 16 GB T4 while
    letting a larger card use bigger, far more efficient chunks.
    """
    if device.type != "cuda":
        return CHUNK_SECONDS
    try:
        # Release the caching allocator's pool ONCE before measuring. Blocks
        # cached from earlier jobs are reusable but count as "not free", so
        # without this the reported headroom shrinks over the server's life and
        # chunks get needlessly small. Once per job is cheap; once per chunk was
        # the 3.7x regression.
        torch.cuda.empty_cache()
        free, _total = torch.cuda.mem_get_info()
        budget_mb = (free / 1e6) * 0.55
        secs = int(budget_mb / MB_PER_AUDIO_SECOND)
        return max(CHUNK_SECONDS, min(secs, MAX_CHUNK_SECONDS))
    except Exception:
        return CHUNK_SECONDS


def protect_chunked(audio: np.ndarray, sr: int, device, job_id: str,
                    chunk_s: int = None,
                    overlap_s: float = CHUNK_OVERLAP_S,
                    mode: str = "vocals") -> np.ndarray:
    """Apply the attack in bounded-memory chunks.

    GPU memory scales linearly with duration at ~37 MB per audio-second
    (measured: 60s->2.3GB, 180s->6.7GB, 300s->11.1GB). A 10-minute podcast --
    the exact use case in the brief -- needs ~22GB, which OOMs the 16GB T4 in an
    AWS G4. Chunking caps peak memory at roughly one chunk's worth no matter how
    long the upload is.

    Chunks are processed with overlap and the PERTURBATION is crossfaded across
    the seam. Crossfading the perturbation rather than the audio means the
    underlying signal is never altered by the seam, so there is nothing to click.
    """
    if chunk_s is None:
        chunk_s = auto_chunk_seconds(device)
    n = len(audio)
    chunk = int(chunk_s * sr)
    preset = MODE_PRESETS.get(mode, MODE_PRESETS["vocals"])
    if n <= chunk:
        wav = torch.from_numpy(audio).unsqueeze(0).to(device)
        out = ENGINE["attack"].apply(
            wav, sr, weights=preset["weights"] or None, params=preset["params"] or None,
        ).squeeze().detach().cpu().float().numpy()
        del wav
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return out[:n]

    ov = int(overlap_s * sr)
    step = chunk - ov
    starts = list(range(0, n, step))
    starts = [s for s in starts if s < n]
    perturbation = np.zeros(n, dtype=np.float32)
    weight = np.zeros(n, dtype=np.float32)

    for idx, s in enumerate(starts):
        e = min(s + chunk, n)
        seg = audio[s:e]
        if len(seg) < sr // 4:  # a scrap shorter than 0.25s: carry the tail weighting
            continue
        wav = torch.from_numpy(seg).unsqueeze(0).to(device)
        prot = ENGINE["attack"].apply(
            wav, sr, weights=preset["weights"] or None, params=preset["params"] or None,
        ).squeeze().detach().cpu().float().numpy()
        prot = prot[:len(seg)]
        delta = prot - seg

        w = np.ones(len(seg), dtype=np.float32)
        if ov > 0:
            ramp = min(ov, len(seg) // 2)
            if ramp > 0:
                if idx > 0:
                    w[:ramp] = np.linspace(0.0, 1.0, ramp, dtype=np.float32)
                if e < n:
                    w[-ramp:] = np.linspace(1.0, 0.0, ramp, dtype=np.float32)
        perturbation[s:e] += delta * w
        weight[s:e] += w

        del wav, prot
        # NOTE: no empty_cache() here. Calling it per chunk forces a device
        # sync and throws away the caching allocator's pool, so every chunk
        # re-allocates from scratch -- measured 3.7x slower end to end. The
        # allocator reuses the same blocks across chunks by design, and peak
        # memory is already bounded by the chunk size.
        with STATE_LOCK:
            job = JOBS.get(job_id)
            if job:
                job["progress"] = 0.10 + 0.75 * ((idx + 1) / len(starts))
                job["stage"] = f"weaving the thread ({idx+1}/{len(starts)})"

    weight[weight < 1e-6] = 1.0
    return (audio + perturbation / weight).astype(np.float32)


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

        # Hook the attack's progress bar for honest reporting. For chunked runs
        # the chunk loop reports progress itself, so the hook only drives the
        # single-chunk case.
        import attacks.combine as combine_mod

        real_tqdm = combine_mod.tqdm
        if len(audio) <= CHUNK_SECONDS * sr:
            combine_mod.tqdm = ProgressTqdm(job_id)
        try:
            protected_np = protect_chunked(audio, sr, device, job_id, mode=job.get("mode", "vocals"))
        finally:
            combine_mod.tqdm = real_tqdm

        protected = torch.from_numpy(protected_np).unsqueeze(0)
        protected_path = jdir / "protected.wav"
        sf.write(str(protected_path), protected_np, sr)

        with STATE_LOCK:
            job.update(progress=0.86, stage="encoding for playback")
        wav_to_mp3(original_path, jdir / "original.mp3")
        wav_to_mp3(protected_path, jdir / "protected.mp3")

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
        persist_job(JOBS[job_id])
    except Exception as exc:
        with STATE_LOCK:
            job.update(status="error", error=friendly_error(exc),
                       error_detail=f"{type(exc).__name__}: {exc}",
                       progress=1.0, stage="failed", finished_at=time.time())
        persist_job(JOBS[job_id])


def worker_loop() -> None:
    while True:
        job_id = JOB_QUEUE.get()
        try:
            run_job(job_id)
        finally:
            JOB_QUEUE.task_done()


def persist_job(job: dict) -> None:
    """Write a finished job's record beside its audio.

    JOBS is in-memory, so before this a restart made every completed job return
    404 even though its audio was still sitting on disk inside the retention
    window -- the user's download link and receipt died with the process, for no
    reason. One small JSON file next to the audio makes the job survive a deploy.
    """
    try:
        jdir = WORK_DIR / job["id"]
        jdir.mkdir(parents=True, exist_ok=True)
        keep = {k: v for k, v in job.items() if k not in {"input_path"}}
        (jdir / "job.json").write_text(
            json.dumps(jsonable(keep), allow_nan=False), encoding="utf-8")
    except Exception as exc:
        print(f"[silsila] could not persist job {job.get('id')}: {exc}")


def restore_jobs() -> None:
    """Rehydrate finished jobs from disk on startup."""
    if not WORK_DIR.exists():
        return
    restored = 0
    for d in WORK_DIR.iterdir():
        f = d / "job.json"
        if not f.is_file():
            continue
        try:
            job = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        # Anything unfinished when the process died cannot be resumed; mark it
        # honestly rather than leaving the client polling a job that is gone.
        if job.get("status") not in ("done", "error"):
            job["status"] = "error"
            job["error"] = "server restarted while this job was running"
            job.setdefault("finished_at", time.time())
        with STATE_LOCK:
            JOBS[job["id"]] = job
        restored += 1
    if restored:
        print(f"[silsila] restored {restored} job(s) from disk")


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
    """Delete audio older than the retention window; ledger records survive.

    Sweeps the WORK_DIR itself, not just the in-memory job table, so audio left
    behind by a previous process (crash, restart, deploy) is still cleaned up.
    Without that, a restart orphans files that nothing will ever delete and the
    48-hour promise quietly becomes false.
    """
    now = time.time()
    for job_id, job in list(JOBS.items()):
        if job.get("finished_at") and now - job["finished_at"] > RETENTION_SECONDS:
            shutil.rmtree(WORK_DIR / job_id, ignore_errors=True)
            JOBS.pop(job_id, None)

    if not WORK_DIR.exists():
        return
    for d in WORK_DIR.iterdir():
        if not d.is_dir():
            continue
        try:
            age = now - d.stat().st_mtime
        except OSError:
            continue
        if age > RETENTION_SECONDS:
            shutil.rmtree(d, ignore_errors=True)
            JOBS.pop(d.name, None)


def retention_loop() -> None:
    """Run the sweep on a timer.

    Eviction used to fire only on upload, so a quiet weekend meant audio sat on
    disk well past the retention window while the UI kept promising otherwise.
    A privacy guarantee that depends on traffic is not a guarantee.
    """
    while True:
        try:
            evict_expired()
        except Exception as exc:
            print(f"[silsila] retention sweep failed: {exc}")
        time.sleep(600)


# ----------------------------------------------------------------------------
# api
# ----------------------------------------------------------------------------

_BOOT_LOCK = threading.Lock()
_BOOTED = False


def start_background() -> None:
    """Start the engine load and the worker threads, exactly once per process.

    The model loads in a background thread so the HTTP server answers at once:
    /api/health reports "warming up" and /api/protect returns 503 until ready.
    Both the FastAPI startup hook and the Modal entry point call this, so it
    must be idempotent -- a second worker_loop would run two jobs on the GPU
    at once and break the memory-based chunk sizing.
    """
    global _BOOTED
    with _BOOT_LOCK:
        if _BOOTED:
            return
        _BOOTED = True
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    restore_jobs()
    threading.Thread(target=init_engine, daemon=True).start()
    threading.Thread(target=worker_loop, daemon=True).start()
    threading.Thread(target=retention_loop, daemon=True).start()


@app.on_event("startup")
def _startup() -> None:
    start_background()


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
async def protect(file: UploadFile = File(...), mode: str = Form("vocals")):
    if not ENGINE.get("ready"):
        raise HTTPException(503, ENGINE.get("error") or "engine still warming up")
    if mode not in VALID_MODES:
        raise HTTPException(400, f"mode must be one of {sorted(VALID_MODES)}")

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
                raise HTTPException(413, "file exceeds 200 MB")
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
            "mode": mode, "engine_commit": commit, "created_at": time.time(),
        }
    JOB_QUEUE.put(job_id)
    evict_expired()
    return {"job_id": job_id, "queue_position": JOB_QUEUE.qsize()}


@app.post("/api/protect-sample")
async def protect_sample(mode: str = "vocals"):
    """Process a bundled sample voice clip — zero-friction test drive."""
    if not ENGINE.get("ready"):
        raise HTTPException(503, ENGINE.get("error") or "engine still warming up")
    if mode not in VALID_MODES:
        raise HTTPException(400, f"mode must be one of {sorted(VALID_MODES)}")

    sample = None
    if SAMPLE_DIR.exists():
        for d in sorted(SAMPLE_DIR.iterdir()):
            candidate = d / "utte00.wav"
            if candidate.is_file():
                sample = candidate
                break
    if sample is None:
        raise HTTPException(404, "no sample audio available on this deployment")

    job_id = uuid.uuid4().hex[:12]
    jdir = WORK_DIR / job_id
    jdir.mkdir(parents=True, exist_ok=True)
    input_path = jdir / "input.wav"
    shutil.copy2(str(sample), str(input_path))

    try:
        from run import get_git_commit
        commit = get_git_commit()
    except Exception:
        commit = "unknown"

    with STATE_LOCK:
        JOBS[job_id] = {
            "id": job_id, "filename": "sample_voice.wav", "status": "queued",
            "progress": 0.0, "stage": "queued", "input_path": str(input_path),
            "input_sha256": sha256_file(input_path), "bytes": input_path.stat().st_size,
            "mode": mode, "engine_commit": commit, "created_at": time.time(),
        }
    JOB_QUEUE.put(job_id)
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
def job_audio(job_id: str, which: str, format: str = "wav"):
    if which not in {"original", "protected"}:
        raise HTTPException(400, "which must be original|protected")
    if format not in {"wav", "mp3"}:
        raise HTTPException(400, "format must be wav|mp3")
    path = WORK_DIR / job_id / f"{which}.{format}"
    if not path.exists():
        path = WORK_DIR / job_id / f"{which}.wav"
        format = "wav"
    if not path.exists():
        raise HTTPException(404, "audio expired or not ready")
    media = "audio/mpeg" if format == "mp3" else "audio/wav"
    stem = Path(JOBS.get(job_id, {}).get("filename", "audio")).stem
    suffix = "protected" if which == "protected" else "original"
    name = f"{stem}_{suffix}.{format}"
    return FileResponse(str(path), media_type=media, filename=name)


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


@app.get("/config.js")
def frontend_config():
    """Serve the frontend's API-base config so the same-origin page loads it too."""
    path = STATIC_DIR / "config.js"
    if not path.exists():
        raise HTTPException(404, "config.js not found")
    return FileResponse(str(path), media_type="application/javascript")


@app.get("/", response_class=HTMLResponse)
def index():
    page = STATIC_DIR / "index.html"
    if not page.exists():
        return HTMLResponse("<h1>Silsila</h1><p>UI not found.</p>", status_code=500)
    return HTMLResponse(page.read_text(encoding="utf-8"))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8000)))
