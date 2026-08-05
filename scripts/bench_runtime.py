#!/usr/bin/env python3
"""Measure protection runtime vs audio duration on a WARM model.

The service will hold the model in memory across requests, so cold-start import
and checkpoint load must be measured separately from per-file attack cost. This
produces the duration -> seconds curve that decides the queue design, the cost
per job, and how long the UI has to keep a user engaged.

Usage:
    python scripts/bench_runtime.py                 # default durations
    python scripts/bench_runtime.py 10 30 60 120    # custom durations (seconds)
"""

import sys
import time
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import compat  # noqa: F401  (applies dependency shims before speechbrain)

import numpy as np
import soundfile as sf
import torch
import yaml


def build_clip(seconds: float, sample_rate: int = 16000) -> torch.Tensor:
    """Concatenate real speech to the requested duration (loops if needed)."""
    paths = sorted(Path("samples").rglob("*.wav"))
    if not paths:
        raise SystemExit("no samples found under samples/")
    chunks, total = [], 0
    need = int(seconds * sample_rate)
    i = 0
    while total < need:
        wav, sr = sf.read(str(paths[i % len(paths)]), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        chunks.append(wav)
        total += len(wav)
        i += 1
    audio = np.concatenate(chunks)[:need]
    peak = np.abs(audio).max()
    if peak > 1e-6:
        audio = audio / peak
    return torch.from_numpy(audio).unsqueeze(0)


def main():
    durations = [float(a) for a in sys.argv[1:]] or [5, 15, 30, 60, 120]
    cfg = yaml.safe_load(open("config/default.yaml"))
    sr = cfg.get("audio", {}).get("sample_rate", 16000)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from attacks import ATTACK_REGISTRY

    print(f"device={device} | attack=combine | sample_rate={sr}")

    # --- cold start: constructing the attack loads ECAPA etc.
    t0 = time.perf_counter()
    attack = ATTACK_REGISTRY["combine"](cfg, device)
    warm_clip = build_clip(2.0, sr).to(device)
    attack.apply(warm_clip, sr)  # force lazy CUDA/kernel init
    cold_start = time.perf_counter() - t0
    print(f"cold start (model load + first-call warmup): {cold_start:.1f}s\n")

    print(f"{'duration_s':>10} {'attack_s':>10} {'x realtime':>11} {'sec/audio-min':>14}")
    rows = []
    for d in durations:
        clip = build_clip(d, sr).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        attack.apply(clip, sr)
        if device.type == "cuda":
            torch.cuda.synchronize()
        el = time.perf_counter() - t
        rows.append({"duration_s": d, "attack_s": round(el, 2),
                     "x_realtime": round(d / el, 2),
                     "sec_per_audio_min": round(el * 60 / d, 1)})
        print(f"{d:>10.0f} {el:>10.2f} {d/el:>11.2f} {el*60/d:>14.1f}")

    out = {"device": str(device),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "cold_start_s": round(cold_start, 2),
           "attack": "combine",
           "iterations": cfg.get("attacks", {}).get("combine", {}).get("iterations"),
           "rows": rows}
    Path("results").mkdir(exist_ok=True)
    Path("results/runtime_benchmark.json").write_text(json.dumps(out, indent=2))
    print("\nwrote results/runtime_benchmark.json")

    if len(rows) >= 2:
        a, b = rows[0], rows[-1]
        slope = (b["attack_s"] - a["attack_s"]) / (b["duration_s"] - a["duration_s"])
        print(f"marginal cost: ~{slope:.2f}s of compute per second of audio")
        for mins in (3, 10):
            print(f"  projected {mins}-minute upload: "
                  f"~{(a['attack_s'] + slope * (mins*60 - a['duration_s']))/60:.1f} min")


if __name__ == "__main__":
    main()
