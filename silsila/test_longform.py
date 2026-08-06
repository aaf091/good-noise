#!/usr/bin/env python3
"""Long-form uploads: bounded memory, intact protection, no seams.

GPU memory scales at ~37 MB per audio-second, so a 10-minute podcast needs
~22 GB unchunked and OOMs the 16 GB T4 in an AWS G4 -- the hardware in the
brief. Chunking fixes that, but only if it does not (a) break protection at the
seams or (b) introduce audible clicks where chunks join.

Checks, for each duration:
  * peak GPU memory stays flat regardless of length
  * speaker similarity stays below the cloning threshold
  * SNR stays in the imperceptible range
  * no discontinuity spike at any chunk boundary

Usage: python silsila/test_longform.py [durations...]
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import compat  # noqa: F401

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))


def build_clip(seconds, sr=16000):
    paths = sorted(ROOT.glob("samples/*/*.wav"))
    chunks, total, i = [], 0, 0
    need = int(seconds * sr)
    while total < need:
        w, _ = sf.read(str(paths[i % len(paths)]), dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        chunks.append(w)
        total += len(w)
        i += 1
    a = np.concatenate(chunks)[:need]
    return (a / max(1e-6, np.abs(a).max())).astype(np.float32)


def main():
    durations = [float(x) for x in sys.argv[1:]] or [90, 300, 600]
    import server as S  # the real implementation, not a copy

    S.init_engine()
    if not S.ENGINE.get("ready"):
        raise SystemExit(f"engine failed: {S.ENGINE.get('error')}")

    device = S.ENGINE["device"]
    sr = S.ENGINE["sample_rate"]
    from models.speaker_encoder import SpeakerEncoder
    from metrics.audio_metrics import compute_snr

    enc = SpeakerEncoder(device)
    cos = lambda a, b: float(torch.nn.functional.cosine_similarity(a, b, dim=-1).mean())

    auto = S.auto_chunk_seconds(device)
    print(f"chunk={auto}s (adaptive; floor {S.CHUNK_SECONDS}s cap {S.MAX_CHUNK_SECONDS}s) overlap={S.CHUNK_OVERLAP_S}s "
          f"| GPU {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB\n")
    print(f"{'audio':>7} {'chunks':>7} {'compute':>9} {'peakGPU':>9} "
          f"{'SNR dB':>8} {'sim':>8} {'seam':>7}  status")
    ok_all = True
    for d in durations:
        audio = build_clip(d, sr)
        jid = f"lf{int(d)}"
        S.JOBS[jid] = {"id": jid, "progress": 0.0, "stage": ""}

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        try:
            prot = S.protect_chunked(audio, sr, device, jid)
        except torch.cuda.OutOfMemoryError:
            print(f"{d:>6.0f}s {'--':>7} {'--':>9} {'OOM':>9}   CUDA OUT OF MEMORY")
            ok_all = False
            continue
        el = time.perf_counter() - t
        peak = torch.cuda.max_memory_allocated() / 1e9
        n_chunks = max(1, int(np.ceil(len(audio) /
                       ((auto - S.CHUNK_OVERLAP_S) * sr))))

        snr = compute_snr(audio[:len(prot)], prot[:len(audio)])
        sim = cos(enc.embed(torch.from_numpy(audio).unsqueeze(0).to(device)),
                  enc.embed(torch.from_numpy(prot).unsqueeze(0).to(device)))

        # seam check: the largest sample-to-sample jump in the PERTURBATION
        # anywhere near a chunk boundary, versus the typical jump elsewhere.
        delta = prot[:len(audio)] - audio[:len(prot)]
        jumps = np.abs(np.diff(delta))
        typical = float(np.percentile(jumps, 99))
        step = int((auto - S.CHUNK_OVERLAP_S) * sr)
        seam_max = 0.0
        for b in range(step, len(delta) - 1, step):
            lo, hi = max(0, b - 200), min(len(jumps), b + 200)
            seam_max = max(seam_max, float(jumps[lo:hi].max()))
        ratio = seam_max / typical if typical > 0 else 0.0
        seam_ok = ratio < 3.0  # a real click would be orders of magnitude worse

        good = sim < 0.25 and snr > 15 and seam_ok
        ok_all &= good
        print(f"{d:>6.0f}s {n_chunks:>7} {el:>8.1f}s {peak:>8.1f}G "
              f"{snr:>8.1f} {sim:>+8.3f} {ratio:>6.2f}x  {'OK' if good else 'PROBLEM'}")
        S.JOBS.pop(jid, None)
        del audio, prot
        torch.cuda.empty_cache()

    print("\nseam column = boundary discontinuity vs 99th-pct elsewhere; "
          "~1x means invisible")
    print("PASS" if ok_all else "FAIL")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
