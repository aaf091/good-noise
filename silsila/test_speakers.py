#!/usr/bin/env python3
"""Does protection hold across DIFFERENT voices, or only the one we demoed?

A beta user is not our sample speaker. If the fixed open-source weights only
work on voices resembling the ones the defaults were tuned on, the product
fails silently for everyone else -- and it fails in the worst way, by handing
them a file that sounds protected and is not.

Runs every speaker/utterance in samples/ and reports the distribution. The
number that matters is the WORST case, not the mean.

Usage: python silsila/test_speakers.py
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import compat  # noqa: F401

import numpy as np
import scipy.signal as ssig
import soundfile as sf
import torch
import yaml

THRESH = 0.25


def main():
    cfg = yaml.safe_load(open(ROOT / "config" / "default.yaml"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sr_t = cfg.get("audio", {}).get("sample_rate", 16000)

    from attacks import ATTACK_REGISTRY
    from models.speaker_encoder import SpeakerEncoder
    from metrics.audio_metrics import compute_snr

    attack = ATTACK_REGISTRY["combine"](cfg, device)
    enc = SpeakerEncoder(device)
    cos = lambda a, b: float(torch.nn.functional.cosine_similarity(a, b, dim=-1).mean())

    files = sorted(ROOT.glob("samples/*/*.wav"))
    if not files:
        raise SystemExit("no samples found")

    print(f"{'speaker':>9} {'utt':>8} {'dur':>6} {'SNR dB':>8} {'sim':>8}  {'clone?':>7}")
    print("-" * 56)
    rows = []
    t0 = time.perf_counter()
    for f in files:
        audio, sr = sf.read(str(f), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != sr_t:
            audio = ssig.resample(audio, int(len(audio) * sr_t / sr)).astype(np.float32)
        p = float(np.abs(audio).max())
        if p > 1e-6:
            audio = audio / p

        wav = torch.from_numpy(audio).unsqueeze(0).to(device)
        prot = attack.apply(wav, sr_t)
        pnp = prot.squeeze().detach().cpu().numpy()

        sim = cos(enc.embed(wav), enc.embed(prot))
        snr = compute_snr(audio[:len(pnp)], pnp[:len(audio)])
        ok = sim < THRESH
        rows.append({"speaker": f.parent.name, "utt": f.stem,
                     "dur": len(audio) / sr_t, "snr": float(snr), "sim": sim, "ok": ok})
        print(f"{f.parent.name:>9} {f.stem:>8} {len(audio)/sr_t:>5.1f}s "
              f"{snr:>8.1f} {sim:>+8.3f}  {'FAILS' if ok else 'CLONES':>7}")

    sims = np.array([r["sim"] for r in rows])
    snrs = np.array([r["snr"] for r in rows])
    n_ok = sum(r["ok"] for r in rows)
    speakers = sorted({r["speaker"] for r in rows})

    print("-" * 56)
    print(f"{len(rows)} files across {len(speakers)} speakers "
          f"in {time.perf_counter()-t0:.0f}s")
    print(f"  speaker similarity  mean {sims.mean():+.3f}  "
          f"worst {sims.max():+.3f}  best {sims.min():+.3f}  sd {sims.std():.3f}")
    print(f"  SNR                 mean {snrs.mean():.1f} dB  worst {snrs.min():.1f} dB")
    print(f"  cloning defeated    {n_ok}/{len(rows)} files")

    print("\n  per speaker (worst case each):")
    for s in speakers:
        sub = [r for r in rows if r["speaker"] == s]
        worst = max(sub, key=lambda r: r["sim"])
        print(f"    {s:>7}: n={len(sub)}  worst sim {worst['sim']:+.3f}  "
              f"{'all protected' if all(r['ok'] for r in sub) else 'SOME FAILED'}")

    if n_ok < len(rows):
        print("\n  FAILURES:")
        for r in rows:
            if not r["ok"]:
                print(f"    {r['speaker']}/{r['utt']} sim={r['sim']:+.3f}")
    return 0 if n_ok == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
