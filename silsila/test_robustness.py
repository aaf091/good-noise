#!/usr/bin/env python3
"""Does the protection SURVIVE the real world?

An artist protects a file and uploads it somewhere. That platform re-encodes to
MP3, maybe resamples, maybe normalises. A scraper then pulls the re-encoded file
and trains on it. If the perturbation dies in transit, the product does not work
outside a demo -- so this is the single most product-critical test there is.

For each transform we re-measure speaker similarity on the SURVIVING audio with
a fresh encoder. Below 0.25 = cloning still fails = protection survived.

Usage:  python silsila/test_robustness.py [sample.wav]
"""

import subprocess
import sys
import tempfile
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


def prep(x: np.ndarray, sr: int, device) -> torch.Tensor:
    if x.ndim > 1:
        x = x.mean(axis=-1)
    if sr != 16000:
        x = ssig.resample(x, int(len(x) * 16000 / sr)).astype(np.float32)
    p = float(np.abs(x).max())
    if p > 1e-6:
        x = x / p
    return torch.from_numpy(x.astype(np.float32)).unsqueeze(0).to(device)


def ff(args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error"] + args, check=True)


def read_any(path):
    """soundfile cannot open m4a/opus containers; fall back like the server does."""
    try:
        return sf.read(str(path), dtype="float32")
    except Exception:
        import librosa

        y, s = librosa.load(str(path), sr=None, mono=True)
        return np.asarray(y, dtype=np.float32), s


def main():
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "samples/1320/utte01.wav")
    cfg = yaml.safe_load(open(ROOT / "config" / "default.yaml"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from attacks import ATTACK_REGISTRY
    from models.speaker_encoder import SpeakerEncoder

    enc = SpeakerEncoder(device)
    cos = lambda a, b: float(torch.nn.functional.cosine_similarity(a, b, dim=-1).mean())

    # --- protect once
    audio, sr = sf.read(str(src), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        audio = ssig.resample(audio, int(len(audio) * 16000 / sr)).astype(np.float32)
        sr = 16000
    audio = audio / max(1e-6, np.abs(audio).max())

    attack = ATTACK_REGISTRY["combine"](cfg, device)
    wav = torch.from_numpy(audio).unsqueeze(0).to(device)
    protected = attack.apply(wav, sr).squeeze().detach().cpu().numpy()

    emb_orig = enc.embed(prep(audio, sr, device))
    base_sim = cos(emb_orig, enc.embed(prep(protected, sr, device)))
    print(f"source: {src}  ({len(audio)/sr:.1f}s)")
    print(f"baseline protected speaker-sim: {base_sim:+.3f}\n")

    tmp = Path(tempfile.mkdtemp(prefix="silsila_rb_"))
    clean_wav = tmp / "protected.wav"
    sf.write(str(clean_wav), protected, sr)

    # --- transforms a real distribution pipeline applies
    tests = []

    for br in ("320k", "192k", "128k", "64k"):
        out = tmp / f"mp3_{br}.mp3"
        ff(["-i", str(clean_wav), "-codec:a", "libmp3lame", "-b:a", br, str(out)])
        tests.append((f"MP3 {br}", out))

    out = tmp / "aac_128.m4a"
    ff(["-i", str(clean_wav), "-c:a", "aac", "-b:a", "128k", str(out)])
    tests.append(("AAC 128k", out))

    out = tmp / "opus_96.ogg"
    ff(["-i", str(clean_wav), "-c:a", "libopus", "-b:a", "96k", str(out)])
    tests.append(("Opus 96k", out))

    out = tmp / "rs_44k.wav"
    ff(["-i", str(clean_wav), "-ar", "44100", str(out)])
    tests.append(("resample 16k->44.1k", out))

    out = tmp / "rs_8k.wav"
    ff(["-i", str(clean_wav), "-ar", "8000", str(out)])
    tests.append(("resample 16k->8k (phone)", out))

    out = tmp / "loudnorm.wav"
    ff(["-i", str(clean_wav), "-af", "loudnorm", str(out)])
    tests.append(("loudness normalise", out))

    out = tmp / "mp3_chain.mp3"
    ff(["-i", str(tmp / 'mp3_128k.mp3'), "-codec:a", "libmp3lame", "-b:a", "128k", str(out)])
    tests.append(("MP3 128k twice (re-upload)", out))

    # deliberate removal attempts
    out = tmp / "lowpass.wav"
    ff(["-i", str(clean_wav), "-af", "lowpass=f=7000", str(out)])
    tests.append(("lowpass 7 kHz (attack)", out))

    out = tmp / "denoise.wav"
    ff(["-i", str(clean_wav), "-af", "afftdn=nf=-25", str(out)])
    tests.append(("FFT denoise (attack)", out))

    print(f"{'transform':<28} {'speaker sim':>12}   {'protected?':>10}")
    print("-" * 56)
    rows = []
    for name, path in tests:
        y, ysr = read_any(path)
        s = cos(emb_orig, enc.embed(prep(y, ysr, device)))
        ok = s < THRESH
        rows.append((name, s, ok))
        print(f"{name:<28} {s:>+12.3f}   {'SURVIVES' if ok else 'BROKEN':>10}")

    # control: what does an UNPROTECTED file score after the same transform?
    ctl = tmp / "orig_mp3.mp3"
    ff(["-i", str(src), "-codec:a", "libmp3lame", "-b:a", "128k", str(ctl)])
    y, ysr = sf.read(str(ctl), dtype="float32")
    ctl_sim = cos(emb_orig, enc.embed(prep(y, ysr, device)))
    print("-" * 56)
    print(f"{'CONTROL: unprotected @ MP3 128k':<28} {ctl_sim:>+12.3f}   "
          f"{'(should stay near +1)':>10}")

    survived = sum(1 for _, _, ok in rows if ok)
    print(f"\nprotection survived {survived}/{len(rows)} transforms")
    worst = max(rows, key=lambda r: r[1])
    print(f"weakest link: {worst[0]} at {worst[1]:+.3f}")


if __name__ == "__main__":
    main()
