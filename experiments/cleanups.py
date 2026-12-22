"""Audio clean-ups an attacker (or an upload pipeline) might apply before cloning.

Used twice: by the notebooks, to test whether protection survives, and by the
attack itself, which can optimise through some of them (expectation over
transformations, EOT). Keeping one definition means "seen in training" and
"tested" are the same operation.

Codecs run through ffmpeg and have no gradient. `view()` uses a
straight-through estimate for them: the forward pass is the real codec, the
backward pass treats it as the identity. The band limit is differentiable.
"""
from __future__ import annotations

import os
import subprocess
import tempfile

import numpy as np
import soundfile as sf
import torch
import torchaudio

SR = 16000
CODECS = {"mp3": (["-codec:a", "libmp3lame", "-b:a", "64k"], "mp3"),
          "aac": (["-codec:a", "aac", "-b:a", "64k"], "m4a"),
          "opus": (["-codec:a", "libopus", "-b:a", "32k"], "ogg")}
NAMES = ("none", "band8k", *CODECS)


def codec(x, name, ffmpeg):
    """Encode and decode a 16 kHz mono float array; the output has the same length."""
    args, ext = CODECS[name]
    run = [ffmpeg, "-y", "-loglevel", "error"]
    with tempfile.TemporaryDirectory() as d:
        a, b, c = (os.path.join(d, f) for f in ("in.wav", f"x.{ext}", "out.wav"))
        sf.write(a, x, SR, subtype="PCM_16")
        subprocess.run([*run, "-i", a, *args, b], check=True)
        subprocess.run([*run, "-i", b, "-ar", str(SR), "-ac", "1", c], check=True)
        y, _ = sf.read(c, dtype="float32")
    return np.pad(y, (0, max(0, len(x) - len(y))))[: len(x)]


def band8k(x):
    """Resample a (1, n) tensor to 8 kHz and back, which removes everything above 4 kHz."""
    y = torchaudio.functional.resample(torchaudio.functional.resample(x, SR, SR // 2), SR // 2, SR)
    return y[:, : x.shape[1]]


def view(name, ffmpeg=None):
    """Clean-up `name` as a function on (1, n) tensors that gradients can pass through."""
    if name == "none":
        return lambda x: x
    if name == "band8k":
        return band8k
    assert name in CODECS, f"unknown clean-up {name!r}, expected one of {NAMES}"
    assert ffmpeg, f"{name} needs the path of an ffmpeg binary"

    def f(x):
        y = codec(x.detach().squeeze(0).cpu().numpy(), name, ffmpeg)
        return x + (torch.from_numpy(y).unsqueeze(0).to(x.device) - x).detach()
    return f


def clean_up(x, name, ffmpeg=None):
    """Clean-up `name` on a float array, for evaluation."""
    with torch.no_grad():
        return view(name, ffmpeg)(torch.from_numpy(np.asarray(x, dtype=np.float32)).unsqueeze(0)).squeeze(0).numpy()
