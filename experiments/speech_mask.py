"""A per-sample mask that keeps adversarial noise under the speech and out of the pauses.

The attacks add noise at a fixed SNR, but the optimiser puts it anywhere,
including pauses, where nothing masks it: that is the hiss you hear at 30 dB.
Pauses are also exactly what a spectral-gating denoiser removes.

The mask follows the speech's own loudness envelope. It is 0 in pauses
(frames more than 45 dB below the clip's peak), ramps up to full between
-45 and -40 dB, and inside speech scales with the frame's RMS, so the local
SNR stays roughly constant and louder speech carries more noise. The attacks
then optimise noise = mask * z under the same overall SNR budget, so the total
noise energy is unchanged, it just moves under the speech.

The -45 / -40 dB thresholds match the "pause" and "speech" frames of the
notebooks' quality metric (clips are peak-normalised to 1.0 there).

floor > 0 keeps some noise everywhere: the mask never drops below `floor`, so
pauses carry a quiet bed of noise (like room tone) instead of silence. The
quiet/masked run found that zero noise in pauses costs most of the protection;
the floor trades some of that silence back.
"""
from __future__ import annotations

import numpy as np

SR = 16000


def speech_mask(x, sr=SR, frame_ms=20, hop_ms=10, pause_db=-45.0, speech_db=-40.0, power=1.0, floor=0.0):
    """x: mono float array → float32 mask in [floor, 1], the same length as x."""
    assert 0.0 <= floor <= 1.0, f"floor must be in [0, 1], got {floor}"
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    frame, hop = int(sr * frame_ms / 1000), int(sr * hop_ms / 1000)
    if n < frame:
        return np.ones(n, dtype=np.float32)
    starts = np.arange(0, n - frame + 1, hop)
    idx = starts[:, None] + np.arange(frame)[None, :]
    rms = np.sqrt((x[idx] ** 2).mean(axis=1)) + 1e-9
    peak_db = 20 * np.log10(max(float(np.abs(x).max()), 1e-9))
    level = 20 * np.log10(rms) - peak_db                          # dB relative to the clip's peak
    gate = np.clip((level - pause_db) / (speech_db - pause_db), 0.0, 1.0)
    if not gate.any():                                            # no speech found: don't mask at all
        return np.ones(n, dtype=np.float32)
    ref = np.percentile(rms[gate > 0], 95)
    shape = np.clip(rms / ref, 0.0, 1.0) ** power
    m = gate * shape
    m = np.convolve(m, np.ones(3) / 3, mode="same")               # 30 ms smoothing, so edges don't click
    m = np.minimum(m, np.convolve(gate, np.ones(3) / 3, mode="same"))
    centres = starts + frame / 2
    m = np.interp(np.arange(n), centres, m)
    return np.clip(np.maximum(m, floor), 0.0, 1.0).astype(np.float32)
