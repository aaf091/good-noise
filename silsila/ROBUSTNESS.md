# Does the protection survive the real world?

The demo proves the perturbation works on the file we produce. The product
question is different: an artist uploads the protected file *somewhere*, that
platform re-encodes it, and a scraper pulls the re-encoded version. If the
perturbation dies in transit, the protection is theatre.

Measured with `silsila/test_robustness.py` — every transform is applied to the
protected WAV with ffmpeg, then speaker similarity is **re-measured from
scratch** on the surviving audio with a fresh ECAPA encoder.

**Below 0.25 = voice cloning still fails = protection survived.**

## Result: 12 / 12 transforms survived

| Transform | Speaker sim | Verdict |
|---|---:|---|
| baseline (no transform) | −0.978 | — |
| MP3 320k | −0.944 | survives |
| MP3 192k | −0.944 | survives |
| MP3 128k | −0.944 | survives |
| MP3 64k | −0.941 | survives |
| AAC 128k | −0.975 | survives |
| Opus 96k | −0.978 | survives |
| resample 16k → 44.1k | −0.978 | survives |
| **resample 16k → 8k (phone)** | **−0.224** | **survives, but marginal** |
| loudness normalise | −0.978 | survives |
| MP3 128k twice (re-upload) | −0.944 | survives |
| lowpass 7 kHz (removal attempt) | −0.972 | survives |
| FFT denoise (removal attempt) | −0.636 | survives, weakened |

**Control:** the *unprotected* original pushed through MP3 128k scores **+0.983**
— so the encoder is not destroying similarity on its own. The negative scores
above are the protection, not the codec.

## Reading the numbers

- **Lossy compression barely touches it.** MP3 costs ~0.03 of similarity at any
  bitrate; AAC and Opus cost almost nothing. This is the common case (SoundCloud,
  YouTube, Spotify, podcast hosts) and it is safe.
- **Deliberate removal attempts fail.** Lowpass filtering at 7 kHz — the obvious
  "strip the high-frequency noise" move — leaves protection at −0.972. FFT
  denoising is the strongest attack tried and still lands at −0.636, well inside
  the failure zone for a cloner.
- **The weak point is aggressive downsampling.** 16 kHz → 8 kHz telephone quality
  lands at −0.224, only just inside the threshold. Worth knowing, though a
  cloner working from 8 kHz telephone audio has a badly degraded source anyway.

## What this does not cover

Adaptive adversaries who know the exact attack and optimise against it;
time-stretching and pitch-shifting; partial-clip extraction; and re-recording
through air. Those are the honest next tests, not claims.
