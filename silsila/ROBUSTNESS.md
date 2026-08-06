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

## Long uploads: chunking, and what it costs

GPU memory scales linearly with duration at **~37 MB per audio-second**
(measured: 60s→2.3 GB, 180s→6.7 GB, 300s→11.1 GB). A 10-minute podcast — the
use case in the brief — needs **~22 GB unchunked and would OOM the 16 GB T4 in
an AWS G4**. Long audio is therefore processed in 60-second chunks with 0.5 s
overlap, crossfading the *perturbation* across seams so the underlying signal
is never altered at a boundary.

| audio | chunks | peak GPU | SNR | speaker sim | seam |
|---|---:|---:|---:|---:|---:|
| 90 s | 2 | 2.3 GB | 23.4 dB | −0.803 | 1.03× |
| 300 s | 6 | 2.4 GB | 22.5 dB | −0.680 | 1.03× |
| 600 s | 11 | 2.4 GB | 22.0 dB | −0.620 | 1.03× |

**Peak memory is flat** at ~2.4 GB regardless of length, which is the whole
point — it now fits comfortably on the target hardware.

**Seams are invisible.** The "seam" column is the largest sample-to-sample jump
in the perturbation near a chunk boundary, divided by the 99th-percentile jump
elsewhere. At 1.03× the boundaries are statistically indistinguishable from
ordinary signal variation, so there is nothing to hear.

### The honest caveat: protection weakens with length

Speaker similarity drifts from −0.803 at 90 s to −0.620 at 600 s. Every value is
still far below the 0.25 cloning-failure threshold — a **348% margin** even at
ten minutes — so cloning fails decisively in all cases. But the trend is real
and worth stating rather than burying.

The cause: each chunk is optimised against *its own* embedding, while the
similarity above is measured over the *whole file*. The per-chunk perturbations
are individually optimal but not jointly coherent across the full recording, so
the aggregate effect is slightly diluted as the file grows. A future version
could optimise chunks against a shared global embedding target to recover this.

## Does it work on voices other than the demo one?

A beta user is not our sample speaker. If the fixed open-source weights only
worked on voices resembling the tuning set, the product would fail *silently*
for everyone else — handing them a file that looks protected and is not. That
is the worst possible failure mode, so it is worth testing directly.

`silsila/test_speakers.py`, every file in `samples/` (20 utterances, 5 speakers,
118 s total):

| | speaker similarity | SNR |
|---|---:|---:|
| mean | −0.971 | 22.2 dB |
| **worst case** | **−0.950** | **18.2 dB** |
| best | −0.982 | — |
| std dev | **0.007** | — |

**Cloning defeated on 20/20 files.** Every speaker's worst case sits between
−0.950 and −0.969 — all far below the 0.25 failure threshold.

The standard deviation is the real result: **0.007** across five different
voices means the protection is not voice-dependent. The defaults are not tuned
to one speaker, so a beta user's own recording should behave like these.

Also worth noting: a **1.7-second** clip still protected at −0.950. Voice
cloning tools advertise working from 3-second samples, so short-clip coverage
matters.

## What this does not cover

Adaptive adversaries who know the exact attack and optimise against it;
voices far outside LibriSpeech (singing, heavy accents, children, non-English);
time-stretching and pitch-shifting; partial-clip extraction; and re-recording
through air. Those are the honest next tests, not claims.
