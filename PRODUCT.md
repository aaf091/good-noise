# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Musicians and creators (singers, rappers, podcasters, producers, voice actors) who are about to post or send a recording of their own voice and want to stop someone from cloning it with AI. They are not ML researchers: they want a plain-language answer to "is my file protected, and does it still sound like me?", with the technical proof one level down for anyone who wants it. (Confirmed: creators first.)

## Product Purpose

Silsila ("chain" / "thread") adds a small adversarial perturbation, "the thread", to an audio file so that a speaker-recognition model reads the voice as a different person, while the recording should still sound the same to a listener. The web app takes an upload, a live recording or a bundled sample, runs the protection on a GPU, and returns the protected file plus evidence: A/B playback, waveforms, spectrograms, metrics and a JSON receipt.

Success for a visit: the creator understands what the tool does in seconds, protects a file, hears that it still sounds right, and leaves with the protected WAV and a receipt.

## Positioning

It shows its own proof on every file: what a person hears (SNR, PESQ, STOI) next to what the AI hears (speaker-embedding similarity), with A/B audio and the perturbation drawn on its own. The tagline is "for the sake of good noise".

## Operating Context

- Static frontend (`silsila/static/index.html`, no build step) hosted on Vercel, talking to a FastAPI backend on Modal with a T4 GPU (`modal_app.py`, `silsila/server.py`). `config.js` sets the API base URL.
- Cold starts: the first visit may wake the GPU, so the page shows "waking the server…" and must stay usable while it waits.
- Processing time is roughly one minute per minute of audio. Users watch a progress view for minutes, not seconds.
- Recent jobs are kept in localStorage. Server jobs expire.

## Capabilities and Constraints

- Inputs: WAV, MP3, FLAC, OGG, M4A up to 200 MB, a live mic recording of up to 5:00, or a bundled sample voice.
- Content modes: Vocals (default), Full Mix (output is 16 kHz mono), Instrumental (enhanced psychoacoustic masking).
- API: `/api/health`, `/api/protect`, `/api/protect-sample?mode=`, `/api/jobs/{id}`, `/api/jobs/{id}/analysis`, `/api/jobs/{id}/audio/{original|protected}[?format=mp3]`.
- Analysis returns waveform envelopes, three spectrogram images (original, protected, perturbation), perturbation peak and RMS, metrics (snr, pesq, stoi, speaker_similarity) and a receipt object.
- Frontend must remain a single static HTML page plus `config.js`, deployable to Vercel with no build step.

## Brand Commitments

- Name: Silsila. Tagline: "for the sake of good noise". The core metaphor is the "thread" woven into the audio; the processing stage is called "weaving".
- Product claims are kept as the user chose (2026-12-19): the copy keeps "sounds identical to human ears", "cloning fails below 0.25 similarity", the "typically −0.95" figure, and the named cloning tools. Do not add new claims beyond these.

## Evidence on Hand

- A bundled sample voice via `/api/protect-sample`.
- Every run produces real metrics, spectrograms and a receipt; these are the proof shown on the page.
- No testimonials, customer names, pricing or third-party press exist. Do not invent any.

## Product Principles

1. Proof on every file: never ask the creator to take protection on trust when the run can show it.
2. Plain words first, numbers one level down.
3. The wait is part of the product: long GPU runs must feel attended, with honest progress and time estimates.
4. Never lose the creator's work: errors say what happened and return them to a usable state.

## Accessibility & Inclusion

No formal standard has been set. Baseline: WCAG AA contrast, keyboard-operable upload and controls, and reduced-motion support.
