---
version: 1
slug: "silsila-static-index-html"
primary_target: "silsila/static/index.html"
related_targets: []
---

# Surface brief: Silsila web app (silsila/static/index.html)

Mode: Persuade on first visit (upload deck), Operate for processing and results.
Audience: musicians and creators protecting their own voice (PRODUCT.md).
Job: understand the promise in seconds, protect a file, hear it still sounds right, download the WAV and receipt.
Constraints: single static HTML + config.js, no build step, Vercel-hosted; keep every element id and API call; keep product claims as written.

## Direction contract

THESIS: The page is a spectrum analyser for your voice. It shows where the thread sits (the speaker-identity bands) instead of describing it, and refuses the generic "AI audio tool" page of a headline, an upload card and a feature-card row.

OWN-WORLD: Blue-black instrument ground (#090c11) with one lifted panel tone; segmented LED-style bars; signal green for what you hear and the single primary action, magenta for what the AI hears and the thread, cyan only for the protected trace. Michroma faceplate caps for the wordmark and section plates, Hanken Grotesk for prose, Martian Mono for every number and band label. Colour only lives in data marks; text and panels stay neutral.

STORY: The visitor sees a live analyser with the voice-identity bands bracketed, reads that Silsila weaves a thread there that cloning trips on, drops a file (or tries the sample), watches the bands converge while the GPU weaves, then reads two big readouts (what you hear, what the AI hears), plays A/B, and downloads.

FIRST VIEWPORT: Faceplate strip on top (wordmark, tagline, engine LED). Left 7 of 12 columns: headline over a full-width segmented analyser with a band scale and a bracket over the voice bands. Right 5 columns: the input deck (mode selector, drop zone as the primary action, sample and record as secondary, time note). On phones the headline, then a shorter analyser, then the deck.

FORM: User-pinned after a re-roll: a spectrum-analyser dashboard like their reference image (dark panels, segmented equaliser bars, green/cyan/magenta data). Built from the "Hi-fi analyser" pick card. seed: none (pinned) "use something like this or like a spectrum analyzer to represent the UI"

FINISH: "unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance"
