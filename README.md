# good-noise

**Adversarial audio perturbation for artist voice protection.**

`good-noise` adds adversarial noise to a creator's audio so that voice cloners fail to copy the voice. Silsila (`silsila/`) is the web service built on it.

> **Status on the `ensemble-attack` branch (December 2026).** The original headline result below (speaker similarity −0.97) was measured on the same model the attack targets (ECAPA-TDNN), so it is a white-box result. This branch tests the claim properly: real voice clones, scored by speaker models the attack never saw, against a control of random noise with the same loudness and spectrum. The short version:
>
> - Adversarial noise does more than plain noise, but attacks on speaker-verification models barely transfer to real clones.
> - Attacking a cloner's **own** voice conditioning works on that cloner: XTTS-v2 clone identification drops from 95% to 17%, and OpenVoice v2 from 83% to 2%.
> - That protection **does not transfer** to other cloners. F5-TTS, an in-context cloner with no speaker encoder, resisted every attack. Even a white-box attack on F5 itself fails at 15 dB, and more optimisation steps don't help.
> - The XTTS attack still passes at 35 dB (PESQ 3.24, noise below the room tone in pauses), but MP3, denoising or band-limiting removes it.
> - **Best result:** an attack on OpenVoice v2 alone, trained through MP3 and band-limiting, stops OpenVoice clones at 40 dB (PESQ 3.80) and still does after MP3, AAC and Opus (clone ID 0.19–0.31, against 0.73–0.83 for clean audio). It uses only a commercially usable model (MIT). About a quarter of clips are still cloned recognisably after at least one of those codecs.
> - **Published defences:** on zero-shot cloning, noise with the same loudness and spectrum reproduces most of SafeSpeech's effect (88% on XTTS-v2, all of it on F5-TTS). AntiFake does beat its matched noise there, but doesn't stop cloning.
> - Keeping the noise only under the speech makes pauses silent but weakens protection, and MP3 removes it. Leaving a quiet floor in the pauses is no better than lowering the overall level.
>
> Details are in [Research findings](#research-findings-ensemble-attack-branch) below.

---

## Research findings (`ensemble-attack` branch)

### How the evaluation works

All experiments run as Colab notebooks in `experiments/` (free or paid T4 GPU).

- **Data:** 32 LibriSpeech test-clean reference clips from 16 speakers.
- **Cloners:** real zero-shot clones made from clean and protected references with XTTS-v2, OpenVoice v2 and F5-TTS.
- **Judges:** held-out speaker models (Resemblyzer, ResNet, UniSpeech-SAT; also ECAPA, x-vector and WavLM-SV where relevant). **Clone ID** is the share of clones that a judge assigns to the right speaker out of 16, using nearest centroid.
- **Pass bar, fixed in advance:** Resemblyzer clone ID below 0.40.
- **Matched-noise control:** random-phase noise with exactly the attack's magnitude spectrum and loudness. An attack counts as adversarial only if it beats this control, using paired bootstrap 95% confidence intervals per reference, on at least 2 of 3 judges.
- **Quality:** SNR, segmental SNR, noise level in pauses (dBFS), PESQ.

### Results so far

Resemblyzer clone ID, clean reference → protected reference (pass bar < 0.40). "Seen" means the attack had white-box access to that cloner.

| Attack (30 dB SNR unless noted) | XTTS-v2 | OpenVoice v2 | F5-TTS | PESQ | Noise in pauses |
|---|---|---|---|---|---|
| Clean reference | 0.95 | 0.83 | 0.98 | n/a | n/a |
| `combine` (22 dB) | 0.78 | | | 1.86 | |
| `ensemble` (adaptive, ~40 dB) | 0.91 | | | 3.86 | |
| `ensemble` (20 dB) | 0.56 | | | 1.63 | −39.8 dBFS |
| `ensemble` | 0.91 | 0.77 | 0.94 | 2.69 | −49.6 dBFS |
| **XTTS conditioning attack** | **0.17 PASS** (seen) | 0.75 | 0.98 | 2.70 | −47.1 dBFS |
| **OpenVoice + CAM++ attack** | 0.89 | **0.02 PASS** (seen) | 0.98 | 2.75 | −48.1 dBFS |
| F5 decoy attack | 0.95 | 0.73 | 0.92 (seen) | 2.75 | −46.7 dBFS |
| Matched noise | 0.84–0.91 | 0.81–0.84 | 0.97–1.00 | 2.88–2.98 | −49.4 dBFS |

What this shows:

1. **The noise is adversarial, not just noisy.** Every attack beats matched noise at the same level, with confidence intervals above zero on the held-out judges.
2. **Attacks on speaker-verification models transfer weakly.** The ECAPA + x-vector + WavLM ensemble has a large effect only on judges from the same model family. It never reaches the pass bar on Resemblyzer.
3. **Conditioning attacks work on their own cloner.** Attacking what XTTS-v2 or OpenVoice v2 actually condition on passes the bar at 30 dB, close to saturation.
4. **Protection does not transfer between cloners.** Each conditioning attack defeats the cloner it was built against and almost nothing else. Encoder-based cloners don't share a weakness.
5. **In-context cloners resist.** F5-TTS copies the reference spectrogram in context. A white-box attack on F5's flow-matching loss lowers clone ID only from 0.98 to 0.92 at 30 dB and 0.47 at 15 dB (stage A below), and 600 steps do no better than 200 (stage D). SafeSpeech reports F5 protection at about 7.7 dB SNR.
6. **Quality depends on the target.** OpenVoice is stopped at 40 dB (PESQ 3.82) and XTTS at 35 dB (PESQ 3.24), both with noise below the room tone in pauses. At 30 dB the noise is a faint hiss; at 20–25 dB it is clearly audible.
7. **Robustness depends on the attack.** The XTTS attack does not survive MP3, denoising or band-limiting. The OpenVoice + CAM++ attack survives MP3 at 30 dB and narrowly at 35 dB, but not at 40 dB (room-tone run). Attacking OpenVoice alone and training through clean-ups survives MP3, AAC and Opus at 40 dB.
8. **Judges disagree.** ResNet and UniSpeech-SAT often drop far more than Resemblyzer. UniSpeech-SAT is thrown by noise alone (matched noise at 15 dB drops it from 0.92 to 0.66, while Resemblyzer stays at 0.95), so Resemblyzer is the more conservative judge.
9. **The attacks lean on the quiet parts.** Confining the noise to speech (a speech mask) makes pauses silent and raises PESQ, but at the same SNR it protects much less, and MP3 strips it. Noise in pauses and quiet frames is doing much of the work.

### Multistage run: noise level, clean-up and optimisation (stages A–D)

From `experiments/colab_multistage_eval.ipynb`. All figures are Resemblyzer clone ID; pass bar < 0.40.

**A. How much noise does it take to stop F5-TTS?** More than 15 dB.

| F5 attack | Clone ID (matched noise) | PESQ | Noise in pauses | Clones closer to the decoy |
|---|---|---|---|---|
| 30 dB | 0.92 (0.98) | 2.75 | −46.7 dBFS | 0% |
| 25 dB | 0.80 (0.98) | 2.22 | −41.7 dBFS | 2% |
| 20 dB | 0.67 (1.00) | 1.72 | −37.0 dBFS | 31% |
| 15 dB | 0.47 (0.95) | 1.37 | −32.2 dBFS | 56% |

The attack beats matched noise at every level, and the gap widens as it gets louder. At 15 dB most clones sound more like the decoy than the real speaker. But no level passes. The trend crosses the bar at about 13 dB, where the noise is plainly audible. That is consistent with SafeSpeech's ~7.7 dB for F5.

**B. Does protection survive clean-up?** It depends on the attack.

| Attack → cloner | None | MP3 64k | Denoise | 8 kHz band-limit |
|---|---|---|---|---|
| XTTS attack (30 dB) → XTTS | 0.17 | 0.58 | 0.64 (clean 0.67) | 0.50 |
| OpenVoice + CAM++ (30 dB) → OpenVoice | 0.02 | **0.17** | 0.31 (clean 0.30) | **0.06** (clean 0.52) |
| F5 attack (15 dB) → F5 | 0.47 | 0.48 | 0.58 | 0.48 |

- The XTTS attack is removed by all three clean-ups. Denoising wipes it out completely.
- The OpenVoice + CAM++ attack survives MP3 (all three judges agree) and band-limiting. The denoise result is inconclusive, because denoising alone breaks OpenVoice cloning (0.83 → 0.30).
- These are light clean-ups. DeepFilterNet and diffusion purification are untested.

**C. How quiet can the XTTS attack go?** 35 dB.

| XTTS attack | Clone ID (matched noise) | PESQ (noise) | Noise in pauses |
|---|---|---|---|
| 40 dB | 0.47 (0.98), narrowly fails | 3.72 (4.03) | −56.2 dBFS |
| **35 dB** | **0.25 (0.94), passes** | **3.24** (3.58) | **−51.8 dBFS** |
| 30 dB | 0.17 (0.89) | 2.70 (2.98) | −47.1 dBFS |

At 35 dB the noise in pauses sits below the recording's own room tone (−50 dBFS). This is the quietest passing result so far. It has not been checked with a listening test.

**D. Do more optimisation steps help against F5?** No. 600 steps at 30 dB gave the same result as 200: clone ID 0.92 both times, and F5 loss drop 6.2% against 6.3%. The optimiser has converged. The limit is the noise budget and the objective, not the number of steps.

### Quiet and speech-masked run

From `experiments/colab_quiet_mask_eval.ipynb`. Resemblyzer clone ID; pass bar < 0.40.

**A. How quiet can the OpenVoice + CAM++ attack go?** At least 40 dB.

| OpenVoice attack | Clone ID (matched noise) | ResNet ID (noise) | PESQ (noise) | Noise in pauses |
|---|---|---|---|---|
| **40 dB** | **0.25 (0.81), passes** | 0.12 (0.56) | **3.82** (3.98) | **−57.4 dBFS** |
| 35 dB | 0.08 (0.84) | 0.03 (0.56) | 3.34 (3.50) | −52.6 dBFS |
| 30 dB | 0.02 (0.83) | 0.03 (0.56) | 2.75 (2.88) | −48.1 dBFS |
| 25 dB | 0.00 (0.81) | 0.00 (0.52) | 2.14 (2.26) | −43.6 dBFS |

This is the quietest passing result so far: it costs only 0.16 PESQ more than matched noise, and the noise in pauses sits about 7 dB below the room tone. Matched noise does nothing even at 25 dB. Two caveats: UniSpeech-SAT identifies only 19% of clean OpenVoice clones, so it can't judge here, and at 40 dB Resemblyzer similarity falls only from 0.78 to 0.63, so a fixed-threshold verifier might still accept some clones (checked in the room-tone run below: 17%).

**B. Does putting the noise only under the speech help?** It silences the pauses but weakens protection.

The speech mask scales the noise with the speech level and drops it to zero in pauses, at the same overall SNR.

| Attack | Clone ID (matched noise) | PESQ | Noise in pauses | segSNR |
|---|---|---|---|---|
| OpenVoice, masked, 35 dB | 0.56 (0.84), fails | 3.96 | −85 dBFS | 34.3 dB |
| OpenVoice, masked, 30 dB | 0.39 (0.83), passes narrowly | 3.39 | −80 dBFS | 30.3 dB |
| OpenVoice, unmasked, 35 dB | 0.08 (0.84) | 3.34 | −53 dBFS | 30.0 dB |
| XTTS, masked, 35 dB | 0.53 (0.97), fails | 3.92 | −89 dBFS | 34.2 dB |
| XTTS, masked, 30 dB | 0.30 (0.95), passes | 3.32 | −84 dBFS | 30.8 dB |
| XTTS, unmasked, 35 dB | 0.25 (0.94) | 3.24 | −52 dBFS | 30.4 dB |

- Masked attacks still beat masked matched noise on all three judges.
- At the same SNR, masked noise protects less on every judge (OpenVoice: ID 0.56 vs 0.08 at 35 dB).
- At equal PESQ (about 3.3), unmasked is still better for OpenVoice (0.08 vs 0.39) and about the same for XTTS (0.25 vs 0.30). The masked versions have silent pauses, which PESQ undervalues, so a listening test is needed to settle the trade-off.

**C. Does it survive clean-up?** Unmasked OpenVoice noise does; masked noise does not.

| Attack → cloner | None | MP3 64k | Denoise | 8 kHz band-limit |
|---|---|---|---|---|
| Clean reference → OpenVoice | 0.83 | 0.78 | 0.30 | 0.52 |
| OpenVoice, unmasked, 35 dB | 0.08 | **0.38** | 0.28 | **0.20** |
| OpenVoice, unmasked, 30 dB | 0.02 | **0.17** | 0.31 | **0.06** |
| OpenVoice, masked, 35 dB | 0.56 | 0.70 | 0.28 | 0.52 |
| OpenVoice, masked, 30 dB | 0.39 | 0.59 | 0.30 | 0.38 |
| Clean reference → XTTS | 0.95 | 0.98 | 0.67 | 0.72 |
| XTTS, unmasked, 30 dB | 0.17 | 0.58 | 0.64 | 0.50 |
| XTTS, masked, 30 dB | 0.30 | 0.86 | 0.66 | 0.42 |

- Unmasked OpenVoice noise survives MP3 (narrowly at 35 dB) and band-limiting. Denoising breaks OpenVoice cloning by itself, so it isn't a useful clean-up for an attacker using OpenVoice.
- MP3 removes masked noise almost entirely. That is expected: MP3 discards sound that the speech masks, which is where the speech mask puts the noise.
- XTTS protection fails every clean-up, masked or not.

### Room-tone run: 45 dB, verifier check, pause floor

`experiments/colab_roomtone_eval.ipynb`, OpenVoice + CAM++ attack cloned with OpenVoice v2. "Verifier accepts" is the share of clones that Resemblyzer, used as a speaker verifier, still accepts as the speaker. Its threshold is set at the equal error rate (6.0%) on clones of clean audio.

**A. How quiet can it go, and does it fool a verifier?** 40 dB is the quietest passing level tested.

| OpenVoice attack | Clone ID (matched noise) | Verifier accepts (noise) | PESQ (noise) | Noise in pauses |
|---|---|---|---|---|
| Clean reference | 0.83 | 94% | | |
| 45 dB | 0.44 (0.81), narrowly fails | 41% (94%) | 4.17 (4.32) | −61.8 dBFS |
| **40 dB** | **0.25 (0.81), passes** | **17%** (92%) | 3.82 (3.98) | −57.4 dBFS |
| 35 dB | 0.08 (0.84), passes | 5% (92%) | 3.34 (3.50) | −52.6 dBFS |
| 30 dB | 0.02 (0.83), passes | 0% (89%) | 2.75 (2.88) | −48.1 dBFS |

At 35 dB the verifier accepts protected clones about as often as it accepts other speakers. At 40 dB some of the voice still gets through.

**B. Does a quiet bed of noise in the pauses keep the protection?** Yes, but it gains nothing over simply lowering the level.

| Mask at 35 dB | Clone ID (matched noise) | Verifier accepts | PESQ | Noise in pauses |
|---|---|---|---|---|
| None | 0.08 (0.84) | 5% | 3.34 | −52.6 dBFS |
| Floor 0.6 | 0.11 (0.84) | 6% | 3.40 | −53.1 dBFS |
| Floor 0.3 | 0.22 (0.84) | 16% | 3.61 | −56.7 dBFS |
| Full (floor 0) | 0.56 (0.84), fails | 62% | 3.96 | −85.1 dBFS |

- Floor 0.6 is indistinguishable from no mask, in protection and in pause noise.
- Floor 0.3 protects slightly less on all three judges, for pauses 4 dB quieter.
- The plain 40 dB attack gives about the same protection as floor 0.3 (0.25 vs 0.22) with better PESQ (3.82 vs 3.61) and slightly quieter pauses. Masking is dropped.

**C. Does it survive clean-up?** Clone ID, with verifier acceptance in brackets.

| OpenVoice attack | None | MP3 64k | 8 kHz band-limit |
|---|---|---|---|
| Clean reference | 0.83 | 0.78 | 0.52 |
| 45 dB | 0.44 (41%) | 0.66 (70%) | 0.42 (50%) |
| 40 dB | 0.25 (17%) | **0.48 (47%), fails** | 0.28 (38%) |
| 35 dB, floor 0.3 | 0.22 (16%) | 0.41 (42%), just fails | 0.23 (34%) |
| 35 dB, floor 0.6 | 0.11 (6%) | 0.36 (27%) | 0.19 (30%) |
| 35 dB | 0.08 (5%) | 0.38 (25%) | 0.20 (28%) |
| 35 dB, full mask | 0.56 (62%) | 0.70 (86%) | 0.52 (59%) |

- MP3 defeats the 40 dB attack. 35 dB passes only narrowly (0.38; the bar is 25 of 64 clones or fewer).
- Band-limiting harms OpenVoice cloning by itself (0.83 → 0.52), so passing there is weak evidence.

### Training through clean-ups (EOT)

**A. The first version failed.** Resemblyzer clone ID with OpenVoice v2 (`colab_eot_eval.ipynb`):

| Clean-up | Clean audio | Trained, 40 dB | Ordinary, 40 dB | Trained, 35 dB | Ordinary, 35 dB |
|---|---|---|---|---|---|
| None | 0.83 | 0.72 | **0.25** | 0.73 | **0.08** |
| MP3 64k (seen) | 0.78 | 0.75 | 0.48 | 0.70 | **0.38** |
| 8 kHz band-limit (seen) | 0.52 | 0.56 | **0.28** | 0.47 | **0.20** |
| AAC 64k (unseen) | 0.83 | 0.77 | 0.41 | 0.73 | **0.17** |
| Opus 32k (unseen) | 0.73 | 0.73 | 0.61 | 0.72 | 0.44 |

The trained attack was weaker everywhere, even on untouched audio, which pointed to a fault in the training. The run also shows that the ordinary 35 dB attack survives AAC but not Opus (at half the bitrate).

**B. Why, and what fixes it** (`colab_eot_probe.ipynb`, 4 clips, 35 dB). MP3 empties the top bands and CAM++ works on log energies, so its gradient through MP3 is 122 times the untouched-audio one (77–181 across clips) and unrelated in direction (cosine 0.00). It swamped every step. OpenVoice similarity to the clean voice after each clean-up (lower = stronger):

| Attack, 35 dB | None | MP3 | Band-limit | AAC | Opus | Mean after clean-up |
|---|---|---|---|---|---|---|
| Ordinary (200 steps) | 0.07 | 0.56 | 0.84 | 0.24 | 0.74 | 0.59 |
| Ordinary (100 steps) | 0.12 | 0.52 | 0.82 | 0.25 | 0.70 | 0.57 |
| Ordinary, OpenVoice only | **−0.13** | 0.37 | 0.75 | **−0.03** | 0.55 | 0.41 |
| Trained, as first run | 0.63 | 0.68 | 0.80 | 0.71 | 0.80 | 0.75 |
| Trained, equal gradients | 0.18 | 0.33 | 0.44 | 0.27 | 0.53 | 0.39 |
| Trained, noise floor | 0.47 | 0.58 | 0.74 | 0.56 | 0.69 | 0.64 |
| Trained, CAM++ on untouched audio only | 0.24 | 0.28 | 0.40 | 0.32 | 0.50 | 0.38 |
| Trained, estimated MP3 transfer function | 0.25 | 0.39 | 0.52 | 0.33 | 0.55 | 0.45 |
| **Trained, OpenVoice only** | 0.11 | **0.22** | **0.37** | 0.19 | **0.43** | **0.30** |

- Rule set before the run: beat every ordinary attack after MP3 on all 4 clips, and on average after clean-up. Only the OpenVoice-only version passes.
- Part of the gain comes from dropping CAM++ (0.57 → 0.41), the rest from the training (0.41 → 0.30). Training costs strength on untouched audio and AAC.
- OpenVoice-only noise barely moves CAM++ (similarity about 0.95), so any effect on CAM++-based cloners such as CosyVoice is given up. The transfer-function version is the best compromise: it moves CAM++ after every clean-up (−0.48 to −0.07).
- These are embedding similarities on 4 clips, not clones. The full run below confirms them.

**C. The full run passes at 40 dB** (`colab_ovonly_eval.ipynb`, 32 clips, real OpenVoice v2 clones). Resemblyzer clone ID, with the share of clones a verifier still accepts:

| Attack | None | MP3 64k (seen) | 8 kHz band-limit (seen) | AAC 64k (unseen) | Opus 32k (unseen) | PESQ |
|---|---|---|---|---|---|---|
| Clean audio | 0.83 | 0.78 | 0.52 | 0.83 | 0.73 | – |
| **OpenVoice only, trained, 40 dB** | **0.19 (8%)** | **0.27 (17%)** | **0.17 (11%)** | **0.27 (14%)** | **0.31 (38%)** | 3.80 |
| OpenVoice only, 40 dB | 0.03 (2%) | 0.34 (20%) | 0.14 (25%) | 0.09 (9%) | 0.47 (50%), fails | 3.76 |
| OpenVoice + CAM++, 40 dB | 0.25 (17%) | 0.48 (47%), fails | 0.28 (38%) | 0.41 (34%), fails | 0.61 (72%), fails | 3.82 |
| **OpenVoice only, trained, 35 dB** | **0.12 (6%)** | **0.09 (8%)** | **0.05 (8%)** | **0.16 (6%)** | **0.25 (17%)** | 3.38 |
| OpenVoice only, 35 dB | 0.03 (0%) | 0.14 (16%) | 0.08 (17%) | 0.02 (0%) | 0.28 (31%) | 3.28 |
| OpenVoice + CAM++, 35 dB | 0.08 (5%) | 0.38 (25%) | 0.20 (28%) | 0.17 (12%) | 0.44 (56%), fails | 3.34 |

- The trained attack meets the rule set before the run at both levels: ID below 0.40, and clones further from the speaker than clones of clean audio and of matched noise after the same clean-up. Matched noise does nothing (0.75–0.83 after MP3, AAC and Opus).
- Much of the gain comes from dropping CAM++. Training adds a small, consistent gain after MP3, band-limiting and Opus (all three judges), and costs some protection on untouched audio and AAC. At 40 dB it lowers the worst case from 0.47 to 0.31. At 35 dB the untrained version also stays under the bar everywhere, but it was not compared with matched noise after clean-up.
- **Protection is uneven.** At 40 dB, 9 of 32 clips (6 of 16 speakers) still have both clones identified after at least one of MP3, AAC or Opus; at 35 dB, 5 of 32 (4 speakers). After Opus at 40 dB a verifier still accepts 38% of clones.
- Limits: OpenVoice v2 only, ordinary compression rather than an attacker removing the noise, 16 speakers, one seed, no listening test.

### Published defences against matched noise

`colab_published_defences_eval.ipynb`: 32 clips, 16 speakers, each defence run with its own code. Matched noise has the same loudness and long-term spectrum as the defence's perturbation, with random phase. *Noise share* is the part of the drop in speaker similarity that matched noise reproduces. Intervals are 95% and resample speakers. The three judges are ResNet / UniSpeech-SAT / CAM++.

| Cloner | Defence | Clone ID, clean | Clone ID, matched noise | Clone ID, protected | Clearly beats noise | Noise share (median judge) |
|---|---|---|---|---|---|---|
| XTTS-v2 | AntiFake | 0.98 / 0.47 / 1.00 | 0.92 / 0.44 / 0.94 | 0.69 / 0.30 / 0.67 | Yes | 36% |
| XTTS-v2 | SafeSpeech | 1.00 / 0.55 / 0.98 | 0.92 / 0.33 / 0.89 | 0.86 / 0.33 / 0.86 | No | **88%** |
| F5-TTS | AntiFake | 1.00 / 0.89 / 0.97 | 1.00 / 0.78 / 0.91 | 0.94 / 0.59 / 0.83 | Yes | 39% |
| F5-TTS | SafeSpeech | 1.00 / 0.94 / 0.98 | 0.48 / 0.33 / 0.42 | 0.45 / 0.44 / 0.48 | No | **113%** |
| OpenVoice v2 | AntiFake | 0.58 / 0.19 / 0.70 | 0.39 / 0.22 / 0.50 | 0.31 / 0.20 / 0.47 | No | no clear effect |
| OpenVoice v2 | SafeSpeech | 0.59 / 0.19 / 0.72 | 0.34 / 0.17 / 0.42 | 0.47 / 0.23 / 0.48 | No | 135% of a very small effect |

| Defence | SNR | PESQ | PESQ, matched noise |
|---|---|---|---|
| AntiFake | 19.5 dB (14 to 24) | 1.54 | 1.56 |
| SafeSpeech | 11.8 dB | 1.13 | 1.17 |

- **Both add a lot of noise.** PESQ is 1.54 and 1.13 (the scale runs from about 1 to 4.6). For scale, the OpenVoice-only attack above works at 40 dB and PESQ 3.80, though only against OpenVoice.
- **SafeSpeech's effect on zero-shot cloning is mostly noise.** On F5 it lowers similarity a lot (ResNet +0.377 [0.327, 0.426]), but matched noise does the same on every judge (share 107% [100, 114], 116% [96, 142], 113% [99, 127]). On XTTS the share is 88% [72, 104] on ResNet and 78% [64, 96] on CAM++.
- **AntiFake has a real adversarial part** on XTTS and F5, beating matched noise on all three judges, but it doesn't stop cloning: its clones are still identified far above the 0.40 bar on two of three judges.
- **Subtracting noise changes which defence looks better.** On F5, SafeSpeech is clearly ahead before and AntiFake clearly ahead after.
- The go/no-go rule was tightened after a 2-clip trial and committed before the full results came in (`ef19e68`). Both of its conditions are met.
- AntiFake on OpenVoice falls under 0.40 on two judges, but so does matched noise, and its clean baseline is already low, so this isn't protection.

Limits:

- SafeSpeech is designed mainly against *fine-tuning* a model on protected audio, which is not tested here. This result covers only its zero-shot protection.
- Matched noise copies each defence's own spectrum, so this shows that the fine structure of the perturbation adds little, not that any noise would do as well. Stage D of the notebook tests white noise at the same SNR (built, not yet run).
- The defences run at their own noise levels, and SafeSpeech is 7.7 dB louder, so this is not a comparison at equal loudness. The ranking change on F5 partly reflects that. Stage D compares both at 20 dB (built, not yet run).
- AntiFake was run as released, where one of its three encoders has untrained weights. It has to be rerun with the weights loaded (`trained_avc`) before calling it weak.
- 16 speakers, one dataset, one seed.

### Not yet known

- Whether the published-defence result holds against white noise, with AntiFake's weights fixed, and for more defences.
- SafeSpeech's main case, protection against fine-tuning.
- Whether attacks survive stronger purification (DeepFilterNet, neural codecs, diffusion).
- Whether the results hold beyond 16 speakers and one dataset.
- A blind listening test, and more than one seed.

### Notes on testing AntiFake

- Its d-vector encoder is the same file as Resemblyzer's (identical SHA-256), so Resemblyzer is not a held-out judge for it. CAM++ takes its place.
- In the released `run.py`, the AdaIN-VC encoder never gets its trained weights, so that part of the attack aims at a random target. `antifake_batch.py` can run it as released or with the weights loaded.
- It shortens long pauses and raises quiet clips, so noise has to be measured against that processed audio, not the original.

### Experiment files

| File | What it does |
|---|---|
| `attacks/ensemble.py` | ECAPA + x-vector + WavLM attack: normalised-gradient optimiser with momentum, adaptive or fixed-SNR mode |
| `experiments/colab_transfer_eval.ipynb` | First transfer test of `combine` on real XTTS clones |
| `experiments/colab_ensemble_eval.ipynb` | `combine` vs `ensemble`, head to head |
| `experiments/colab_noise_sweep_eval.ipynb` | Matched-noise control and 30/25/20 dB sweep |
| `experiments/xtts_cond_attack.py`, `colab_xtts_cond_eval.ipynb` | Attack on XTTS-v2's speaker encoder and GPT conditioning latents (research only) |
| `experiments/open_cond_attack.py`, `colab_cross_cloner_eval.ipynb` | Attack on OpenVoice v2 and CAM++; every attack cloned with every cloner |
| `experiments/f5_attack.py`, `colab_f5_attack_eval.ipynb` | White-box decoy attack on F5-TTS's flow-matching loss (research only) |
| `experiments/colab_f5_sweep_eval.ipynb` | F5 attack at 30/25/20/15 dB |
| `experiments/colab_multistage_eval.ipynb` | Four stages in one run: F5 sweep, clean-up (MP3, denoise, band-limit), quieter XTTS attack, longer F5 optimisation |
| `experiments/speech_mask.py` | Speech mask: scales attack noise with the speech level and removes it from pauses, or keeps a floor of it there (optional for the XTTS and OpenVoice attacks) |
| `experiments/colab_quiet_mask_eval.ipynb` | OpenVoice attack at 40–25 dB, speech-masked vs unmasked attacks, clean-up of both |
| `experiments/colab_roomtone_eval.ipynb` | OpenVoice attack at 45 dB, a verifier accept-rate check, speech mask with a room-tone floor, MP3 and band-limit on the quietest attacks |
| `experiments/cleanups.py` | MP3, AAC, Opus and band-limit clean-ups, shared by the attack (to train through) and the notebooks (to test) |
| `experiments/colab_eot_eval.ipynb` | OpenVoice attack trained through MP3 and band-limiting, tested on those and on unseen AAC and Opus (the trained attack failed because of a training fault) |
| `experiments/eot_probe.py`, `colab_eot_probe.ipynb` | Measures why training through clean-ups failed, and compares five fixes on 4 clips |
| `experiments/colab_ovonly_eval.ipynb` | Full run of the repaired attack: OpenVoice only, with and without clean-up training, cloned after MP3, band-limit, AAC and Opus, against matched noise |
| `experiments/colab_published_defences_eval.ipynb` | AntiFake and SafeSpeech, run with their own code, against matched noise on OpenVoice, XTTS and F5 |
| `experiments/antifake_batch.py` | Runs AntiFake's own code on many clips without human ratings; contains none of its code |
| `experiments/colab_purifier_eval.ipynb`, `purify_worker.py` | Protected audio after DeepFilterNet, EnCodec and Vocos, then cloned (not yet run) |
| `experiments/colab_many_speakers_eval.ipynb` | The OpenVoice-only attack on 50 LibriSpeech and 50 VCTK speakers, three cloning seeds (not yet run) |
| `experiments/colab_openvoice_paper_eval.ipynb` | Gradient sizes on all 32 clips, the OpenVoice + CAM++ attack at equal iterations, and speaker-level intervals (not yet run) |
| `experiments/colab_defence_benchmark_eval.ipynb` | Four defences on 40 new speakers from LibriSpeech and VCTK, against matched and white noise, on OpenVoice, XTTS and F5 (not yet run) |
| `experiments/colab_ambient_sound_eval.ipynb` | Ordinary rain, music and babble mixed in at 17 dB, against white noise, on OpenVoice, XTTS and F5 (not yet run) |
| `experiments/evalkit.py`, `clone_worker.py`, `judge_campplus.py` | Shared matched noise, cloning, judging and statistics for the five notebooks above |
| `experiments/colab_safespeech_eval.ipynb` | Earlier SafeSpeech-only test on XTTS. Never run; replaced by `colab_published_defences_eval.ipynb` |

### Licences

- XTTS-v2 weights are non-commercial (CPML) and F5-TTS weights are CC-BY-NC-4.0. The XTTS and F5 attacks are research tools for measuring protection. They are not part of `attacks/` or the Silsila serving path.
- OpenVoice v2 (MIT) and CosyVoice 2's CAM++ (Apache-2.0) are commercially usable, so the attacks on them, including the OpenVoice-only one, are the ones that could ship.
- SafeSpeech's own code is MIT, but its repo includes BERT-VITS2 under AGPL-3.0, and those model weights have no stated licence. No SafeSpeech code enters this repo; the notebooks clone it separately.
- AntiFake was published under MIT, and its LICENSE file was deleted on 30 May 2024 with no replacement. The notebook uses the last commit that carries it (`a4a154a`), and none of its code enters this repo. Its YourTTS encoder is CC BY-NC-ND 4.0. Ask the authors before publishing with it.

---

## Original benchmark (white-box, `main`)

Benchmarked on **LibriSpeech test-clean**, 5 speakers × 4 utterances each (RTX 5090, CUDA 12.8).

![Speaker Similarity Disruption](results/speaker_similarity.png)

Speaker cosine similarity is computed with ECAPA-TDNN, **the same model the embedding attacks optimise against**. Negative values mean the protected audio's ECAPA embedding points away from the original speaker. The branch's findings above show this does not carry over to real cloners or other speaker models.

### Quantitative Benchmark

| Attack | SNR (dB) ↑ | PESQ ↑ | STOI ↑ | ECAPA Speaker Sim ↓ | ECAPA fooled? (white-box) |
|---|---|---|---|---|---|
| **`combine` (ours)** | **22.21** | 1.702 | **0.959** | **−0.973** | Yes |
| `psychoacoustic_pgd` | 17.82 | 1.392 | 0.935 | −0.951 | Yes |
| `pgd_embedding` | 23.71 | 1.848 | 0.970 | −0.927 | Yes |
| `universal_pgd` | 20.92 | 1.711 | 0.969 | 0.587 | Partial |
| `mel_disruption` | 22.04 | 1.520 | 0.948 | 0.753 | Partial |
| `spectral_filter` | — | 1.342 | 0.717 | 0.791 | No |
| `asr_disruption` | — | 3.441 | 0.147† | 0.953 | ASR broken |

> †`asr_disruption` STOI of 0.147 is measured from Whisper's perspective — the speech is fully intelligible to humans (PESQ = 3.441) but transcription completely fails.
> `spectral_filter` and `asr_disruption` modify signal structure rather than adding small noise; SNR is not the relevant metric for them.

---

### Why `combine` beats individual attacks

The individual attacks target different architectural surfaces. Running them independently and stacking their outputs produces conflicting gradients that partially cancel. **`combine` runs a unified PGD loop that simultaneously minimizes all four loss surfaces** — finding a perturbation that sits at the intersection of all feasible regions, not just one.

```
L = w_emb · L_embedding   +   w_mel · L_mel   +   w_kl · L_KL   +   w_psy · L_psychoacoustic
```

The result: **speaker similarity −0.973** across all 5 speakers and 20 utterances, consistent to within ±0.01. The embedding is reliably flipped to the opposite side of identity space regardless of who's speaking.

---

### GoodNoise Pro: Adaptive Weight Selection *(proprietary)*

The open-source weights above (`w_emb=3.0, w_mel=1.0, w_kl=0.5, w_psy=0.8`) are strong defaults that work well broadly. **The real power of the combined attack comes from choosing weights adaptively per file**, based on:

- The speaker's fundamental frequency and vocal tract length
- Spectral density and harmonic richness of the voice
- Duration and phoneme distribution of the recording
- The target cloning architecture's dominant loss surface

This per-file weight selection algorithm is the core of **GoodNoise Pro** — our closed API. It extracts an audio fingerprint, routes it through a learned model that maps voice characteristics to optimal attack weights, and returns a configuration that maximizes disruption for that specific voice.

The open-source components (all six individual attacks + the combine framework) are available here. The adaptive weight optimizer is not.

> **API access:** [goodnoiseapp.com](https://goodnoiseapp.com) *(coming soon)*

---

### Spectrograms

![Spectrogram Grid](results/spectrogram_grid.png)

The `combine` attack subtly restructures high-frequency content (speaker-identity bands) while leaving phonetic structure (low/mid frequencies = intelligibility) visually intact.

---

### Waveforms and Perturbation Spectra

![Waveform Comparison](results/waveform_comparison.png)

Each attack's perturbation spectrum relative to clean. The `combine` perturbation (teal) is broadband and structured — it simultaneously disrupts multiple feature representations.

---

### Perturbation Analysis

![Perturbation Detail](results/perturbation_detail.png)

`pgd_embedding`, `psychoacoustic_pgd`, and `combine` compared. The combine perturbation has higher spectral coverage because it must satisfy multiple loss gradients at once. SNR = 23.4 dB — the perturbation is ~0.7% of peak amplitude.

---

## The Problem

AI voice-cloning systems (YourTTS, XTTS, StyleTTS2, F5-TTS, Tortoise, ElevenLabs, Azure) can clone a speaker's identity from 3–30 seconds of audio. Podcast RSS feeds, SoundCloud tracks, and YouTube videos are actively scraped to build training datasets without consent.

Traditional approaches (watermarking, DRM) don't prevent the model from *learning the voice* — they only help prove theft after the fact.

**Adversarial perturbation aims to disrupt the learning and inference process.** The goal is a protected file that:
- Sounds normal to human listeners
- Makes voice-cloning models fail, producing noise or the wrong identity
- Disrupts the speaker embeddings and conditioning that cloners rely on
- Can break the ASR transcription pipelines that power E2E cloning APIs

As the [research findings](#research-findings-ensemble-attack-branch) show, current attacks meet these goals only against the specific model they target, and with audible noise.

---

## Open-Source Attack Modules

The six individual attacks and the combined attack are freely available. Each targets a different part of the voice cloning stack.

### 1. `pgd_embedding` — PGD Speaker Embedding Attack

Runs PGD against ECAPA-TDNN speaker embeddings, driving the protected audio's identity vector to the opposite side of embedding space.

- Speaker Sim: **−0.927** | SNR = 23.7 dB | STOI = 0.970
- Based on: [AntiFake (CCS 2023)](https://dl.acm.org/doi/10.1145/3576915.3623209), [AttackVC (SLT 2021)](https://arxiv.org/abs/2005.08781)

### 2. `psychoacoustic_pgd` — Psychoacoustic-Masked PGD

Same objective as `pgd_embedding` but perturbation is constrained to lie within Bark-scale auditory masking thresholds. The noise is mathematically inaudible.

- Speaker Sim: **−0.951** | SNR = 17.8 dB (masked budget is larger)
- Based on: [VoiceGuard (IJCAI 2023)](https://www.ijcai.org/proceedings/2023/0535.pdf)

### 3. `mel_disruption` — Multi-Scale Mel Spectrogram Disruption

Maximizes L1 mel-spectrogram distance at 3 FFT scales simultaneously, plus a KL component that pushes mel toward Gaussian noise. Targets VITS, BERT-VITS2, and any mel-conditioned TTS.

- SNR = 22.0 dB | STOI = 0.948
- Based on: [SafeSpeech (USENIX 2025)](https://arxiv.org/abs/2504.09839), [CloneShield (arXiv 2505)](https://arxiv.org/abs/2505.19119)

### 4. `universal_pgd` — Universal (Corpus-Level) Perturbation

Learns a single delta across a speaker corpus. Train once on 10 clips → protect all future recordings instantly with zero per-file compute.

- SNR = 20.9 dB | STOI = 0.969
- Based on: [CloneShield MGDA (arXiv 2505.19119)](https://arxiv.org/abs/2505.19119)

### 5. `asr_disruption` — Whisper ASR Disruption

A universal adversarial prefix (0.64s) that causes Whisper to output only end-of-transcript tokens. Breaks the dominant E2E voice cloning architecture (ASR → LLM-TTS).

- Whisper STOI: **0.147** | PESQ = 3.441 (human listeners unaffected)
- Based on: [Muting Whisper (EMNLP 2024)](https://arxiv.org/abs/2405.06134)

### 6. `spectral_filter` — Noise-Free Spectral Filtering

No adversarial noise added. Selectively attenuates formant bands (500–3500 Hz) via STFT-domain filtering + reverberation. Immune to diffusion purification ([De-AntiFake, ICML 2025](https://arxiv.org/abs/2507.02606)).

- Based on: [ClearMask (ACM AsiaCCS 2025)](https://arxiv.org/abs/2508.17660)

### 7. `combine` - Joint Multi-Surface Attack

Runs one PGD optimization over speaker embeddings, multi-scale mel features, KL-to-noise pressure, and psychoacoustic masking. This is the recommended default when quality/runtime constraints allow it.

- Speaker Sim: **-0.973** | SNR = 22.2 dB | STOI = 0.959
- Uses the open-source fixed weights in `config/default.yaml`.
- On real XTTS-v2 clones scored by Resemblyzer, clone ID only drops from 0.95 to 0.78 (PESQ 1.86).

### 8. `ensemble` - Multi-Encoder Attack *(added on `ensemble-attack`)*

Attacks ECAPA, x-vector and WavLM at once. It starts from zero noise, uses a normalised-gradient optimiser with momentum, and either finds the smallest noise that reaches a target (adaptive mode) or holds an exact SNR (fixed-SNR mode).

- Adaptive: PESQ 3.86, segSNR 32.3 dB, close to inaudible, but XTTS clone ID only 0.95 → 0.91.
- 25 dB: same protection as `combine` with less damage (PESQ 2.11 vs 1.86).

---

## Robustness Against Adaptive Attackers

> These ratings are expected robustness based on the literature, not measurements. For measured results against real cloners, see stage B in the [research findings](#research-findings-ensemble-attack-branch).

| Attack | vs. Gaussian Denoising | vs. Diffusion Purification | vs. Speech Enhancement |
|---|---|---|---|
| `combine` | **High** | Low–Moderate | Low |
| `pgd_embedding` | Moderate | Low | Low |
| `psychoacoustic_pgd` | **High** (masked) | Low–Moderate | Low |
| `mel_disruption` | Moderate | Low | Low |
| `universal_pgd` | Moderate | Low | Low |
| `asr_disruption` | High (prefix) | Moderate | Moderate |
| `spectral_filter` | **Immune** | **Immune** | Moderate |

**Most robust combo:** `combine` + `spectral_filter` — the combine attack maximizes embedding disruption, spectral_filter provides purification-immune baseline. [De-AntiFake (ICML 2025)](https://arxiv.org/abs/2507.02606) showed diffusion purification defeats noise-only attacks — the spectral component cannot be purified away.

---

## Installation

```bash
pip install -r requirements.txt
```

GPU strongly recommended. Key dependencies: `torch`, `torchaudio`, `speechbrain` (~80 MB model auto-downloaded), `openai-whisper`, `pesq`, `pystoi`, `soundfile`, `scipy`.

---

## Usage

```bash
# Combined attack (recommended — best protection)
python run.py podcast_episode.wav --attack combine

# Single attacks
python run.py voice.wav --attack pgd_embedding
python run.py voice.wav --attack psychoacoustic_pgd

# Multiple attacks applied sequentially
python run.py voice.wav --attack combine spectral_filter

# Universal perturbation (train once, protect all future recordings)
python run.py new_episode.wav --attack universal_pgd --corpus ~/my_recordings/

# All options
python run.py input.wav --attack combine --output protected.wav --device cuda
```

---

## Silsila — the web service

`silsila/` wraps this repo as a web tool: upload audio, get it protected, and
verify both halves of the claim side by side — that a human hears no change,
and that the cloning model no longer recognises the voice.

```bash
pip install fastapi uvicorn python-multipart
python silsila/server.py          # http://127.0.0.1:8000
```

The speaker encoder loads **once** at startup (cold start ~4.8 s on a 5090), so
users never pay it. Jobs run one at a time through an explicit queue, and the
progress bar is driven by the attack's real PGD iteration count rather than a
timer. Every completed job appends a receipt to `experiments/silsila_ledger.jsonl`
containing the SHA-256 of the original **and** protected files, the attack
parameters, and the measured metrics — hashes only, never the audio.

### Measured runtime (`scripts/bench_runtime.py`, RTX 5090, warm model)

| audio duration | compute |
|---|---|
| 5 s | 3.6 s |
| 30 s | 5.1 s |
| 60 s | 8.5 s |
| 120 s | 18.4 s |

Marginal cost is ~0.13 s per second of audio for anything that fits in a single
chunk, so a 2-minute upload takes ~18 s. Protection quality is flat across that
range (speaker similarity −0.957 to −0.982 from 5 s to 120 s).

**Longer uploads are chunked and cost more.** GPU memory grows at ~37 MB per
audio-second, so a 10-minute file needs ~22 GB unchunked and would OOM the 16 GB
T4 in an AWS G4. Chunk size is therefore sized to the GPU present (~55% of free
memory, floor 60 s, ceiling 420 s), which bounds peak memory on any card.
Chunking costs throughput because smaller chunks under-utilise the device — see
[silsila/ROBUSTNESS.md](silsila/ROBUSTNESS.md) for the measured table, including
the honest note that protection weakens with length (−0.803 at 90 s to −0.620 at
600 s, all still far below the 0.25 cloning-failure threshold).

### Robustness

Protection survives all 12 real-world transforms tested — MP3 at every bitrate,
AAC, Opus, resampling, loudness normalisation, double re-encoding, and two
deliberate removal attempts. This was measured on ECAPA, the attacked model
itself, so it is a white-box result. See [silsila/ROBUSTNESS.md](silsila/ROBUSTNESS.md)
for the table, the control, and an honest list of what was not tested.

### Tests

```bash
python silsila/test_robustness.py   # does protection survive distribution?
python silsila/test_api.py          # formats, degenerate audio, abuse, queue
```

### Scope note

The pipeline resamples to 16 kHz mono, because the attacks target 16 kHz speech
models. That is correct for voice — podcasts, vocal stems, spoken word. A full
44.1 kHz stereo music mix comes back as 16 kHz mono, which is a real limitation
rather than a bug, and would need a band-split path to address.

## Benchmarking

```bash
# Download LibriSpeech test samples (streaming, no full download)
python scripts/fetch_samples.py

# Run full benchmark
python scripts/benchmark.py

# Generate figures
python scripts/visualize.py
```

---

## Configuration

All parameters in `config/default.yaml`. No new scripts needed.

```yaml
attacks:
  combine:
    eps: 0.012          # L-inf perturbation budget
    alpha: 0.0008       # PGD step size
    iterations: 200
    w_emb: 3.0          # speaker embedding weight
    w_mel: 1.0          # mel disruption weight
    w_kl:  0.5          # KL-toward-noise weight
    w_psy: 0.8          # psychoacoustic penalty weight
```

---

## Literature

| Paper | Venue | Technique |
|---|---|---|
| [AttackVC](https://arxiv.org/abs/2005.08781) | IEEE SLT 2021 | Foundational speaker encoder PGD |
| [AntiFake](https://dl.acm.org/doi/10.1145/3576915.3623209) | ACM CCS 2023 | Ensemble encoder attack |
| [VoiceGuard](https://www.ijcai.org/proceedings/2023/0535.pdf) | IJCAI 2023 | Psychoacoustic masking |
| [POP](https://arxiv.org/abs/2410.20742) | ACM LAMPS 2024 | TTS reconstruction loss poisoning |
| [SafeSpeech](https://arxiv.org/abs/2504.09839) | USENIX Security 2025 | mel + KL-toward-noise |
| [CloneShield](https://arxiv.org/abs/2505.19119) | arXiv 2025 | MGDA multi-objective universal |
| [VoiceCloak](https://arxiv.org/abs/2505.12332) | arXiv 2025 | Diffusion-model disruption |
| [RoVo](https://arxiv.org/abs/2505.12686) | arXiv 2025 | Codec-embedding perturbation |
| [ClearMask](https://arxiv.org/abs/2508.17660) | ACM AsiaCCS 2025 | Noise-free spectral filtering |
| [Muting Whisper](https://arxiv.org/abs/2405.06134) | EMNLP 2024 | Universal ASR adversarial prefix |
| [E2E-VGuard](https://arxiv.org/abs/2511.07099) | NeurIPS 2025 | LLM-TTS + ASR disruption |
| [De-AntiFake](https://arxiv.org/abs/2507.02606) | ICML 2025 | Diffusion purification vs. noise attacks |
| [HarmonyCloak](https://mosis.eecs.utk.edu/publications/meerza2024harmonycloak.pdf) | UTK 2024 | Music training poisoning |

---

## Project Structure

```
good-noise/
├── run.py                       <- canonical entry point
├── requirements.txt
├── config/
│   └── default.yaml             <- all experiment knobs
├── attacks/
│   ├── base.py
│   ├── pgd_embedding.py
│   ├── psychoacoustic_pgd.py
│   ├── mel_disruption.py
│   ├── universal_pgd.py
│   ├── asr_disruption.py
│   ├── spectral_filter.py
│   ├── combine.py               <- joint multi-surface attack
│   └── ensemble.py              <- ECAPA + x-vector + WavLM attack
├── models/
│   └── speaker_encoder.py
├── metrics/
│   └── audio_metrics.py
├── scripts/
│   ├── fetch_samples.py
│   ├── benchmark.py
│   └── visualize.py
├── results/                     <- benchmark figures
└── experiments/
    ├── ledger.jsonl
    ├── benchmark_summary.json
    ├── EXPERIMENTS.md
    ├── xtts_cond_attack.py      <- research-only attack on XTTS-v2 conditioning
    ├── open_cond_attack.py      <- OpenVoice v2 + CAM++ attack
    ├── f5_attack.py             <- research-only decoy attack on F5-TTS
    └── colab_*_eval.ipynb       <- Colab evaluation notebooks
```

---

## Ethical Scope

Built for **artists defending their own recordings**. Apply only to audio you own or have rights to protect. These attacks disrupt speaker-identity extraction — they do not enable impersonation.
