"""Research-only attack on XTTS-v2's own voice conditioning.

XTTS-v2 turns a reference recording into two things before it clones:

- a 512-d speaker embedding from its H/ASP ResNet speaker encoder (fed to the
  HiFi-GAN decoder), and
- 32 GPT conditioning latents (1024-d each) from its conditioning encoder and
  perceiver resampler, computed on 4-second chunks of the reference.

This script rebuilds that path differentiably, mirroring
`Xtts.get_conditioning_latents` in coqui-tts 0.29 (load at 22.05 kHz, keep
the first `max_ref_len` seconds, speaker embedding at 16 kHz, chunked mels for
the GPT latents), and pushes both outputs away from the clean recording's at a
fixed noise budget. The optimiser is the same as `attacks/ensemble.py`'s
fixed-SNR mode (normalised gradient, momentum, projection onto the L2 ball),
so results sit on the same loudness curve as the ensemble sweep.

XTTS only reads the first `max_ref_len` seconds of a reference. So that the
rest of a longer clip isn't left unprotected (and the noise isn't piled into
the first window), the loss also covers the clip's last window.

Licence: XTTS-v2's weights are under the Coqui Public Model License
(non-commercial). This is evaluation code for research. It is deliberately not
registered in `attacks/` and must not run in the product's serving path.

Usage (inside an environment with coqui-tts installed):
    COQUI_TOS_AGREED=1 python experiments/xtts_cond_attack.py jobs.json log.json
where jobs.json is a list of {"id", "in", "out", "snr_db"}; inputs are 16 kHz
mono wavs and outputs are written as 16 kHz float wavs.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio

XTTS_SR = 22050
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from speech_mask import speech_mask  # noqa: E402

SR = 16000
MIN_CHUNK_SEC = 0.33   # XTTS skips GPT chunks shorter than this


def _mel_cloning(wav, mel_norms):
    """`wav_to_mel_cloning` with the perceiver-resampler settings, on wav's device."""
    mel = torchaudio.transforms.MelSpectrogram(
        n_fft=2048, hop_length=256, win_length=1024, power=2, normalized=False,
        sample_rate=XTTS_SR, f_min=0, f_max=8000, n_mels=80, norm="slaney",
    ).to(wav.device)(wav)
    mel = torch.log(torch.clamp(mel, min=1e-5))
    return mel / mel_norms.to(wav.device).unsqueeze(0).unsqueeze(-1)


class XttsConditioning:
    """Differentiable copy of XTTS-v2's reference → (speaker embedding, GPT latents) path."""

    def __init__(self, model):
        model.eval()        # Xtts.eval() returns None, so don't chain it
        self.m = model
        for p in self.m.parameters():
            p.requires_grad_(False)
        assert self.m.args.gpt_use_perceiver_resampler, "expected XTTS-v2 (perceiver resampler)"
        cfg = self.m.config
        self.max_ref_sec = int(cfg.max_ref_len)
        self.cond_sec = int(cfg.gpt_cond_len)
        self.chunk_sec = int(cfg.gpt_cond_chunk_len)
        self.device = next(self.m.parameters()).device

    def window_len16(self):
        return self.max_ref_sec * SR

    def latents(self, x16):
        """x16: (1, T) at 16 kHz → speaker (1, 512), GPT latents (1, 1024, 32)."""
        a = torchaudio.functional.resample(x16, SR, XTTS_SR).clamp(-1.0, 1.0)
        a = a[:, : XTTS_SR * self.max_ref_sec]
        spk = self.m.hifigan_decoder.speaker_encoder.forward(
            torchaudio.functional.resample(a, XTTS_SR, SR), l2_norm=True)
        b = a[:, : XTTS_SR * self.cond_sec] if self.cond_sec > 0 else a
        styles = []
        for i in range(0, b.shape[1], XTTS_SR * self.chunk_sec):
            chunk = b[:, i: i + XTTS_SR * self.chunk_sec]
            if chunk.size(-1) < XTTS_SR * MIN_CHUNK_SEC:
                continue
            styles.append(self.m.gpt.get_style_emb(_mel_cloning(chunk, self.m.mel_stats), None))
        if not styles:
            raise RuntimeError("reference too short for XTTS")
        return spk, torch.stack(styles).mean(dim=0)

    @torch.no_grad()
    def official(self, path):
        """XTTS's own `get_conditioning_latents` on a file, with its synthesis settings."""
        gpt, spk = self.m.get_conditioning_latents(
            audio_path=path, gpt_cond_len=self.cond_sec, gpt_cond_chunk_len=self.chunk_sec,
            max_ref_length=self.max_ref_sec, sound_norm_refs=bool(self.m.config.sound_norm_refs))
        return spk.reshape(1, -1), gpt.transpose(1, 2)          # (1, 512), (1, 1024, 32)


def similarity(spk_a, gpt_a, spk_b, gpt_b):
    """(speaker cosine, mean per-latent cosine of the GPT latents)."""
    return (F.cosine_similarity(spk_a, spk_b, dim=-1).mean(),
            F.cosine_similarity(gpt_a, gpt_b, dim=1).mean())


class XttsCondAttack:
    """Fixed-SNR attack that lowers both XTTS conditioning similarities."""

    def __init__(self, model, snr_db=25.0, iterations=200, momentum=0.9, budget_step=0.1,
                 w_spk=1.0, w_gpt=1.0):
        self.cond = XttsConditioning(model)
        self.snr_db, self.iterations = float(snr_db), int(iterations)
        self.momentum, self.budget_step = float(momentum), float(budget_step)
        self.w_spk, self.w_gpt = float(w_spk), float(w_gpt)

    def _windows(self, n):
        w = self.cond.window_len16()
        return [(0, min(n, w))] + ([(n - w, n)] if n > w else [])

    def _sims(self, x, clean):
        """(windows, 2) tensor of [speaker, GPT] similarity to the clean latents."""
        rows = []
        for (s, e), (cs, cg) in zip(self._windows(x.shape[1]), clean):
            spk, gpt = self.cond.latents(x[:, s:e])
            rows.append(torch.stack(similarity(spk, gpt, cs, cg)))
        return torch.stack(rows)

    def _loss(self, sims):
        return (self.w_spk * sims[:, 0] + self.w_gpt * sims[:, 1]).mean()

    def apply(self, x_np, mask=None):
        """x_np: 16 kHz mono float array → (protected array, report).

        mask: optional per-sample weights in [0, 1] (see speech_mask.py). The noise is then
        mask * z, with the same overall SNR budget, so it stays where the mask allows.
        """
        dev = self.cond.device
        x = torch.from_numpy(np.asarray(x_np, dtype=np.float32)).unsqueeze(0).to(dev)
        with torch.no_grad():
            clean = [self.cond.latents(x[:, s:e]) for s, e in self._windows(x.shape[1])]
        budget = float(x.pow(2).mean().sqrt()) * 10 ** (-self.snr_db / 20)
        n = x.numel()
        m = (torch.ones_like(x) if mask is None else
             torch.from_numpy(np.asarray(mask, dtype=np.float32)[: x.shape[1]]).unsqueeze(0).to(x.device))
        m_rms = float(m.pow(2).mean().sqrt().clamp_min(1e-6))
        delta = torch.zeros_like(x)
        velocity = torch.zeros_like(x)
        best_delta, best_loss = None, float("inf")
        for _ in range(self.iterations):
            delta.requires_grad_(True)
            loss = self._loss(self._sims((x + m * delta).clamp(-1.0, 1.0), clean))
            if float(loss.detach()) < best_loss and float((m * delta.detach()).pow(2).mean().sqrt()) > 0:
                best_loss, best_delta = float(loss.detach()), delta.detach().clone()
            grad, = torch.autograd.grad(loss, delta)
            with torch.no_grad():
                g = grad * (n ** 0.5) / grad.norm().clamp_min(1e-12)
                velocity = self.momentum * velocity + g
                step = self.budget_step * budget / m_rms
                delta = delta.detach() - step * velocity / velocity.pow(2).mean().sqrt().clamp_min(1e-12)
                rms = float((m * delta).pow(2).mean().sqrt())
                if rms > budget:
                    delta = delta * (budget / rms)
                if mask is None:
                    delta = (x + delta).clamp(-1.0, 1.0) - x
        with torch.no_grad():
            last = float(self._loss(self._sims((x + m * delta).clamp(-1.0, 1.0), clean)))
            final = delta if (best_delta is None or last <= best_loss) else best_delta
            prot = (x + m * final).clamp(-1.0, 1.0)
            sims = self._sims(prot, clean)
            noise = prot - x
            report = {
                "mode": f"xtts fixed {self.snr_db:g} dB",
                "snr_db": float(10 * torch.log10(x.pow(2).mean() / noise.pow(2).mean().clamp_min(1e-12))),
                "replica_spk_sim": float(sims[0, 0]), "replica_gpt_sim": float(sims[0, 1]),
                "windows": len(clean), "loss": float(self._loss(sims)),
            }
        return prot.squeeze(0).cpu().numpy(), report


def load_xtts(device):
    from TTS.api import TTS
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
    return tts.synthesizer.tts_model


def main(jobs_path, log_path):
    jobs = json.load(open(jobs_path))
    log = json.load(open(log_path)) if os.path.exists(log_path) else {}
    todo = [j for j in jobs if not os.path.exists(j["out"])]
    if not todo:
        print("all protected files ready"); return
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_xtts(dev)
    attacks = {}
    checked = False
    for k, j in enumerate(todo, 1):
        t0 = time.time()
        snr = float(j["snr_db"])
        masked = j.get("mask") == "speech"
        assert j.get("mask") in (None, "speech"), f"unknown mask {j.get('mask')!r}"
        floor = float(j.get("mask_floor", 0.0)) if masked else 0.0
        tag = ("+speech" + (f"{floor:g}" if floor else "")) if masked else ""
        if snr not in attacks:
            attacks[snr] = XttsCondAttack(model, snr_db=snr, iterations=int(j.get("iterations", 200)))
        atk = attacks[snr]
        x, sr = sf.read(j["in"], dtype="float32")
        assert sr == SR and x.ndim == 1, f"{j['in']}: expected 16 kHz mono"
        if not checked:   # the replica must match XTTS's own conditioning on clean audio
            with torch.no_grad():
                rs, rg = atk.cond.latents(torch.from_numpy(x).unsqueeze(0).to(dev))
                os_, og = atk.cond.official(j["in"])
                s, g = similarity(rs, rg, os_, og)
            print(f"replica check vs XTTS's own path: speaker cos {float(s):.4f}, GPT cos {float(g):.4f}",
                  flush=True)
            assert float(s) > 0.99 and float(g) > 0.99, "differentiable replica doesn't match XTTS"
            checked = True
        prot, report = atk.apply(x, speech_mask(x, floor=floor) if masked else None)
        sf.write(j["out"] + ".part", prot, SR, format="WAV", subtype="FLOAT")
        os.replace(j["out"] + ".part", j["out"])
        cs, cg = atk.cond.official(j["in"])
        ps, pg = atk.cond.official(j["out"])
        s, g = similarity(ps, pg, cs, cg)
        report |= {"xtts_spk_sim": float(s), "xtts_gpt_sim": float(g), "seconds": round(time.time() - t0, 1)}
        report["mask"] = "speech" if masked else None
        report["mask_floor"] = floor
        log[j["id"] + f"@{snr:g}" + tag] = report
        json.dump(log, open(log_path, "w"), indent=1)
        print(f"[{k}/{len(todo)}] {j['id']} @ {snr:g} dB{(' speech-masked' + (f' (floor {floor:g})' if floor else '')) if masked else ''}  SNR {report['snr_db']:.1f}  "
              f"XTTS speaker sim {report['xtts_spk_sim']:+.3f}  GPT sim {report['xtts_gpt_sim']:+.3f}  "
              f"({report['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
