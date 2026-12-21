"""Research-only decoy attack on F5-TTS's in-context voice conditioning.

F5-TTS has no speaker encoder: it puts the reference's mel spectrogram in front of the sequence and
generates the rest with a flow-matching transformer. This attack adds fixed-SNR noise to the reference
so that, given the protected reference as its prompt, F5's predicted flow for the new speech points
towards a *decoy* voice (a different speaker) instead of the real one.

Each iteration costs one forward and backward pass, using F5's own training objective as the attack
loss:
    loss = || v(x_t, t, prompt = mel(ref + delta), text) - (decoy_mel - x0) ||^2   on the new frames
with t drawn from F5's sway-sampling schedule, fresh noise x0, a random sentence and a random crop.
The decoy's mel for each sentence is generated once by F5 itself from a decoy reference.

The reference goes through what F5 does to it: loudness raised to RMS 0.1 if quieter, 16 -> 24 kHz
resampling, F5's own mel extractor, and its 12 s cut (start-anchored crops).

F5-TTS's weights are CC-BY-NC-4.0: this script is for measuring protection only. It must never go into
the product or attacks/.

Usage (inside an environment with f5-tts installed):
    python f5_attack.py jobs.json log.json
Each job: {"id", "in", "out", "snr_db", "iterations", "ref_text", "decoy", "decoy_text"}.
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio

SR = 16000
F5_SR = 24000
HOP = 256
TARGET_RMS = 0.1
MAX_REF_SEC = 12.0

# Sentences used while attacking. Kept apart from the evaluation sentences, so the attack can't
# overfit to what is later cloned.
ATTACK_TEXTS = [
    "Please remember to water the plants and lock the back door before you leave tonight.",
    "The museum opens at nine, but the best exhibits are usually crowded by lunchtime.",
    "We should check the weather forecast before we decide where to go this weekend.",
    "He said the package would arrive on Tuesday, although nobody has seen it yet.",
]


def f5_ref_text(text):
    """F5 appends '. ' to the reference transcript (preprocess_ref_audio_text)."""
    text = text.strip()
    if not text.endswith(". ") and not text.endswith("。"):
        text = text + " " if text.endswith(".") else text + ". "
    return text


def sway_time(u, coef=-1.0):
    """F5's sway sampling of the time grid, applied to a uniform draw."""
    return u + coef * (torch.cos(torch.pi / 2 * u) - 1 + u)


class F5Surrogate:
    """The parts of F5-TTS that turn a 16 kHz reference into the model's prompt and velocity."""

    def __init__(self, cfm, device):
        from f5_tts.model.utils import convert_char_to_pinyin, list_str_to_idx
        self.cfm, self.device = cfm.eval(), device
        for p in self.cfm.parameters():
            p.requires_grad_(False)
        self.dtype = next(self.cfm.parameters()).dtype
        self._pinyin, self._idx = convert_char_to_pinyin, list_str_to_idx

    def wave24(self, x16):
        """(1, n) 16 kHz → (1, m) 24 kHz, loudness raised as F5 does (rms measured before resampling)."""
        rms = x16.pow(2).mean().sqrt()
        scale = torch.clamp(TARGET_RMS / rms.clamp_min(1e-8), min=1.0)
        return torchaudio.functional.resample(x16 * scale, SR, F5_SR)

    def mel(self, x16):
        """(1, n) 16 kHz → (1, frames, 100) float32 log-mel, F5's own extractor."""
        return self.cfm.mel_spec(self.wave24(x16).float()).permute(0, 2, 1).float()

    def text(self, s):
        return self._idx(self._pinyin([s]), self.cfm.vocab_char_map).to(self.device)

    @staticmethod
    def gen_frames(ref_samples16, ref_text, gen_text):
        """Number of new frames F5 generates (infer_batch_process's duration rule, speed 1)."""
        ref_len = math.ceil(ref_samples16 * F5_SR / SR) // HOP      # torchaudio rounds the length up
        speed = 0.3 if len(gen_text.encode("utf-8")) < 10 else 1.0
        return max(int(ref_len / len(ref_text.encode("utf-8")) * len(gen_text.encode("utf-8")) / speed), 8)

    def velocity(self, x_t, cond, text, t):
        return self.cfm.transformer(x=x_t.to(self.dtype), cond=cond.to(self.dtype), text=text,
                                    time=t.to(self.dtype), mask=None, drop_audio_cond=False,
                                    drop_text=False).float()     # F5's time embedding runs in the model's dtype

    @torch.no_grad()
    def generate(self, x16, ref_text, gen_text, gen_len, seed):
        """F5's own sampler (32 steps, CFG 2, sway -1); returns the new frames' mel, (gen_len, 100)."""
        cond_len = self.mel(x16).shape[1]
        torch.manual_seed(seed)
        out, _ = self.cfm.sample(cond=self.wave24(x16), text=[f5_ref_text(ref_text) + gen_text],
                                 duration=cond_len + gen_len, steps=32, cfg_strength=2.0,
                                 sway_sampling_coef=-1.0)
        return out[0, cond_len:cond_len + gen_len].float().clone()


def crop(n, rng, max_len=int(MAX_REF_SEC * SR)):
    """A start-anchored window like F5's 12 s cut, with a small random trim at each edge."""
    start = int(rng.uniform(0, 0.25) * SR)
    end = min(n, start + max_len) - int(rng.uniform(0, 0.25) * SR)
    if end - start < 2 * SR:
        return 0, min(n, max_len)
    return start, end


def text_part(text, start, end, n):
    """The part of the transcript a crop roughly covers (by character share)."""
    words = text.split()
    a, b = int(len(words) * start / n), max(int(round(len(words) * end / n)), 1)
    return " ".join(words[a:max(b, a + 1)])


class F5DecoyAttack:
    """Fixed-SNR attack: steer F5's flow for new speech, prompted by the protected reference, to a decoy."""

    def __init__(self, surrogate, snr_db=30.0, iterations=200, momentum=0.9, budget_step=0.1,
                 texts=ATTACK_TEXTS, eval_draws=4):
        self.s, self.snr_db, self.iterations = surrogate, float(snr_db), int(iterations)
        self.momentum, self.budget_step, self.texts, self.eval_draws = momentum, budget_step, texts, eval_draws
        self._decoy_cache = {}

    def decoy_targets(self, decoy_path, decoy_text):
        """The decoy speaker's F5 output for each attack sentence, cached per decoy."""
        if decoy_path not in self._decoy_cache:
            d, sr = sf.read(decoy_path, dtype="float32")
            assert sr == SR, f"{decoy_path}: expected 16 kHz"
            keep = min(len(d), int(MAX_REF_SEC * SR))       # F5 keeps at most the first 12 s
            text = text_part(decoy_text, 0, keep, len(d))
            d = torch.from_numpy(d[:keep]).unsqueeze(0).to(self.s.device)
            self._decoy_cache[decoy_path] = [
                self.s.generate(d, text, g, F5Surrogate.gen_frames(d.shape[1], f5_ref_text(text), g), seed=k)
                for k, g in enumerate(self.texts)]
        return self._decoy_cache[decoy_path]

    def _loss(self, x_adv, x_clean, ref_text, targets, draw):
        """Flow-matching loss towards the decoy for one (crop, sentence, t, x0) draw."""
        (a, b), k, u, seed = draw
        tt = f5_ref_text(text_part(ref_text, a, b, x_clean.shape[1]))
        gen = self.texts[k]
        cond_adv = self.s.mel(x_adv[:, a:b])
        with torch.no_grad():
            ref_clean = self.s.mel(x_clean[:, a:b])
        n_ref = ref_clean.shape[1]
        n_gen = F5Surrogate.gen_frames(b - a, tt, gen)
        target = F.interpolate(targets[k].T.unsqueeze(0), size=n_gen, mode="linear",
                               align_corners=False)[0].T                         # decoy, timed for this ref
        text = self.s.text(tt + gen)
        total = max(n_ref + n_gen, text.shape[1] + 1)
        x1 = torch.cat([ref_clean[0], target], 0)
        x1 = F.pad(x1, (0, 0, 0, total - x1.shape[0]))
        g = torch.Generator(device="cpu").manual_seed(seed)
        x0 = torch.randn(x1.shape, generator=g).to(x1.device)
        t = sway_time(torch.tensor(u, dtype=torch.float32)).to(x1.device)
        x_t = (1 - t) * x0 + t * x1
        cond = F.pad(cond_adv[0], (0, 0, 0, total - n_ref))
        v = self.s.velocity(x_t.unsqueeze(0), cond.unsqueeze(0), text, t.reshape(1))[0]
        span = slice(n_ref, n_ref + n_gen)
        return F.mse_loss(v[span], (x1 - x0)[span])

    def draws(self, n, rng, count):
        return [(crop(n, rng), int(rng.integers(len(self.texts))), float(rng.uniform(0, 1)),
                 int(rng.integers(1 << 30))) for _ in range(count)]

    def apply(self, x_np, ref_text, decoy_path, decoy_text, seed=0):
        """x_np: 16 kHz mono float array → (protected array, report)."""
        dev = self.s.device
        x = torch.from_numpy(np.asarray(x_np, dtype=np.float32)).unsqueeze(0).to(dev)
        targets = self.decoy_targets(decoy_path, decoy_text)
        rng = np.random.default_rng(seed)
        fixed = self.draws(x.shape[1], np.random.default_rng(seed + 1), self.eval_draws)

        def eval_loss(xa):
            with torch.no_grad():
                return float(np.mean([float(self._loss(xa, x, ref_text, targets, d)) for d in fixed]))

        loss_clean = eval_loss(x)
        budget = float(x.pow(2).mean().sqrt()) * 10 ** (-self.snr_db / 20)
        n = x.numel()
        delta = torch.zeros_like(x)
        velocity = torch.zeros_like(x)
        scale, skipped = 1024.0, 0           # loss scale: F5 runs in fp16 on a T4
        for _ in range(self.iterations):
            delta.requires_grad_(True)
            loss = self._loss((x + delta).clamp(-1.0, 1.0), x, ref_text, targets, self.draws(x.shape[1], rng, 1)[0])
            grad, = torch.autograd.grad(loss * scale, delta)
            if not torch.isfinite(grad).all():
                scale, skipped = scale / 4, skipped + 1
                delta = delta.detach()
                continue
            with torch.no_grad():
                g = grad * (n ** 0.5) / grad.norm().clamp_min(1e-12)
                velocity = self.momentum * velocity + g
                step = self.budget_step * budget
                # Minimise the loss: move against the gradient.
                delta = delta.detach() - step * velocity / velocity.pow(2).mean().sqrt().clamp_min(1e-12)
                rms = float(delta.pow(2).mean().sqrt())
                if rms > budget:
                    delta = delta * (budget / rms)
                delta = (x + delta).clamp(-1.0, 1.0) - x
        with torch.no_grad():
            prot = (x + delta).clamp(-1.0, 1.0)
            noise = prot - x
            # Reference point: white noise at the same level. The attack should beat it clearly.
            g = torch.Generator(device="cpu").manual_seed(seed)
            white = torch.randn(x.shape, generator=g).to(dev)
            noisy = (x + white * (noise.pow(2).mean().sqrt() / white.pow(2).mean().sqrt())).clamp(-1.0, 1.0)
            report = {
                "mode": f"f5 decoy fixed {self.snr_db:g} dB",
                "snr_db": float(10 * torch.log10(x.pow(2).mean() / noise.pow(2).mean().clamp_min(1e-12))),
                "loss_clean": loss_clean, "loss_protected": eval_loss(prot), "loss_white_noise": eval_loss(noisy),
                "skipped_steps": skipped, "decoy": os.path.basename(decoy_path),
            }
        return prot.squeeze(0).cpu().numpy(), report


def load_f5(device):
    from f5_tts.api import F5TTS
    return F5TTS(device=str(device)).ema_model


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("jobs")
    ap.add_argument("log")
    ap.add_argument("--checkpoint-activations", action="store_true",
                    help="recompute activations in the backward pass (less GPU memory, slower)")
    args = ap.parse_args(argv)

    jobs = json.load(open(args.jobs))
    log = json.load(open(args.log)) if os.path.exists(args.log) else {}
    todo = [j for j in jobs if not os.path.exists(j["out"])]
    if not todo:
        print("all protected files ready"); return
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfm = load_f5(dev)
    cfm.transformer.checkpoint_activations = args.checkpoint_activations
    surrogate = F5Surrogate(cfm, dev)
    attacks = {}
    for k, j in enumerate(todo, 1):
        t0 = time.time()
        snr = float(j["snr_db"])
        if snr not in attacks:
            attacks[snr] = F5DecoyAttack(surrogate, snr_db=snr, iterations=int(j.get("iterations", 200)))
        x, sr = sf.read(j["in"], dtype="float32")
        assert sr == SR and x.ndim == 1, f"{j['in']}: expected 16 kHz mono"
        random.seed(k); torch.manual_seed(k)
        prot, report = attacks[snr].apply(x, j["ref_text"], j["decoy"], j["decoy_text"], seed=len(x))
        sf.write(j["out"] + ".part", prot, SR, format="WAV", subtype="FLOAT")
        os.replace(j["out"] + ".part", j["out"])
        report["seconds"] = round(time.time() - t0, 1)
        log[j["id"] + f"@{snr:g}"] = report
        json.dump(log, open(args.log, "w"), indent=1)
        print(f"[{k}/{len(todo)}] {j['id']} @ {snr:g} dB  SNR {report['snr_db']:.1f}  "
              f"loss to decoy {report['loss_clean']:.3f} → {report['loss_protected']:.3f} "
              f"(noise {report['loss_white_noise']:.3f})  "
              f"decoy {report['decoy']}  ({report['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
