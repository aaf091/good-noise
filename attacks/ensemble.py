"""Ensemble attack: one perturbation that fools several speaker encoders at once.

Why this exists
---------------
`combine` optimises against a single ECAPA-TDNN checkpoint and drives its
similarity to about -0.97. The transfer evaluation
(experiments/colab_transfer_eval.ipynb) showed that this barely carries over:
WavLM-SV and Resemblyzer still identify most protected clips, and most XTTS
clones made from them. A perturbation tuned to one model's quirks doesn't
generalise.

What this does differently
--------------------------
1. Several encoders at once (default: ECAPA, x-vector, WavLM-SV), so the
   perturbation has to move what they agree on rather than one model's quirks.
   Evaluate on encoders that are NOT in this list.
2. Stop at "a stranger", not "the opposite person". Each encoder has a target
   similarity, ideally its average similarity between two different speakers
   (the notebook measures this). Pushing far past it only spends noise.
3. Two stages. Gradient steps run only while some encoder is still above its
   target. Once every encoder is below, the perturbation is shrunk instead, and
   the smallest perturbation that still met every target is kept.
4. Starts from zero and takes globally normalised gradient steps (with
   momentum), so samples with small gradients, such as near-silence, get small
   steps instead of full-size sign steps.

The mel and KL-to-noise terms from `combine` are deliberately left out: they
reward audible change without targeting identity.

Fixed-budget mode
-----------------
Set `snr_db` (e.g. 25) to spend a fixed amount of noise instead: the attack then
pushes every encoder as far down as it can while keeping the perturbation's
energy at exactly that SNR (an L2 ball). This is for experiments that compare
the attack against random noise of the same loudness.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .base import BaseAttack

SPEECHBRAIN_SOURCES = {
    "ecapa": "speechbrain/spkrec-ecapa-voxceleb",
    "xvector": "speechbrain/spkrec-xvect-voxceleb",
    "resnet": "speechbrain/spkrec-resnet-voxceleb",
}
HF_XVECTOR_SOURCES = {
    "wavlm": "microsoft/wavlm-base-plus-sv",
    "unispeech_sat": "microsoft/unispeech-sat-base-plus-sv",
}

# Rough fallbacks only. A target should be the encoder's mean cosine similarity
# between two *different* speakers; the evaluation notebook measures it on
# calibration speakers and passes it in through cfg["attacks"]["ensemble"]["targets"].
DEFAULT_TARGETS = {
    "ecapa": 0.25,
    "xvector": 0.85,
    "resnet": 0.25,
    "wavlm": 0.85,
    "unispeech_sat": 0.85,
}


def _sb_device(device: torch.device) -> str:
    if device.type == "cuda":
        return f"cuda:{device.index or 0}"
    return str(device)


class _SpeechBrainEncoder:
    """Differentiable wrapper around a SpeechBrain EncoderClassifier."""

    def __init__(self, source: str, device: torch.device):
        try:
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError:  # speechbrain < 1.0
            from speechbrain.pretrained import EncoderClassifier
        kwargs = {}
        try:
            from speechbrain.utils.fetching import LocalStrategy
            kwargs["local_strategy"] = LocalStrategy.COPY
        except ImportError:
            pass
        savedir = Path.home() / ".cache" / "good-noise" / source.split("/")[-1]
        self.model = EncoderClassifier.from_hparams(
            source=source, savedir=str(savedir),
            run_opts={"device": _sb_device(device)}, **kwargs)
        self.model.eval()
        for p in self.model.mods.parameters():
            p.requires_grad_(False)
        self.device = device

    def __call__(self, wav: torch.Tensor) -> torch.Tensor:
        lens = torch.ones(wav.shape[0], device=wav.device)
        return self.model.encode_batch(wav, wav_lens=lens).squeeze(1)


class _HFXVectorEncoder:
    """Differentiable wrapper around a transformers *ForXVector model.

    Both supported checkpoints use do_normalize=False, so the raw 16 kHz
    waveform is the model input and no feature extractor is needed.
    """

    def __init__(self, repo: str, device: torch.device):
        from huggingface_hub import snapshot_download
        from transformers import UniSpeechSatForXVector, WavLMForXVector

        # Download first and load from disk: some transformers/huggingface_hub
        # combinations crash probing for optional files the repo doesn't have.
        local = snapshot_download(repo)
        cls = WavLMForXVector if "wavlm" in repo else UniSpeechSatForXVector
        self.model = cls.from_pretrained(local).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def __call__(self, wav: torch.Tensor) -> torch.Tensor:
        mask = torch.ones_like(wav, dtype=torch.long)
        return self.model(input_values=wav, attention_mask=mask).embeddings


def build_encoder(name: str, device: torch.device):
    if name in SPEECHBRAIN_SOURCES:
        return _SpeechBrainEncoder(SPEECHBRAIN_SOURCES[name], device)
    if name in HF_XVECTOR_SOURCES:
        return _HFXVectorEncoder(HF_XVECTOR_SOURCES[name], device)
    raise ValueError(f"unknown encoder {name!r}; choose from "
                     f"{sorted(SPEECHBRAIN_SOURCES) + sorted(HF_XVECTOR_SOURCES)}")


class EnsembleAttack(BaseAttack):
    """Smallest perturbation that pushes every ensemble encoder below its target."""

    name = "ensemble"

    def __init__(self, cfg: Dict[str, Any], device: torch.device,
                 encoders: Optional[Dict[str, Any]] = None):
        super().__init__(cfg, device)
        e = cfg.get("attacks", {}).get("ensemble", {})
        self.eps = float(e.get("eps", 0.012))
        self.lr = float(e.get("lr", 0.0005))            # RMS size of one gradient step
        self.momentum = float(e.get("momentum", 0.9))
        self.iterations = int(e.get("iterations", 200))
        self.shrink = float(e.get("shrink", 0.95))      # scale applied once all targets are met
        self.margin = float(e.get("margin", 0.05))      # aim this far (relative) below each target
        self.verbose = bool(e.get("verbose", True))
        snr = e.get("snr_db")
        self.snr_db: Optional[float] = None if snr is None else float(snr)  # fixed-budget mode
        self.budget_step = float(e.get("budget_step", 0.1))  # step size as a fraction of the budget
        self.encoder_names: List[str] = list(e.get("encoders", ["ecapa", "xvector", "wavlm"]))
        self.targets: Dict[str, float] = {n: float(e.get("targets", {}).get(n, DEFAULT_TARGETS[n]))
                                          for n in self.encoder_names}
        # `encoders` lets callers (and tests) inject ready-made embedding functions.
        self.encoders = encoders if encoders is not None else {
            n: build_encoder(n, device) for n in self.encoder_names}
        self.last_report: Dict[str, Any] = {}

    @torch.no_grad()
    def embed_all(self, wav: torch.Tensor) -> Dict[str, torch.Tensor]:
        wav = self._ensure_2d(wav).to(self.device)
        return {n: F.normalize(self.encoders[n](wav), dim=-1) for n in self.encoder_names}

    def _similarities(self, x_adv: torch.Tensor, clean: Dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.stack([
            F.cosine_similarity(self.encoders[n](x_adv), clean[n], dim=-1).mean()
            for n in self.encoder_names])

    def apply(self, waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
        if sample_rate != 16000:
            raise ValueError("EnsembleAttack expects 16 kHz audio")
        x = self._ensure_2d(waveform).to(self.device).detach()
        clean = self.embed_all(x)
        names = self.encoder_names
        tgt = torch.tensor([self.targets[n] for n in names], device=self.device)
        if self.snr_db is not None:
            return self._apply_fixed_budget(waveform, x, clean, tgt)
        aim = tgt - self.margin * (1.0 - tgt)          # hinge point, slightly under target
        scale = (1.0 - aim).clamp_min(1e-3)            # makes encoders' hinge terms comparable

        delta = torch.zeros_like(x)
        velocity = torch.zeros_like(x)
        best_delta, best_rms = None, float("inf")
        first_success = None
        n = x.numel()

        for step in range(self.iterations):
            delta.requires_grad_(True)
            x_adv = (x + delta).clamp(-1.0, 1.0)
            sims = self._similarities(x_adv, clean)

            if bool((sims.detach() < tgt).all()):
                # Stage 2: every encoder is fooled. Keep the smallest such delta,
                # then shrink and let the gradient stage pull it back if needed.
                delta = delta.detach()
                rms = float(delta.pow(2).mean().sqrt())
                if rms < best_rms:
                    best_rms, best_delta = rms, delta.clone()
                if first_success is None:
                    first_success = step
                delta = delta * self.shrink
                continue

            # Stage 1: normalised gradient step on the encoders still above target.
            loss = (F.relu(sims - aim) / scale).sum()
            grad, = torch.autograd.grad(loss, delta)
            with torch.no_grad():
                g = grad * (n ** 0.5) / grad.norm().clamp_min(1e-12)   # RMS of g is 1
                velocity = self.momentum * velocity + g
                delta = delta.detach() - self.lr * velocity / velocity.pow(2).mean().sqrt().clamp_min(1e-12)
                delta = delta.clamp(-self.eps, self.eps)
                delta = (x + delta).clamp(-1.0, 1.0) - x

        success = best_delta is not None
        final = best_delta if success else delta.detach()
        return self._finish(waveform, x, final, clean, success, first_success)

    def _apply_fixed_budget(self, waveform, x, clean, tgt):
        """Minimise every encoder's similarity with the noise held at `snr_db`."""
        budget = float(x.pow(2).mean().sqrt()) * 10 ** (-self.snr_db / 20)   # RMS of the noise
        scale = (1.0 - tgt).clamp_min(1e-3)    # puts encoders with high baseline similarity on par
        n = x.numel()
        delta = torch.zeros_like(x)
        velocity = torch.zeros_like(x)
        best_delta, best_loss = None, float("inf")
        for _ in range(self.iterations):
            delta.requires_grad_(True)
            sims = self._similarities((x + delta).clamp(-1.0, 1.0), clean)
            loss = ((sims - tgt) / scale).sum()
            if float(loss.detach()) < best_loss and float(delta.detach().pow(2).mean().sqrt()) > 0:
                best_loss, best_delta = float(loss.detach()), delta.detach().clone()
            grad, = torch.autograd.grad(loss, delta)
            with torch.no_grad():
                g = grad * (n ** 0.5) / grad.norm().clamp_min(1e-12)
                velocity = self.momentum * velocity + g
                step = self.budget_step * budget
                delta = delta.detach() - step * velocity / velocity.pow(2).mean().sqrt().clamp_min(1e-12)
                rms = float(delta.pow(2).mean().sqrt())
                if rms > budget:                       # project back onto the L2 ball
                    delta = delta * (budget / rms)
                delta = (x + delta).clamp(-1.0, 1.0) - x
        with torch.no_grad():                          # the last step was never scored
            last_loss = float(((self._similarities((x + delta).clamp(-1.0, 1.0), clean) - tgt) / scale).sum())
            final = delta if (best_delta is None or last_loss <= best_loss) else best_delta
            success = bool((self._similarities((x + final).clamp(-1.0, 1.0), clean) < tgt).all())
        return self._finish(waveform, x, final, clean, success, None)

    @torch.no_grad()
    def _finish(self, waveform, x, final, clean, success, first_success):
        names = self.encoder_names
        x_protected = (x + final).clamp(-1.0, 1.0)
        final_sims = self._similarities(x_protected, clean).tolist()
        self.last_report = {
            "success": success,
            "first_success_step": first_success,
            "mode": "adaptive" if self.snr_db is None else f"fixed {self.snr_db:g} dB",
            "snr_db": self._snr_db(x, x_protected),
            "delta_rms": float(final.pow(2).mean().sqrt()),
            "delta_peak": float(final.abs().max()),
            "similarity": dict(zip(names, [round(s, 4) for s in final_sims])),
            "targets": dict(self.targets),
        }
        if self.verbose:
            sims_txt = "  ".join(f"{k}={v:+.3f}(<{self.targets[k]:.2f})"
                                 for k, v in self.last_report["similarity"].items())
            print(f"  [ensemble {self.last_report['mode']}] "
                  f"{'met all targets' if success else 'DID NOT meet all targets'} "
                  f"| SNR={self.last_report['snr_db']:.1f} dB | {sims_txt}")

        return x_protected.squeeze(0) if waveform.dim() == 1 else x_protected
