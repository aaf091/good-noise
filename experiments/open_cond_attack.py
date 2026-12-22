"""Attack the voice conditioning of two openly licensed cloners, to test cross-cloner transfer.

The XTTS-conditioning attack (`xtts_cond_attack.py`) protects against XTTS-v2
very well, but it needs XTTS's non-commercial weights and it sees the cloner
it is scored on. This attack uses only commercially usable surrogates and is
scored on cloners it never sees (XTTS-v2 and F5-TTS):

- OpenVoice v2 (MIT): the tone-colour converter's reference encoder, a 256-d
  embedding from a linear spectrogram at 22.05 kHz. Mirrors
  `ToneColorConverter.extract_se`.
- CosyVoice 2 (Apache-2.0): its CAM++ speaker encoder (`campplus.onnx`,
  converted to PyTorch with onnx2torch), a 192-d embedding from 80-bin Kaldi
  fbanks with the mean removed. Mirrors `CosyVoiceFrontEnd._extract_spk_embedding`.

Both replicas are checked against the official code paths (OpenVoice's own
`extract_se`, ONNX Runtime for CAM++) on the first clip, and the run stops if
they differ.

The loss is the mean of both cosine similarities to the clean clip's
embeddings, over the whole clip and over its first and last 10 seconds (XTTS
reads the first 10 s, F5-TTS about 12 s). The optimiser is the same fixed-SNR
one as `attacks/ensemble.py` and `xtts_cond_attack.py`, so results sit on the
same loudness curve.

Usage (inside an environment with torch<2.9, torchaudio, librosa, onnx,
onnxruntime and onnx2torch):
    python experiments/open_cond_attack.py jobs.json log.json \
        --openvoice-repo DIR --openvoice-ckpt DIR --campplus FILE
where jobs.json is a list of {"id", "in", "out", "snr_db"}; inputs are 16 kHz
mono wavs and outputs are written as 16 kHz float wavs.

Optional job keys: "iterations"; "mask": "speech" and "mask_floor" (see
speech_mask.py); "eot": a list of clean-ups to optimise through, such as
["none", "mp3", "band8k"] (see cleanups.py; codecs need --ffmpeg);
"encoders": ["openvoice"] to attack OpenVoice alone, on the whole clip only (what
`extract_se` reads). Use that with "eot": CAM++'s gradient through MP3 is about
100 times the others and swamps the training (see eot_probe.py).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
import torchaudio.compliance.kaldi as kaldi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cleanups import view  # noqa: E402
from speech_mask import speech_mask  # noqa: E402

SR = 16000
OV_SR = 22050
WINDOW_SEC = 10


def load_tone_color_converter(repo, ckpt_dir, device):
    """OpenVoice's own ToneColorConverter, without its text front end or watermark.

    openvoice.api imports the text front end (only needed for its base TTS,
    with heavy English/Chinese dependencies), so a stub stands in for it.
    """
    if repo not in sys.path:
        sys.path.insert(0, repo)
    if "openvoice.text" not in sys.modules:
        stub = types.ModuleType("openvoice.text")
        stub.text_to_sequence = lambda *a, **k: []
        sys.modules["openvoice.text"] = stub
    from openvoice.api import OpenVoiceBaseClass, ToneColorConverter
    # ToneColorConverter(..., enable_watermark=False) crashes (it forwards the flag to its base
    # class), and the watermark needs wavmark, so build it the way its __init__ would, minus that.
    tcc = ToneColorConverter.__new__(ToneColorConverter)
    OpenVoiceBaseClass.__init__(tcc, f"{ckpt_dir}/config.json", device=str(device))
    tcc.watermark_model = None
    tcc.version = getattr(tcc.hps, "_version_", "v1")
    tcc.load_ckpt(f"{ckpt_dir}/checkpoint.pth")
    for p in tcc.model.parameters():
        p.requires_grad_(False)
    return tcc


class OpenVoiceSE:
    """Differentiable copy of ToneColorConverter.extract_se on one clip."""

    def __init__(self, tcc):
        from openvoice.mel_processing import spectrogram_torch
        self.tcc, self.hps, self.spec = tcc, tcc.hps, spectrogram_torch

    def __call__(self, x16):
        h = self.hps.data
        # OpenVoice loads with librosa (soxr). Its encoder is very sensitive to the empty band above
        # 8 kHz in upsampled 16 kHz audio, and torchaudio's default resampler leaks enough there to
        # drop the match to cos ~0.95. A long Kaiser filter matches librosa to cos > 0.999.
        y = torchaudio.functional.resample(
            x16, SR, h.sampling_rate, lowpass_filter_width=64, rolloff=0.9475937167399596,
            resampling_method="sinc_interp_kaiser", beta=14.769656459379492).clamp(-1.0, 1.0)
        s = self.spec(y, h.filter_length, h.sampling_rate, h.hop_length, h.win_length, center=False)
        # cuDNN's GRU has no backward pass in eval mode, so run the encoder without cuDNN.
        with torch.backends.cudnn.flags(enabled=False):
            return self.tcc.model.ref_enc(s.transpose(1, 2))          # (1, 256)

    @torch.no_grad()
    def official(self, path):
        return self.tcc.extract_se([path]).reshape(1, -1)


class CamPlusSE:
    """CosyVoice's CAM++ speaker embedding, in PyTorch, plus its ONNX original for checks."""

    def __init__(self, onnx_path, device):
        import onnx
        import onnx2torch
        import onnxruntime
        self.net = onnx2torch.convert(onnx.load(onnx_path)).eval().to(device)
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.sess = onnxruntime.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

    @staticmethod
    def _fbank(x16):
        f = kaldi.fbank(x16, num_mel_bins=80, dither=0, sample_frequency=SR)
        return f - f.mean(dim=0, keepdim=True)

    def __call__(self, x16):
        return self.net(self._fbank(x16).unsqueeze(0))                 # (1, 192)

    @torch.no_grad()
    def official(self, path):
        x, sr = sf.read(path, dtype="float32")
        assert sr == SR
        f = self._fbank(torch.from_numpy(x).unsqueeze(0))
        out = self.sess.run(None, {self.sess.get_inputs()[0].name: f.unsqueeze(0).numpy()})[0]
        return torch.from_numpy(out).reshape(1, -1)


class OpenCondAttack:
    """Fixed-SNR attack that lowers OpenVoice and CAM++ similarity to the clean clip."""

    def __init__(self, encoders, device, snr_db=30.0, iterations=200, momentum=0.9, budget_step=0.1,
                 whole_only=False):
        self.encoders, self.device = encoders, device        # {name: callable(x16) -> (1, d)}
        self.snr_db, self.iterations = float(snr_db), int(iterations)
        self.momentum, self.budget_step = float(momentum), float(budget_step)
        self.whole_only = bool(whole_only)                   # skip the first/last 10 s windows

    def windows(self, n):
        w = WINDOW_SEC * SR
        return [(0, n)] + ([(0, w), (n - w, n)] if n > w and not self.whole_only else [])

    def sims(self, x, clean):
        """(windows, encoders) tensor of cosine similarity to the clean embeddings."""
        rows = []
        for (s, e), ref in zip(self.windows(x.shape[1]), clean):
            rows.append(torch.stack([F.cosine_similarity(enc(x[:, s:e]), ref[name], dim=-1).mean()
                                     for name, enc in self.encoders.items()]))
        return torch.stack(rows)

    def apply(self, x_np, mask=None, views=None):
        """x_np: 16 kHz mono float array → (protected array, report).

        mask: optional per-sample weights in [0, 1] (see speech_mask.py). The noise is then
        mask * z, with the same overall SNR budget, so it stays where the mask allows.
        views: optional {name: function on (1, n) tensors}, clean-ups the noise must survive.
        Every step averages the loss over all of them (using one per step in turn converged to a
        clearly worse average in tests). Each is compared with the clean clip after the same
        clean-up, which is what a cloner would get.
        """
        x_np = np.asarray(x_np, dtype=np.float32)
        if (x_np == 0).mean() > 0.01:
            # Digital silence makes CAM++'s log-fbank gradients blow up there and swamp the step
            # direction. A seeded -80 dBFS dither (inaudible) gives it a floor, as recordings have.
            rng = np.random.default_rng(len(x_np))
            x_np = (x_np + rng.normal(0, 1e-4, x_np.shape)).astype(np.float32)
        x = torch.from_numpy(x_np).unsqueeze(0).to(self.device)
        with torch.no_grad():
            views = views or {"none": lambda t: t}
            clean = {}
            for v, fn in views.items():
                xv = fn(x)
                clean[v] = [{name: enc(xv[:, s:e]) for name, enc in self.encoders.items()}
                            for s, e in self.windows(x.shape[1])]

        def view_losses(y):
            return {v: float(self.sims(fn(y), clean[v]).mean()) for v, fn in views.items()}

        order = list(views)
        budget = float(x.pow(2).mean().sqrt()) * 10 ** (-self.snr_db / 20)
        n = x.numel()
        m = (torch.ones_like(x) if mask is None else
             torch.from_numpy(np.asarray(mask, dtype=np.float32)[: x.shape[1]]).unsqueeze(0).to(x.device))
        m_rms = float(m.pow(2).mean().sqrt().clamp_min(1e-6))
        delta = torch.zeros_like(x)
        velocity = torch.zeros_like(x)
        best_delta, best_loss = None, float("inf")
        for i in range(self.iterations):
            delta.requires_grad_(True)
            grad, current = torch.zeros_like(x), 0.0
            for v, fn in views.items():         # one backward pass per view, to keep memory flat
                loss = self.sims(fn((x + m * delta).clamp(-1.0, 1.0)), clean[v]).mean() / len(views)
                grad = grad + torch.autograd.grad(loss, delta)[0]
                current += float(loss.detach())
            if current < best_loss and float((m * delta.detach()).pow(2).mean().sqrt()) > 0:
                best_loss, best_delta = current, delta.detach().clone()
            if float(grad.norm()) == 0:         # similarity peaks at zero noise, so the first step can need a push
                grad = torch.randn(x.shape, generator=torch.Generator().manual_seed(i)).to(x.device)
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
            last = float(np.mean(list(view_losses((x + m * delta).clamp(-1.0, 1.0)).values())))
            final = delta if (best_delta is None or last <= best_loss) else best_delta
            prot = (x + m * final).clamp(-1.0, 1.0)
            sims = self.sims(views[order[0]](prot), clean[order[0]])
            noise = prot - x
            report = {
                "mode": f"open fixed {self.snr_db:g} dB",
                "snr_db": float(10 * torch.log10(x.pow(2).mean() / noise.pow(2).mean().clamp_min(1e-12))),
                "windows": len(clean[order[0]]), "loss": float(sims.mean()),
            }
            for k, name in enumerate(self.encoders):
                report[f"replica_{name}_sim"] = float(sims[0, k])
            if len(order) > 1:
                report["view_losses"] = view_losses(prot)
        return prot.squeeze(0).cpu().numpy(), report


def build(args, device):
    tcc = load_tone_color_converter(args.openvoice_repo, args.openvoice_ckpt, device)
    ov = OpenVoiceSE(tcc)
    cam = CamPlusSE(args.campplus, device)
    return {"openvoice": ov, "campplus": cam}


def check_replicas(encoders, path, device):
    """Each differentiable replica must match its official code path on a clean clip."""
    x, sr = sf.read(path, dtype="float32")
    xt = torch.from_numpy(x).unsqueeze(0).to(device)
    out = {}
    with torch.no_grad():
        for name, enc in encoders.items():
            out[name] = float(F.cosine_similarity(enc(xt).cpu(), enc.official(path).cpu(), dim=-1))
    print("replica check vs official paths: " + ", ".join(f"{k} cos {v:.4f}" for k, v in out.items()),
          flush=True)
    assert all(v > 0.99 for v in out.values()), "a differentiable replica doesn't match its official path"
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs"); ap.add_argument("log")
    ap.add_argument("--openvoice-repo", required=True)
    ap.add_argument("--openvoice-ckpt", required=True)
    ap.add_argument("--campplus", required=True)
    ap.add_argument("--ffmpeg", help="ffmpeg binary, needed for codecs in a job's \"eot\" list")
    args = ap.parse_args(argv)

    jobs = json.load(open(args.jobs))
    log = json.load(open(args.log)) if os.path.exists(args.log) else {}
    todo = [j for j in jobs if not os.path.exists(j["out"])]
    if not todo:
        print("all protected files ready"); return
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoders = build(args, dev)
    check_replicas(encoders, todo[0]["in"], dev)
    attacks = {}
    for k, j in enumerate(todo, 1):
        t0 = time.time()
        snr = float(j["snr_db"])
        masked = j.get("mask") == "speech"
        assert j.get("mask") in (None, "speech"), f"unknown mask {j.get('mask')!r}"
        floor = float(j.get("mask_floor", 0.0)) if masked else 0.0
        tag = ("+speech" + (f"{floor:g}" if floor else "")) if masked else ""
        eot = j.get("eot")
        tag += "+eot" if eot else ""
        names = tuple(j.get("encoders") or encoders)
        assert set(names) <= set(encoders), f"unknown encoders {names}, expected some of {tuple(encoders)}"
        subset = set(names) != set(encoders)
        tag += "+" + "+".join(names) + "-only" if subset else ""
        key = (snr, int(j.get("iterations", 200)), names)
        if key not in attacks:
            attacks[key] = OpenCondAttack({n: encoders[n] for n in names}, dev, snr_db=snr, iterations=key[1],
                                          whole_only=names == ("openvoice",))
        x, sr = sf.read(j["in"], dtype="float32")
        assert sr == SR and x.ndim == 1, f"{j['in']}: expected 16 kHz mono"
        prot, report = attacks[key].apply(x, speech_mask(x, floor=floor) if masked else None,
                                          {v: view(v, args.ffmpeg) for v in eot} if eot else None)
        sf.write(j["out"] + ".part", prot, SR, format="WAV", subtype="FLOAT")
        os.replace(j["out"] + ".part", j["out"])
        for name, enc in encoders.items():     # read back through the official code paths
            report[f"{name}_sim"] = float(F.cosine_similarity(
                enc.official(j["out"]).cpu(), enc.official(j["in"]).cpu(), dim=-1))
        report["seconds"] = round(time.time() - t0, 1)
        report["mask"] = "speech" if masked else None
        report["mask_floor"] = floor
        report["eot"] = eot
        report["encoders"] = list(names)
        log[j["id"] + f"@{snr:g}" + tag] = report
        json.dump(log, open(args.log, "w"), indent=1)
        print(f"[{k}/{len(todo)}] {j['id']} @ {snr:g} dB{(' speech-masked' + (f' (floor {floor:g})' if floor else '')) if masked else ''}  SNR {report['snr_db']:.1f}  "
              f"OpenVoice sim {report['openvoice_sim']:+.3f}  CAM++ sim {report['campplus_sim']:+.3f}  "
              + (("loss " + " ".join(f"{v} {l:+.2f}" for v, l in report["view_losses"].items()) + "  ")
                 if "view_losses" in report else "") + f"({report['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
