"""Why did training the OpenVoice attack through clean-ups fail, and which fix works?

`open_cond_attack.py` with an "eot" list sums the gradients of every clean-up and both
encoders. In the full run (colab_eot_eval.ipynb) that attack was weaker than the ordinary
one everywhere, even on untouched audio. The suspect is MP3: it empties the top bands, and
CAM++ works on log energies, so its gradient there is huge and swamps the rest.

For a few clips this script (1) measures the gradient of each clean-up and encoder, and
(2) runs the attack with several fixes and reports how far the voice embedding moves after
each clean-up. It scores embeddings, not clones, so it picks a candidate for a full run;
it doesn't prove protection.

Variants:
    ordinary   no clean-ups in training
    ordinary_ov  OpenVoice only, no clean-ups: the control for ov_only
    current    what the full run did: plain sum
    equal      every clean-up and encoder gets the same gradient size
    floor      a faint noise floor (-70 dBFS) after each clean-up, so no band is empty
    no_cam     the clean-ups see OpenVoice only; untouched audio still sees both
    ov_only    OpenVoice only, everywhere
    transfer   MP3's gradient passes through its estimated transfer function, not unchanged

Usage: python experiments/eot_probe.py jobs.json results.json (same model arguments as
open_cond_attack.py, plus --ffmpeg). jobs.json: a list of {"id", "in", "out_dir"} and
optionally "ordinary_file", an earlier 200-step ordinary attack to score as a reference.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cleanups import CODECS, NAMES, SR, clean_up, codec, view  # noqa: E402
import open_cond_attack as oca  # noqa: E402

TRAIN = ("none", "mp3", "band8k")
VARIANTS = ("ordinary", "ordinary_ov", "current", "equal", "floor", "no_cam", "ov_only", "transfer")
FLOOR = 10 ** (-70 / 20)


def transfer_view(name, x, ffmpeg):
    """Codec view whose backward pass is a zero-phase filter: the share of each frequency the codec keeps on x."""
    n = x.shape[1]
    w = torch.hann_window(1024, device=x.device)
    y = torch.from_numpy(codec(x.squeeze(0).cpu().numpy(), name, ffmpeg)).to(x.device)
    X, Y = (torch.stft(s, 1024, 256, window=w, return_complex=True) for s in (x.squeeze(0), y))
    h = ((X.conj() * Y).real.sum(-1) / X.abs().pow(2).sum(-1).clamp_min(1e-12)).clamp(0, 1)
    h = F.interpolate(h[None, None], size=n // 2 + 1, mode="linear", align_corners=True)[0, 0]

    def f(z):
        kept = torch.fft.irfft(torch.fft.rfft(z) * h, n=n)
        out = torch.from_numpy(codec(z.detach().squeeze(0).cpu().numpy(), name, ffmpeg)).unsqueeze(0).to(z.device)
        return kept + (out - kept).detach()
    return f


def plan(variant, x, encoders, ffmpeg):
    """[(view name, function, encoder names)] for a variant."""
    every, ov = list(encoders), [e for e in encoders if e != "campplus"]
    out = []
    for v in (("none",) if variant.startswith("ordinary") else TRAIN):
        fn = transfer_view(v, x, ffmpeg) if variant == "transfer" and v in CODECS else view(v, ffmpeg)
        if variant == "floor" and v != "none":
            hiss = FLOOR * torch.randn(x.shape, generator=torch.Generator().manual_seed(0)).to(x.device)
            fn = (lambda z, fn=fn, hiss=hiss: fn(z) + hiss)
        out.append((v, fn, ov if variant in ("ov_only", "ordinary_ov") or (variant == "no_cam" and v != "none") else every))
    return out


def attack(x, encoders, variant, ffmpeg, snr_db, iterations, momentum=0.9, budget_step=0.1):
    """The optimiser of OpenCondAttack.apply on the whole clip, with the variant's gradient rule."""
    terms = plan(variant, x, encoders, ffmpeg)
    with torch.no_grad():
        refs = [{e: encoders[e](fn(x)) for e in names} for _, fn, names in terms]

    def grad_and_loss(d):
        d = d.detach().requires_grad_(True)
        total, loss = torch.zeros_like(x), 0.0
        for (_, fn, names), ref in zip(terms, refs):
            z = fn((x + d).clamp(-1.0, 1.0))
            sims = [F.cosine_similarity(encoders[e](z), ref[e], dim=-1).mean() for e in names]
            if variant == "equal":
                for k, s in enumerate(sims):
                    g = torch.autograd.grad(s, d, retain_graph=k < len(sims) - 1)[0]
                    total = total + g / g.norm().clamp_min(1e-12)
            else:
                total = total + torch.autograd.grad(torch.stack(sims).mean() / len(terms), d)[0]
            loss += float(sum(s.detach() for s in sims)) / len(sims) / len(terms)
        return total, loss

    budget = float(x.pow(2).mean().sqrt()) * 10 ** (-snr_db / 20)
    n, delta, velocity = x.numel(), torch.zeros_like(x), torch.zeros_like(x)
    best, best_loss = None, float("inf")
    for i in range(iterations + 1):
        grad, loss = grad_and_loss(delta)       # the extra pass scores the last step
        if loss < best_loss and float(delta.norm()) > 0:
            best, best_loss = delta.clone(), loss
        if i == iterations:
            break
        if float(grad.norm()) == 0:             # similarity peaks at zero noise, so the first step needs a push
            grad = torch.randn(x.shape, generator=torch.Generator().manual_seed(i)).to(x.device)
        with torch.no_grad():
            velocity = momentum * velocity + grad * n ** 0.5 / grad.norm().clamp_min(1e-12)
            delta = delta - budget_step * budget * velocity / velocity.pow(2).mean().sqrt().clamp_min(1e-12)
            delta = delta * min(1.0, budget / max(float(delta.pow(2).mean().sqrt()), 1e-12))
            delta = (x + delta).clamp(-1.0, 1.0) - x
    return (x + best).clamp(-1.0, 1.0).squeeze(0).cpu().numpy()


def gradients(x, encoders, ffmpeg, snr_db):
    """Gradient size per clean-up and encoder, and its direction against the untouched audio's, near a random start."""
    noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(1)).to(x.device)
    start = noise * x.pow(2).mean().sqrt() * 10 ** (-snr_db / 20) / noise.pow(2).mean().sqrt()
    out = {}
    for e, enc in encoders.items():
        for v in TRAIN:
            fn, d = view(v, ffmpeg), start.clone().requires_grad_(True)
            with torch.no_grad():
                ref = enc(fn(x))
            g = torch.autograd.grad(F.cosine_similarity(enc(fn(x + d)), ref, dim=-1).mean(), d)[0]
            if v == "none":
                base = g
            power = torch.fft.rfft(g.squeeze(0)).abs().pow(2)
            bands = [float(b.sum() / power.sum()) for b in torch.tensor_split(power, 8)]     # shares of 0-1, 1-2, ... 7-8 kHz
            out[f"{e}|{v}"] = {"size vs none": float(g.norm() / base.norm()), "energy per kHz": bands,
                               "direction vs none": float(F.cosine_similarity(g, base).mean())}
    return out


@torch.no_grad()
def scores(x_np, p_np, encoders, ffmpeg, dev):
    """Similarity of protected to clean embeddings after the same clean-up: lower = the voice moved further."""
    t = lambda a: torch.from_numpy(np.asarray(a, dtype=np.float32)).unsqueeze(0).to(dev)
    out = {}
    for v in NAMES:
        a, b = t(clean_up(x_np, v, ffmpeg)), t(clean_up(p_np, v, ffmpeg))
        for e, enc in encoders.items():
            out[f"{e}|{v}"] = float(F.cosine_similarity(enc(a), enc(b), dim=-1).mean())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs"); ap.add_argument("results")
    ap.add_argument("--openvoice-repo", required=True)
    ap.add_argument("--openvoice-ckpt", required=True)
    ap.add_argument("--campplus", required=True)
    ap.add_argument("--ffmpeg", required=True)
    ap.add_argument("--snr", type=float, default=35.0)
    ap.add_argument("--iterations", type=int, default=100)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    ap.add_argument("--gradients-only", action="store_true", help="measure the gradients and run no attack")
    args = ap.parse_args(argv)
    if args.gradients_only:
        args.variants = []

    jobs = json.load(open(args.jobs))
    res = json.load(open(args.results)) if os.path.exists(args.results) else {}
    config = {"snr": args.snr, "iterations": args.iterations}
    assert res.setdefault("config", config) == config, "these results were made with other settings; use a new file"
    res.setdefault("gradients", {}); res.setdefault("scores", {})

    def save():
        json.dump(res, open(args.results + ".part", "w"), indent=1)
        os.replace(args.results + ".part", args.results)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoders = oca.build(args, dev)
    oca.check_replicas(encoders, jobs[0]["in"], dev)
    for j in jobs:
        x_np, sr = sf.read(j["in"], dtype="float32")
        assert sr == SR and x_np.ndim == 1, f"{j['in']}: expected 16 kHz mono"
        x = torch.from_numpy(x_np).unsqueeze(0).to(dev)
        if j["id"] not in res["gradients"]:
            res["gradients"][j["id"]] = gradients(x, encoders, args.ffmpeg, args.snr); save()
        print(f"{j['id']} gradient size vs untouched audio: " + "  ".join(
            f"{k} {g['size vs none']:.1f}x (direction {g['direction vs none']:+.2f})"
            for k, g in res["gradients"][j["id"]].items() if not k.endswith("|none")), flush=True)
        done = res["scores"].setdefault(j["id"], {})
        if j.get("ordinary_file") and "ordinary_200" not in done:
            done["ordinary_200"] = scores(x_np, sf.read(j["ordinary_file"], dtype="float32")[0], encoders, args.ffmpeg, dev)
            save()
        os.makedirs(j["out_dir"], exist_ok=True)
        for v in args.variants:
            if v in done:
                continue
            t0 = time.time()
            prot = attack(x, encoders, v, args.ffmpeg, args.snr, args.iterations)
            sf.write(f"{j['out_dir']}/{v}.wav", prot, SR, format="WAV", subtype="FLOAT")
            s = scores(x_np, prot, encoders, args.ffmpeg, dev)
            snr = 10 * np.log10((x_np ** 2).mean() / max(((prot - x_np) ** 2).mean(), 1e-20))
            s["snr"] = float(snr)      # above the target if the best step came before the budget was used up
            done[v] = s; save()
            print(f"  {v:11} OpenVoice sim " + "  ".join(f"{c} {s[f'openvoice|{c}']:+.2f}" for c in NAMES)
                  + f"  SNR {snr:.1f}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
