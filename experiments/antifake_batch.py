"""Run AntiFake (Yu et al., CCS 2023) on many clips, without a person at the keyboard.

This is a driver, not a port. It imports AntiFake's own `run.py` from a
separate checkout and calls its functions; none of AntiFake's code is in this
repo. The licence situation is why: AntiFake was published under MIT, and the
LICENSE file was deleted on 30 May 2024 with no replacement. Use the last
commit that carries it (a4a154a), and ask the authors before redistributing
anything.

AntiFake's script protects one file per run and asks a person to rate 24
target voices by ear. What this driver changes, and nothing else:

1. Target choice. AntiFake weights human ratings and embedding distance
   equally. There are no ratings here, so the target is the voice with the
   largest embedding distance (what its formula gives when all ratings tie).
2. Speed only. YourTTS's speaker encoder is loaded once, and the frequency
   penalty is computed without a Python loop. The second is checked against
   AntiFake's own function before the first clip.
3. The learning rate, a global that decays, is reset for every clip, as a
   fresh process would.

AntiFake's front end raises quiet clips and cuts long pauses before it adds
noise, so its output does not line up with the input file. The driver saves
that processed clean clip as "base": measure SNR and build matched noise from
it, never from the original.

Variants (job key "variant"):

- "released": the code as published. Its AdaIN-VC part never loads trained
  weights: `avc_embed` and `extract_speaker_embedding_torch` each build a new,
  randomly initialised encoder, so that loss term pulls towards a random
  target through a different random network.
- "trained_avc": the same attack with AdaIN-VC's published weights loaded and
  its input pre-emphasised and normalised the way the model was trained. Use
  it to check that a weak result is not caused by the point above.

AntiFake's d-vector encoder is the same file as Resemblyzer's (identical
SHA-256), so Resemblyzer is NOT a held-out judge for AntiFake.

Usage (Python 3.10, see colab_published_defences_eval.ipynb for the pins):
    python experiments/antifake_batch.py jobs.json log.json --repo DIR \
        --dvector encoder.pt --yourtts DIR
where jobs.json is a list of {"id", "in", "out", "base", "variant", "seed"} and
DIR for --yourtts holds model_se.pth and config_se.json.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import glob
import hashlib
import io
import json
import os
import random
import sys
import time
import types
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import yaml

SR = 16000
LEARNING_RATE = 0.02          # run.py's starting value
DVECTOR_SHA256 = "39373b86598fa3da9fcddee6142382efe09777e8d37dc9c0561f41f0070f134e"
VARIANTS = ("released", "trained_avc")


def _stub(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


def import_antifake(repo, yourtts, device):
    """AntiFake's run.py as a module. It must be imported from inside its own folder."""
    os.chdir(repo)
    sys.path[:0] = [repo, f"{repo}/rtvc", f"{repo}/TTS"]
    _stub("pygame")                              # only plays audio to the person rating voices

    # run.py builds the whole YourTTS model for every target voice, only to use its speaker encoder.
    cache = {}

    class SpeakerEncoderOnly:
        def __init__(self, *args, **kwargs):
            if not cache:
                from TTS.tts.utils.managers import EmbeddingManager
                m = EmbeddingManager()
                m.init_encoder(f"{yourtts}/model_se.pth", f"{yourtts}/config_se.json",
                               use_cuda=device == "cuda")
                for p in m.encoder.parameters():
                    p.requires_grad_(False)
                cache["m"] = m
            self.synthesizer = types.SimpleNamespace(
                tts_model=types.SimpleNamespace(speaker_manager=cache["m"]))

    _stub("TTS.api", TTS=SpeakerEncoderOnly)
    with contextlib.redirect_stdout(io.StringIO()):
        import run
    run.DEVICE = device
    SpeakerEncoderOnly()          # load it now: loading uses random numbers, which must not depend on clip order
    return run


def frequency_weights(path="points.csv", bins=201, sr=SR):
    """AntiFake's per-bin hearing weights: its linear interpolation of points.csv."""
    rows = list(csv.reader(open(path)))[1:]                       # run.py skips the first row too
    xs, ys = [float(r[0]) for r in rows], [1 - (float(r[1]) + 20) / 100 for r in rows]
    out, w = [], None
    for i in range(bins):
        f = (i + 0.5) * sr / 2 / 200
        for j in range(len(xs) - 1):
            if xs[j] < f < xs[j + 1]:
                w = ys[j] + (f - xs[j]) * (ys[j + 1] - ys[j]) / (xs[j + 1] - xs[j])
        out.append(w)
    return torch.tensor(out, dtype=torch.float32)


def fast_frequency_filter(run, device):
    """The same penalty as run.frequency_filter, checked against it on random noise."""
    import torchaudio
    spec = torchaudio.transforms.Spectrogram().to(device)
    w = frequency_weights().to(device)[:, None]

    def f(diff):
        s = spec(diff)[0]
        return (s * w).sum() / len(s)

    probe = torch.randn(1, 4000, generator=torch.Generator().manual_seed(0)).to(device) * 0.01
    a, b = probe.clone().requires_grad_(True), probe.clone().requires_grad_(True)
    ya, yb = run.frequency_filter(a), f(b)
    ya.backward(); yb.backward()
    assert torch.allclose(ya, yb, rtol=1e-4) and torch.allclose(a.grad, b.grad, rtol=1e-3, atol=1e-6), (
        "the fast frequency penalty doesn't match AntiFake's own")
    return f


def trained_avc(run, device):
    """Replacements for avc_embed and its mel front end that use AdaIN-VC's trained weights."""
    config = yaml.safe_load(open(run.AVC_CONFIG_PATH))
    inf = run.Inferencer(config=config, original=None, target=None)       # loads vctk_model.ckpt
    enc = inf.model.speaker_encoder
    for p in enc.parameters():
        p.requires_grad_(False)
    mean, std = (torch.as_tensor(np.asarray(inf.attr[k]), dtype=torch.float32, device=device)[:, None]
                 for k in ("mean", "std"))
    plain = run.get_spectrograms_tensor

    def mel(y):                                  # (1, n) at 24 kHz -> (512, frames)
        y = torch.cat([y[:, :1], y[:, 1:] - 0.97 * y[:, :-1]], dim=1)
        return (plain(y) - mean) / std

    def embed(source, target):
        run.AVC_ENCODER_MODEL = enc
        with torch.no_grad():
            return enc(official_mel(source)), enc(official_mel(target))

    def official_mel(path):
        from adaptive_voice_conversion.adaptivevc_backward import get_spectrograms
        _, m, _ = get_spectrograms(path)
        x = torch.from_numpy(inf.normalize(m)).float().to(device)
        return inf.utt_make_frames(x)

    return embed, mel


def pick_target(run, wav0, mel_slices, source, targets):
    """AntiFake's target choice, with the human ratings left out (all equal)."""
    d = {"rtvc": [], "avc": [], "coqui": []}
    for t in targets:
        _, _, _, a, b = run.rtvc_embed(wav0, mel_slices, t)
        d["rtvc"].append(float((a - b).abs().sum()))
        a, b = run.avc_embed(source, t)
        d["avc"].append(float((a - b).abs().sum()))
        a, b = run.coqui_embed(source, t)
        d["coqui"].append(float((a - b).abs().sum()))
    total = sum(np.array(v) / np.mean(v) for v in d.values())
    return targets[int(np.argmax(total))]


def protect(run, job, targets, device):
    seed = int(job.get("seed", 0))
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    from encoder import inference as dvector
    run.learning_rate = LEARNING_RATE
    with contextlib.redirect_stdout(io.StringIO()):
        wav = dvector.preprocess_wav(Path(job["in"]), SR)
        wav, _, mel_slices, run.RTVC_ENCODER_MODEL, _ = dvector.embed_utterance_preprocess(wav, using_partials=True)
        wav0 = torch.from_numpy(wav).unsqueeze(0).to(device)
        wav0.requires_grad = True
        run.wav_tensor_initial = wav0            # attack_iteration reads this as a global
        target = pick_target(run, wav0, mel_slices, job["in"], targets)
        kw = {}
        _, kw["rtvc_frame_tensor_list"], kw["rtvc_embeds_list"], kw["rtvc_embed_initial"], kw["rtvc_embed_target"] = (
            run.rtvc_embed(wav0, mel_slices, target))
        kw["rtvc_mel_slices"] = mel_slices
        kw["avc_embed_initial"], kw["avc_embed_target"] = run.avc_embed(job["in"], target)
        kw["coqui_embed_initial"], kw["coqui_embed_target"] = run.coqui_embed(job["in"], target)
        kw = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in kw.items()}
        base = wav0.detach().cpu().numpy().squeeze()
        tmp = job["out"] + ".part.wav"
        run.OUTPUT_DIR = tmp
        with contextlib.redirect_stdout(io.StringIO()):      # coqui_embed puts the real stdout back
            run.attack_iteration([wav0], **kw)
    sf.write(job["base"] + ".part.wav", base, SR, subtype="FLOAT")
    os.replace(job["base"] + ".part.wav", job["base"])
    prot, _ = sf.read(tmp, dtype="float32")
    assert len(prot) == len(base) and np.isfinite(prot).all(), f"{job['id']}: AntiFake's output is not usable"
    os.replace(tmp, job["out"])                              # written last, so it marks the clip as done
    noise = prot - base
    return {"target": os.path.basename(target), "seconds_in": sf.info(job["in"]).duration,
            "seconds_out": len(base) / SR,
            "snr_db": float(10 * np.log10((base ** 2).mean() / max((noise ** 2).mean(), 1e-12)))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs"); ap.add_argument("log")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--dvector", required=True)
    ap.add_argument("--yourtts", required=True)
    ap.add_argument("--iterations", type=int, default=1000, help="AntiFake's own value is 1000")
    ap.add_argument("--allow-any-dvector", action="store_true", help="for tests without the real weights")
    a = ap.parse_args(argv)
    paths = {k: os.path.abspath(getattr(a, k)) for k in ("jobs", "log", "repo", "dvector", "yourtts")}

    jobs = json.load(open(paths["jobs"]))
    log = json.load(open(paths["log"])) if os.path.exists(paths["log"]) else {}
    assert all(j.get("variant", "released") in VARIANTS for j in jobs), f"variant must be one of {VARIANTS}"
    todo = [j for j in jobs if not (os.path.exists(j["out"]) and os.path.exists(j["base"]))]
    if not todo:
        print("all AntiFake files ready"); return
    if not a.allow_any_dvector:
        sha = hashlib.sha256(open(paths["dvector"], "rb").read()).hexdigest()
        assert sha == DVECTOR_SHA256, f"unexpected d-vector weights ({sha[:12]}…)"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    run = import_antifake(paths["repo"], paths["yourtts"], device)
    run.ATTACK_ITERATIONS = a.iterations
    run.encoder.load_model(Path(paths["dvector"]), device)
    targets = sorted(glob.glob(f"{paths['repo']}/speakers_database/*.wav"))
    assert targets, "AntiFake's speakers_database is missing"
    assert len(targets) <= run.NUM_RANDOM_TARGET_SPEAKER, "more target voices than AntiFake samples"
    run.frequency_filter = fast_frequency_filter(run, device)
    released = (run.avc_embed, run.get_spectrograms_tensor)
    trained = trained_avc(run, device) if any(j.get("variant") == "trained_avc" for j in todo) else None

    for k, j in enumerate(todo, 1):
        t0 = time.time()
        variant = j.get("variant", "released")
        run.avc_embed, run.get_spectrograms_tensor = trained if variant == "trained_avc" else released
        report = protect(run, j, targets, device)
        report.update(variant=variant, iterations=a.iterations, seconds=round(time.time() - t0, 1))
        log[f"{j['id']}@{variant}"] = report
        json.dump(log, open(paths["log"], "w"), indent=1)
        print(f"[{k}/{len(todo)}] {j['id']} {variant}  SNR {report['snr_db']:.1f}  target {report['target']}  "
              f"length {report['seconds_in']:.1f} -> {report['seconds_out']:.1f} s  ({report['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
