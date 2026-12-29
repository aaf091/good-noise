"""Make voice clones from a list of jobs. Runs inside a cloner's own environment.

    python experiments/clone_worker.py CLONER jobs.json [--openvoice-repo DIR --openvoice-ckpt DIR --sources FILE]

CLONER is xtts, openvoice or f5. jobs.json is what evalkit.Study.clone_jobs
returns. Clones that exist are skipped, so an interrupted run can be repeated.
OpenVoice converts a neutral recording, so it needs --sources, a JSON object
{"0": wav, "1": wav, ...} with one source clip per sentence number.
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import soundfile as sf


def xtts(_args):
    import torch
    from TTS.api import TTS
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cuda")
    sr = tts.synthesizer.output_sample_rate

    def clone(j, out):
        torch.manual_seed(j["seed"]); random.seed(j["seed"]); np.random.seed(j["seed"])
        wav = np.asarray(tts.tts(text=j["text"], speaker_wav=j["ref"], language="en"), dtype=np.float32)
        sf.write(out, wav, sr)
    return clone


def openvoice(args):
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from open_cond_attack import load_tone_color_converter
    tcc = load_tone_color_converter(args.openvoice_repo, args.openvoice_ckpt, "cuda")
    sources = json.load(open(args.sources))
    src_se = {k: tcc.extract_se([p]) for k, p in sources.items()}
    last = {}

    def clone(j, out):
        if last.get("ref") != j["ref"]:
            last.update(ref=j["ref"], se=tcc.extract_se([j["ref"]]))
        torch.manual_seed(j["seed"]); random.seed(j["seed"]); np.random.seed(j["seed"])
        k = str(j["k"])
        tcc.convert(audio_src_path=sources[k], src_se=src_se[k], tgt_se=last["se"], output_path=out, tau=0.3)
    return clone


def f5(_args):
    import tempfile
    from f5_tts.api import F5TTS
    model = F5TTS()
    quiet = lambda *a, **k: None
    tmp = tempfile.mkdtemp()

    def clone(j, out):
        # F5 transcribes the reference itself, as it would for an attacker who only has the audio.
        ref = f"{tmp}/ref.wav"
        x, sr = sf.read(j["ref"], dtype="float32")
        sf.write(ref, x, sr, subtype="PCM_16")
        model.infer(ref_file=ref, ref_text="", gen_text=j["text"], show_info=quiet, progress=None,
                    file_wave=out, seed=j["seed"])
    return clone


def main(argv=None, makers=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cloner", choices=["xtts", "openvoice", "f5"]); ap.add_argument("jobs")
    ap.add_argument("--openvoice-repo"); ap.add_argument("--openvoice-ckpt"); ap.add_argument("--sources")
    args = ap.parse_args(argv)
    todo = [j for j in json.load(open(args.jobs)) if not os.path.exists(j["out"])]
    if not todo:
        print(f"{args.cloner}: all clones ready"); return
    todo.sort(key=lambda j: j["ref"])            # one reference at a time
    for j in todo:
        os.makedirs(os.path.dirname(j["out"]), exist_ok=True)
    clone = (makers or {"xtts": xtts, "openvoice": openvoice, "f5": f5})[args.cloner](args)
    t0 = time.time()
    for n, j in enumerate(todo, 1):
        part = j["out"] + ".part.wav"
        clone(j, part)
        os.replace(part, j["out"])
        if n == 5 or n % 50 == 0 or n == len(todo):
            left = (time.time() - t0) / n * (len(todo) - n) / 60
            print(f"[{args.cloner} {n}/{len(todo)}] about {left:.0f} min left", flush=True)


if __name__ == "__main__":
    main()
