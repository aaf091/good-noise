"""Learned clean-ups an attacker could run before cloning. Runs in its own environment.

    python experiments/purify_worker.py METHOD jobs.json

jobs.json is a list of {"in", "out"}; outputs are 16 kHz, the same length as the input.

- dfn: DeepFilterNet 3, a speech denoiser (MIT / Apache-2.0).
- encodec: a round trip through the EnCodec 24 kHz neural codec at 6 kbps
  (code MIT, weights CC-BY-NC-4.0: research only).
- vocos: rebuild the waveform from its mel spectrogram with the Vocos vocoder
  (MIT). Keeps what a mel spectrogram holds and discards the original phase.

None of these is a diffusion purifier or was built to defeat this attack, so
surviving them is necessary, not sufficient.
"""
import json
import os
import sys

import numpy as np
import soundfile as sf
import torch
import torchaudio

SR = 16000
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def rs(x, a, b):
    return x if a == b else torchaudio.functional.resample(x, a, b, lowpass_filter_width=64)


def dfn():
    from df.enhance import enhance, init_df
    model, state, _ = init_df(log_level="ERROR")
    sr = state.sr()
    return lambda x: rs(enhance(model, state, rs(x, SR, sr)), sr, SR)


def encodec(model=None):
    from encodec import EncodecModel
    model = (model or EncodecModel.encodec_model_24khz()).to(DEV).eval()
    model.set_target_bandwidth(6.0)

    def f(x):
        frames = model.encode(rs(x, SR, 24000).unsqueeze(0).to(DEV))
        return rs(model.decode(frames)[0].cpu(), 24000, SR)
    return f


def vocos(model=None):
    if model is None:
        from vocos import Vocos
        model = Vocos.from_pretrained("charactr/vocos-mel-24khz",
                                      revision="0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21")
    model = model.to(DEV).eval()
    return lambda x: rs(model.decode(model.feature_extractor(rs(x, SR, 24000).to(DEV))).cpu(), 24000, SR)


METHODS = {"dfn": dfn, "encodec": encodec, "vocos": vocos}


@torch.no_grad()
def main(method, jobs_json, fn=None):
    todo = [j for j in json.load(open(jobs_json)) if not os.path.exists(j["out"])]
    if not todo:
        print(f"{method}: all files ready"); return
    fn = fn or METHODS[method]()
    for n, j in enumerate(todo, 1):
        x, sr = sf.read(j["in"], dtype="float32")
        x = rs(torch.from_numpy(x).unsqueeze(0), sr, SR)
        y = fn(x).squeeze(0).numpy()
        y = np.pad(y, (0, max(0, x.shape[1] - len(y))))[: x.shape[1]]
        assert np.isfinite(y).all() and np.abs(y).max() > 1e-4, f"{method} returned unusable audio for {j['in']}"
        os.makedirs(os.path.dirname(j["out"]), exist_ok=True)
        sf.write(j["out"] + ".part", np.clip(y, -1, 1), SR, format="WAV", subtype="FLOAT")
        os.replace(j["out"] + ".part", j["out"])
        if n % 50 == 0 or n == len(todo):
            print(f"[{method} {n}/{len(todo)}]", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
