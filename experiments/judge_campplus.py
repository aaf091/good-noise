"""CAM++ speaker embeddings (CosyVoice 2's campplus.onnx, Apache-2.0), used as a judge.

    python experiments/judge_campplus.py campplus.onnx paths.json out.npz

A separate script because it needs onnxruntime and torchaudio's Kaldi fbanks,
which the cloners' environment already has. out.npz holds one array "v" in the
order of paths.json. Not a held-out judge for attacks that optimise against
CAM++ (the "open" conditions).
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evalkit import SR, load_audio  # noqa: E402


def main(onnx_path, paths_json, out):
    import onnxruntime
    import torchaudio.compliance.kaldi as kaldi
    sess = onnxruntime.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    vs = []
    for p in json.load(open(paths_json)):
        f = kaldi.fbank(torch.from_numpy(load_audio(p)).unsqueeze(0), num_mel_bins=80, dither=0, sample_frequency=SR)
        f = f - f.mean(dim=0, keepdim=True)
        vs.append(sess.run(None, {name: f.unsqueeze(0).numpy()})[0].reshape(-1))
    np.savez(out, v=np.stack(vs))


if __name__ == "__main__":
    main(*sys.argv[1:4])
