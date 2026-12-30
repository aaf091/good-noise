"""Shared evaluation code for the notebooks that test real voice clones.

One place for what every run has to do the same way: matched noise, cloning
jobs, judge embeddings, and the statistics. The earlier notebooks each carry
their own copy; file names and embedding caches are compatible with theirs, so
finished work on Drive is reused.

Terms used in the tables:

- sim: mean cosine similarity between a clone and the speaker's held-out clips.
- ID: share of clones whose nearest speaker is the right one.
- accept: share of clones that pass a speaker-verification threshold, set at
  the equal error rate on clones of clean audio.
- matched noise: random-phase noise with the same magnitude spectrum, so the
  same loudness and colour, as the protection.
- noise share: how much of the protection's effect matched noise reproduces,
  (clean - noise) / (clean - protected) in similarity. 0 = all attack, 1 = all
  noise.

Confidence intervals resample speakers, not clips: two clips of one person are
not independent evidence.
"""
from __future__ import annotations

import json
import os
import zlib

import numpy as np
import soundfile as sf

SR = 16000
CLONE_DIR = {"xtts": "clones", "f5": "clones_f5", "openvoice": "clones_openvoice"}


def load_audio(path, sr=SR):
    x, r = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if r != sr:
        import torch
        import torchaudio
        x = torchaudio.functional.resample(torch.from_numpy(x), r, sr).numpy()
    return x


def write_audio(path, x, sr=SR):
    """Write to a temporary name first, so an interrupted run never leaves a half-written file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sf.write(path + ".part", np.asarray(x, dtype=np.float32), sr, format="WAV", subtype="FLOAT")
    os.replace(path + ".part", path)


def noise_like(clean, protected, seed):
    """clean + random-phase noise with the same magnitude spectrum as protected - clean."""
    n = min(len(clean), len(protected))
    spec = np.fft.rfft((protected[:n] - clean[:n]).astype(np.float64))
    phase = np.exp(1j * np.random.default_rng(seed).uniform(0, 2 * np.pi, spec.shape))
    phase[0] = 1.0
    if n % 2 == 0:
        phase[-1] = 1.0
    noise = np.fft.irfft(np.abs(spec) * phase, n=n)
    return np.clip(clean[:n] + noise, -1.0, 1.0).astype(np.float32)


def snr_db(clean, other):
    n = min(len(clean), len(other))
    c, d = clean[:n].astype(np.float64), other[:n].astype(np.float64) - clean[:n]
    return float(10 * np.log10((c ** 2).mean() / max((d ** 2).mean(), 1e-12)))


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / max(np.linalg.norm(v), 1e-12)


def eer_threshold(genuine, impostor):
    """(threshold, equal error rate) of a verifier that accepts scores at or above the threshold."""
    g, i = np.asarray(genuine), np.asarray(impostor)
    ts = np.unique(np.concatenate([g, i]))
    t = min(ts, key=lambda t: abs((g < t).mean() - (i >= t).mean()))
    return float(t), float(((g < t).mean() + (i >= t).mean()) / 2)


class Study:
    """Clips, clones and judge scores for one work folder.

    refs, held: lists of {"id", "spk", ...}; refs are cloned, held clips define each speaker.
    clean, protected: functions giving file paths, clean(item) and protected(item, condition).
    texts: sentences to clone. seeds: None keeps the earlier notebooks' names and seeds
    (1000 + sentence number, one clone each); a list makes one clone per seed.
    embed: function (judge, [paths]) -> list of vectors. Results are cached under work/embeddings.
    """

    def __init__(self, work, refs, held, clean, protected, texts, judges, embed, seeds=None):
        self.work, self.refs, self.held = work, refs, held
        self.clean, self.protected = clean, protected
        self.texts, self.judges, self.embed_fn, self.seeds = texts, list(judges), embed, seeds
        self.spks = sorted({h["spk"] for h in held})
        assert {r["spk"] for r in refs} <= set(self.spks), "every reference speaker needs held-out clips"
        self.vec = {j: {} for j in self.judges}
        self.scores, self.accept, self.threshold = {}, {}, {}

    # ---- files
    def source(self, it, cond):
        return self.clean(it) if cond == "clean_ref" else self.protected(it, cond)

    def ready(self, cond):
        return all(os.path.exists(self.source(it, cond)) for it in self.refs)

    def make_noise(self, cond, base=None):
        """Matched noise for a protected condition.

        base: what the protection was added to, if not the clean clip itself: a condition
        name, or a function from item to path.
        """
        out = f"noise_like_{cond}"
        for it in self.refs:
            p = self.protected(it, out)
            if not os.path.exists(p):
                src = base(it) if callable(base) else self.source(it, base or "clean_ref")
                c, sr = sf.read(src, dtype="float32")
                a, sr2 = sf.read(self.protected(it, cond), dtype="float32")
                assert sr == sr2, f"{cond}: protected audio is at {sr2} Hz but its clean version at {sr} Hz"
                assert abs(len(c) - len(a)) <= sr // 20, f"{cond}/{it['id']}: lengths differ ({len(a)} vs {len(c)})"
                write_audio(p, noise_like(c, a, zlib.crc32(f"{out}/{it['id']}".encode())), sr)
        return out

    def clone_jobs(self, cloner, conds):
        jobs = []
        for it in self.refs:
            for k, text in enumerate(self.texts):
                for s in (self.seeds or [None]):
                    for cond in conds:
                        name = f"{it['id']}_t{k}" + ("" if s is None else f"_s{s}")
                        jobs.append({"cloner": cloner, "cond": cond, "id": it["id"], "spk": it["spk"], "k": k,
                                     "text": text, "seed": 1000 + k if s is None else 1000 * s + k,
                                     "ref": self.source(it, cond),
                                     "out": f"{self.work}/{CLONE_DIR[cloner]}/{cond}/{name}.wav"})
        return jobs

    # ---- judging
    def key(self, path):
        return os.path.relpath(path, self.work).replace("/", "__")

    def embed(self, paths):
        paths = list(dict.fromkeys(paths))
        for j in self.judges:
            cache = f"{self.work}/embeddings/{j}.npz"
            have = dict(np.load(cache)) if os.path.exists(cache) else {}
            todo = [p for p in paths if self.key(p) not in have]
            if todo:
                print(f"{j}: embedding {len(todo)} files", flush=True)
                vs = self.embed_fn(j, todo)
                assert len(vs) == len(todo)
                have.update({self.key(p): np.asarray(v, dtype=np.float32) for p, v in zip(todo, vs)})
                os.makedirs(os.path.dirname(cache), exist_ok=True)
                np.savez(cache + ".part.npz", **have)
                os.replace(cache + ".part.npz", cache)
            self.vec[j].update({p: unit(have[self.key(p)]) for p in paths})

    def score(self, cloner, jobs):
        """Fill in the scores of every condition in jobs. 'clean_ref' must be one of them."""
        conds = list(dict.fromkeys(j["cond"] for j in jobs))
        assert "clean_ref" in conds, "score() needs clones of the clean audio to set the verifier threshold"
        self.embed([self.clean(h) for h in self.held] + [j["out"] for j in jobs])
        for judge in self.judges:
            E = self.vec[judge]
            cent = np.stack([unit(np.mean([E[self.clean(h)] for h in self.held if h["spk"] == s], axis=0))
                             for s in self.spks])
            at = {s: i for i, s in enumerate(self.spks)}
            rows = {}
            for j in jobs:
                v = E[j["out"]]
                to_all = cent @ v
                own = at[j["spk"]]
                sim = np.mean([v @ E[self.clean(h)] for h in self.held if h["spk"] == j["spk"]])
                rows.setdefault(j["cond"], []).append(
                    (j["id"], j["spk"], float(sim), int(to_all.argmax() == own), float(to_all[own]),
                     np.delete(to_all, own)))
            clean = rows["clean_ref"]
            t, eer = eer_threshold([r[4] for r in clean], np.concatenate([r[5] for r in clean]))
            self.threshold[(judge, cloner)] = (t, eer)
            for cond in conds:
                per = {}
                for cid, spk, sim, hit, own, _ in rows[cond]:
                    per.setdefault(cid, (spk, [], [], []))
                    per[cid][1].append(sim); per[cid][2].append(hit); per[cid][3].append(own >= t)
                self.scores[(judge, cloner, cond)] = {
                    c: (p[0], float(np.mean(p[1])), float(np.mean(p[2])), float(np.mean(p[3]))) for c, p in per.items()}

    def mean(self, judge, cloner, cond, what="ID"):
        i = {"sim": 1, "ID": 2, "accept": 3}[what]
        return float(np.mean([v[i] for v in self.scores[(judge, cloner, cond)].values()]))

    # ---- statistics
    def _by_speaker(self, judge, cloner, conds):
        """(speakers, conditions) array of mean similarity."""
        S = [self.scores[(judge, cloner, c)] for c in conds]
        spk = {}
        for cid in S[0]:
            spk.setdefault(S[0][cid][0], []).append([s[cid][1] for s in S])
        return np.array([np.mean(v, axis=0) for _, v in sorted(spk.items())])

    def _boot(self, table, f, n=4000, seed=0):
        idx = np.random.default_rng(seed).integers(0, len(table), (n, len(table)))
        vals = f(table[idx].mean(axis=1))
        return [float(x) for x in np.nanpercentile(vals, [2.5, 97.5])]

    def drop(self, judge, cloner, cond, other):
        """How much further cond's clones are from the speaker than other's: (mean, low, high)."""
        t = self._by_speaker(judge, cloner, [cond, other])
        return (float((t[:, 1] - t[:, 0]).mean()), *self._boot(t, lambda m: m[:, 1] - m[:, 0]))

    def beats(self, cloner, cond, other, judges=None):
        """True if cond is clearly further from the speaker than other on at least 2/3 of the judges."""
        judges = judges or self.judges
        return sum(self.drop(j, cloner, cond, other)[1] > 0 for j in judges) >= np.ceil(2 * len(judges) / 3)

    def noise_share(self, judge, cloner, cond, noise, clean):
        """(share, low, high), or None if the protection has no clear effect to split."""
        if self.drop(judge, cloner, cond, clean)[1] <= 0:
            return None
        t = self._by_speaker(judge, cloner, [clean, noise, cond])

        def f(m):
            d = m[:, 0] - m[:, 2]
            return np.where(d > 1e-6, (m[:, 0] - m[:, 1]) / np.where(d > 1e-6, d, 1), np.nan)
        return (float(f(t.mean(axis=0, keepdims=True))[0]), *self._boot(t, f))

    def stops(self, cloner, cond, bar=0.40, judges=None):
        """True if clone ID is below the bar on at least 2/3 of the judges."""
        judges = judges or self.judges
        return sum(self.mean(j, cloner, cond, "ID") < bar for j in judges) >= np.ceil(2 * len(judges) / 3)


class Pooled(Study):
    """Several scored Studies read as one, e.g. two datasets. Each keeps its own line-up; speakers are pooled."""

    def __init__(self, studies):
        self.studies, self.judges = list(studies), studies[0].judges
        self.scores = {}
        for n, st in enumerate(self.studies):
            for key, per in st.scores.items():
                self.scores.setdefault(key, {}).update({(n, c): ((n, v[0]), *v[1:]) for c, v in per.items()})
        self.scores = {k: v for k, v in self.scores.items() if all(k in st.scores for st in self.studies)}


def audio_quality(clean, other):
    """SNR and wide-band PESQ of a 16 kHz pair of equal origin."""
    from pesq import pesq
    n = min(len(clean), len(other))
    try:
        p = float(pesq(SR, clean[:n], other[:n], "wb"))
    except Exception:            # PESQ gives up on some clips (no speech found)
        p = float("nan")
    return {"SNR dB": snr_db(clean, other), "PESQ": p}


def save_json(path, obj):
    with open(path + ".part", "w") as f:
        json.dump(obj, f, indent=1, default=float)
    os.replace(path + ".part", path)
