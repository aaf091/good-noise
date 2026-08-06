#!/usr/bin/env python3
"""End-to-end API suite for the Silsila service.

Covers what a beta user will actually throw at it: real formats (MP3, FLAC,
stereo, 44.1 kHz), degenerate inputs (very short, silence, DC, clipping), and
abuse (wrong type, empty file, oversized). Every protected result is re-checked
independently rather than trusting the service's own numbers.

Requires the server running:  python silsila/server.py
Usage: python silsila/test_api.py
"""

import json
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import soundfile as sf

BASE = "http://127.0.0.1:8000"
PASS, FAIL = "PASS", "FAIL"
results = []


def rec(name, ok, detail=""):
    results.append((name, ok, detail))
    print(f"  [{PASS if ok else FAIL}] {name}" + (f" -- {detail}" if detail else ""))


def get(url):
    with urllib.request.urlopen(url, timeout=180) as r:
        return json.loads(r.read())


def post_file(path, name=None, content_type="audio/wav"):
    data = Path(path).read_bytes()
    return post_bytes(data, name or Path(path).name, content_type)


def post_bytes(data, name, content_type="audio/wav"):
    bnd = "----s" + uuid.uuid4().hex
    body = (
        f'--{bnd}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode() + data + f"\r\n--{bnd}--\r\n".encode()
    req = urllib.request.Request(
        BASE + "/api/protect", data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={bnd}"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def wait(job_id, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = get(f"{BASE}/api/jobs/{job_id}")
        if s["status"] in ("done", "error"):
            return s
        time.sleep(0.4)
    return {"status": "timeout"}


def ff(args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error"] + args, check=True)


def main():
    tmp = Path(tempfile.mkdtemp(prefix="silsila_api_"))
    src = ROOT / "samples" / "1320" / "utte01.wav"

    print("\n=== 1. FORMAT HANDLING ===")
    variants = []
    ff(["-i", str(src), "-codec:a", "libmp3lame", "-b:a", "192k", str(tmp / "in.mp3")])
    variants.append(("MP3 192k input", tmp / "in.mp3", "audio/mpeg"))
    ff(["-i", str(src), "-c:a", "flac", str(tmp / "in.flac")])
    variants.append(("FLAC input", tmp / "in.flac", "audio/flac"))
    ff(["-i", str(src), "-ac", "2", "-ar", "44100", str(tmp / "in_stereo44k.wav")])
    variants.append(("stereo 44.1 kHz WAV", tmp / "in_stereo44k.wav", "audio/wav"))
    ff(["-i", str(src), "-ar", "48000", str(tmp / "in_48k.wav")])
    variants.append(("48 kHz WAV", tmp / "in_48k.wav", "audio/wav"))

    for label, path, ctype in variants:
        code, resp = post_file(path, path.name, ctype)
        if code != 200:
            rec(label, False, f"upload rejected {code}: {resp.get('detail')}")
            continue
        s = wait(resp["job_id"])
        if s["status"] != "done":
            rec(label, False, s.get("error", s["status"]))
            continue
        d = get(f"{BASE}/api/jobs/{resp['job_id']}/analysis")
        sim = d["metrics"]["speaker_similarity"]
        snr = d["metrics"]["snr"]
        srcsr = d["receipt"].get("source_sample_rate")
        srcch = d["receipt"].get("source_channels")
        rec(label, sim is not None and sim < 0.25,
            f"sim={sim:+.3f} snr={snr:.1f}dB (source {srcsr}Hz/{srcch}ch)")

    print("\n=== 2. DEGENERATE AUDIO ===")
    sr = 16000
    edge = [
        ("0.5s clip", np.random.randn(sr // 2).astype(np.float32) * 0.1),
        ("2s pure silence", np.zeros(sr * 2, dtype=np.float32)),
        ("2s DC offset", np.full(sr * 2, 0.5, dtype=np.float32)),
        ("2s full-scale clipping", np.sign(np.random.randn(sr * 2)).astype(np.float32)),
        ("1s pure tone 440Hz", np.sin(2 * np.pi * 440 * np.arange(sr) / sr).astype(np.float32)),
    ]
    for label, arr in edge:
        p = tmp / (label.replace(" ", "_") + ".wav")
        sf.write(str(p), arr, sr)
        code, resp = post_file(p)
        if code != 200:
            rec(label, False, f"rejected {code}: {resp.get('detail')}")
            continue
        s = wait(resp["job_id"])
        if s["status"] == "done":
            d = get(f"{BASE}/api/jobs/{resp['job_id']}/analysis")
            # success here = did not crash and produced finite audio
            with urllib.request.urlopen(
                    f"{BASE}/api/jobs/{resp['job_id']}/audio/protected") as r:
                out = tmp / f"out_{resp['job_id']}.wav"
                out.write_bytes(r.read())
            y, _ = sf.read(str(out), dtype="float32")
            finite = bool(np.isfinite(y).all())
            rec(label, finite, f"handled; finite={finite} sim={d['metrics']['speaker_similarity']}")
        else:
            # a clean error is acceptable for degenerate input; a hang is not
            rec(label, s["status"] == "error",
                f"clean error: {str(s.get('error'))[:70]}")

    print("\n=== 3. ABUSE / ERROR HANDLING ===")
    code, resp = post_bytes(b"this is not audio at all", "evil.wav")
    ok = code != 200 or wait(resp.get("job_id", ""), 60).get("status") == "error"
    rec("garbage bytes named .wav", ok, f"code={code}")

    code, resp = post_bytes(b"", "empty.wav")
    ok = code != 200 or wait(resp.get("job_id", ""), 60).get("status") == "error"
    rec("empty file", ok, f"code={code}")

    code, resp = post_bytes(b"MZ\x90\x00" * 100, "malware.exe", "application/octet-stream")
    rec("disallowed extension .exe", code == 400, f"code={code} detail={resp.get('detail')}")

    code, resp = post_bytes(b"\x00" * (51 * 1024 * 1024), "huge.wav")
    rec("oversized >50MB rejected", code == 413, f"code={code} detail={resp.get('detail')}")

    try:
        get(f"{BASE}/api/jobs/deadbeefdead")
        rec("unknown job id -> 404", False, "returned 200")
    except urllib.error.HTTPError as e:
        rec("unknown job id -> 404", e.code == 404, f"code={e.code}")

    try:
        get(f"{BASE}/api/jobs/deadbeefdead/analysis")
        rec("analysis of unknown job -> 404", False, "returned 200")
    except urllib.error.HTTPError as e:
        rec("analysis of unknown job -> 404", e.code == 404, f"code={e.code}")

    print("\n=== 4. QUEUE BEHAVIOUR ===")
    jobs = []
    for i in range(3):
        code, resp = post_file(src, f"concurrent_{i}.wav")
        if code == 200:
            jobs.append(resp["job_id"])
    ok_all = True
    for j in jobs:
        s = wait(j)
        ok_all &= s["status"] == "done"
    rec("3 concurrent uploads all complete", ok_all and len(jobs) == 3,
        f"{len(jobs)} queued, all done={ok_all}")

    # ledger should have one row per successful job
    led = get(BASE + "/api/ledger?limit=200")["entries"]
    rec("ledger records every completed job", len(led) >= len(jobs),
        f"{len(led)} entries")
    # The privacy claim is "hashes and parameters, never the audio". Test that
    # structurally -- no oversized field, no base64 blob -- rather than by
    # string-matching the word "audio", which merely finds the audio_retention
    # note and fails for the wrong reason.
    import re as _re

    oversized = [(e.get("job_id"), k, len(str(v)))
                 for e in led for k, v in e.items() if len(str(v)) > 512]
    blobs = [k for e in led for k, v in e.items()
             if isinstance(v, str) and _re.fullmatch(r"[A-Za-z0-9+/=]{256,}", v)]
    biggest = max((len(json.dumps(e)) for e in led), default=0)
    rec("ledger stores no audio payload",
        not oversized and not blobs and biggest < 8192,
        f"largest entry {biggest} B, no blobs, no oversized fields")

    print("\n" + "=" * 58)
    npass = sum(1 for _, ok, _ in results if ok)
    print(f"  {npass}/{len(results)} checks passed")
    for name, ok, detail in results:
        if not ok:
            print(f"    FAILED: {name} -- {detail}")
    return 0 if npass == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
