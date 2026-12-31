import hashlib
import subprocess as sp
import sys
import time
import wave
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from fetch import P, guard, path, rows

labels = ["ANG", "DIS", "FEA", "HAP", "NEU", "SAD"]
hz = np.linspace(0.0, 8000.0, 257)
edges = 700 * np.expm1(np.linspace(np.log1p(60 / 700), np.log1p(7600 / 700), 66))
a, b, c = (e[:, None] for e in (edges[:-2], edges[1:-1], edges[2:]))
bank = np.maximum(0, np.minimum((hz - a) / (b - a), (c - hz) / (c - b)))
assert np.all(bank.sum(axis=1) > 0)


def audio(x):
    frames = np.lib.stride_tricks.sliding_window_view(x, 400)[::160]
    p = np.abs(np.fft.rfft(frames * np.hanning(400), 512)) ** 2
    m = np.log(1e-9 + p @ bank.T)
    return np.r_[m.mean(0), m.std(0), np.abs(np.diff(m, axis=0)).mean(0)]


def video(frames):
    def pool(z):
        tiles = np.abs(z).reshape(-1, 6, 8, 8, 8).mean((2, 4)).reshape(-1, 48)
        return np.r_[tiles.mean(0), tiles.std(0)]

    return np.concatenate(
        [
            pool(np.diff(frames, axis=i, prepend=np.take(frames, [0], axis=i)))
            for i in (1, 2)
        ]
        + [pool(np.diff(frames, axis=0))]
    )


def extract(i):
    row = rows[i]
    wav, flv = (path(row["files"][ext][1]) for ext in ["wav", "flv"])
    for f in [wav, flv]:
        assert hashlib.sha256(f.read_bytes()).hexdigest() == f.name, "input hash"
    with wave.open(str(wav), "rb") as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 16000)
        raw = w.readframes(w.getnframes())
        assert len(raw) == w.getnframes() * 2
    x = np.frombuffer(raw, dtype="<i2").astype(float) / 32768
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-threads",
        "1",
        "-filter_threads",
        "1",
        "-i",
        str(flv),
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-vf",
        "fps=8,scale=64:48:flags=area,format=gray",
        "-t",
        "11",
        "-f",
        "rawvideo",
        "-threads",
        "1",
        "pipe:1",
    ]
    proc = sp.run(cmd, capture_output=True, timeout=20)
    if proc.returncode:
        return "decode"
    y = (
        np.frombuffer(proc.stdout, dtype=np.uint8).reshape(-1, 48, 64).astype(float)
        / 255
    )
    if not (
        0.5 <= len(x) / 16000 <= 10
        and 0.5 <= len(y) / 8 <= 10
        and abs(len(x) / 16000 - len(y) / 8) <= 0.30
    ):
        return "duration"
    if x.std() < 1e-6 or y.std() < 1e-6 or not np.diff(y, axis=0).any():
        return "empty"
    aa, vv = audio(x), video(y)
    assert (
        aa.shape == (192,) and vv.shape == (288,) and np.isfinite(np.r_[aa, vv]).all()
    )
    return (
        aa,
        vv,
        hashlib.sha256(raw).hexdigest(),
        hashlib.sha256(proc.stdout).hexdigest(),
    )


def run(n):
    assert __debug__ and not P("features.npz").exists(), (
        "Use an empty working directory"
    )
    start = time.monotonic()
    deadline = time.time() + 3600
    keep, excluded = [], {}
    data = []
    with ThreadPoolExecutor(5) as ex:
        for left in range(0, n, 100):
            guard(deadline)
            for i, item in enumerate(
                ex.map(extract, range(left, min(n, left + 100))), left
            ):
                if isinstance(item, str):
                    excluded[i] = item
                else:
                    keep.append(i)
                    data.append(item)
            if left % 500 == 0 or left + 100 >= n:
                print(
                    "decoded",
                    len(data),
                    "excluded",
                    len(excluded),
                    "elapsed",
                    round(time.monotonic() - start, 2),
                )
            assert len(excluded) <= 362
    import collections
    import json

    print("exclusions", dict(collections.Counter(excluded.values())))
    assert n == 30 or n == len(rows)
    if n == 30:
        return
    P("excluded.json").write_text(json.dumps(excluded))
    for index in (2, 3):
        assert len({entry[index] for entry in data}) == len(data), "decoded duplicate"
    kept = [rows[i] for i in keep]
    fold = np.array([r["fold"] for r in kept])
    actors = np.array([int(r["key"].split("_")[0]) for r in kept])
    target = np.array([labels.index(r["label"]) for r in kept])
    assert len(data) >= 0.95 * 7442 and len(set(actors)) >= 90
    for k in range(5):
        mask = fold == k
        assert set(target[mask]) == set(range(6)) and not set(actors[mask]) & set(
            actors[~mask]
        )
        print(
            "fold",
            k,
            "actors",
            len(set(actors[mask])),
            "clips",
            mask.sum(),
            "counts",
            np.bincount(target[mask]).tolist(),
        )
    assert not P("features.npz").exists()
    np.savez(
        "staging.npz",
        audio=np.stack([r[0] for r in data]),
        video=np.stack([r[1] for r in data]),
        actors=actors,
        y=target,
        fold=fold,
        idx=np.array(keep),
    )
    P("staging.npz").rename("features.npz")
    print("features", hashlib.sha256(P("features.npz").read_bytes()).hexdigest())


if __name__ == "__main__":
    run(int(sys.argv[1]))
