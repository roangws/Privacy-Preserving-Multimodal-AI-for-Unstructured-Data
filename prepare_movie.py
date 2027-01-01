"""Prepare the private FEMA feature cache from a local MM-IMDb archive.

Requires Python 3.12 and NumPy. Converting an HDF5 file also requires h5py.
This script neither fetches media nor fits a model.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "local-pilot" / "input-checks.json"
TRAIN = 15_552
STOP = 18_160
DTYPES = {"imdb_ids": "|S7", "genres": "<i4", "features": "<f4", "vgg_features": "<f4"}


def check_arrays(arrays):
    reference = json.loads(MANIFEST.read_text())
    if set(arrays) != set(reference) or set(reference) != set(DTYPES):
        raise ValueError("Unexpected cache fields")
    for name, item in reference.items():
        a = arrays[name]
        if a.dtype.str != DTYPES[name] or list(a.shape) != item["shape"]:
            raise ValueError(f"Unexpected layout for {name}")
        if hashlib.sha256(a.tobytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Array differs from the reference for {name}")


def extract(source):
    import h5py

    with h5py.File(source, "r") as f:
        splits = {(r["split"].decode(), r["source"].decode()):
                  (int(r["start"]), int(r["stop"])) for r in f.attrs["split"]}
        for name in ("features", "vgg_features", "genres"):
            if splits["train", name] != (0, TRAIN) or splits["dev", name] != (TRAIN, STOP):
                raise ValueError(f"Incorrect training or development boundary for {name}")
        arrays = {k: f[k][:STOP] for k in DTYPES}
    check_arrays(arrays)
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local HDF5 file or an existing NPZ with --check")
    parser.add_argument("output", nargs="?", type=Path, help="New private NPZ path")
    parser.add_argument("--check", action="store_true", help="Only validate a saved cache")
    args = parser.parse_args()
    if args.check:
        if args.output is not None:
            parser.error("--check takes one existing cache")
        with np.load(args.source, allow_pickle=False) as cache:
            check_arrays(cache)
    else:
        if args.output is None or args.output.suffix != ".npz":
            parser.error("Provide a new .npz output path")
        arrays = extract(args.source)
        # Use owner-only permissions on POSIX and reject existing files.
        fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "wb") as output:
                np.savez(output, **arrays)
        except BaseException:
            args.output.unlink(missing_ok=True)
            raise
    print("PASS four MM-IMDb arrays, 15,552 training and 2,608 development rows")


if __name__ == "__main__":
    main()
