import hashlib
import json
import shutil
import subprocess as sp
import sys
import time
from pathlib import Path as P

rows = json.loads(P("manifest.json").read_text())
assert (
    hashlib.sha256(P("manifest.json").read_bytes()).hexdigest()
    == "5b06a0d71406ac81007c00b6a377e63b16e1545612f2d67c94ad811a10590929"
)


def path(oid):
    return P("source/.git/lfs/objects") / oid[:2] / oid[2:4] / oid


def guard(deadline):
    assert time.time() < deadline, "deadline"
    assert shutil.disk_usage(".").free > 15 * 1024**3
    s = sp.check_output(["pmset", "-g", "therm"]).decode()
    assert "No thermal warning" in s and "No performance warning" in s, s


def download(start, end, deadline):
    t = time.monotonic()
    for offset in range(start, end, 100):
        guard(deadline)
        files = [
            f
            for row in rows[offset : min(offset + 100, end)]
            for f in row["files"].values()
        ]
        missing = [n for n, oid in files if not path(oid).exists()]
        if missing:
            cmd = [
                "git",
                "-C",
                "source",
                "-c",
                "lfs.concurrenttransfers=5",
                "-c",
                "lfs.transfer.maxretries=2",
                "lfs",
                "fetch",
                "--include=" + ",".join(missing),
                "origin",
                "HEAD",
            ]
            res = sp.run(
                cmd, capture_output=True, timeout=min(220, deadline - time.time())
            )
            if res.returncode:
                print("Git LFS error", res.returncode, res.stderr.decode()[:130])
                raise SystemExit(1)
        assert all(
            hashlib.sha256(path(oid).read_bytes()).hexdigest() == oid
            for _, oid in files
        )
        print(
            "verified",
            offset + len(files) // 2,
            "pairs",
            sum(path(oid).stat().st_size for _, oid in files),
            "batch bytes",
            round(time.monotonic() - t, 2),
            "total s",
        )


if __name__ == "__main__":
    download(int(sys.argv[1]), int(sys.argv[2]), time.time() + float(sys.argv[3]))
