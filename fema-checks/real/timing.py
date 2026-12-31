"""Synthetic fixed-work timing of the unchanged compact training loop."""
import argparse
import csv
import math
import multiprocessing as mp
import os
from pathlib import Path
import time

for name in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.pop("FEMA_TRAIN_DEV", None)

import study as st
from study import torch, ts, require

FIELDS = ("block workers job rows first clear_seconds encrypted_seconds clear_steps "
          "encrypted_steps upload_bytes reply_bytes max_sum_error").split()


def fixture(job):
    gen = torch.Generator().manual_seed(62000 + job)
    x, y = [torch.randn((6000, 48), generator=gen) for _ in range(2)]
    labels = (torch.rand((6000, 23), generator=gen) < .2).double()
    torch.manual_seed(61000 + job)
    net = st.Fusion()
    require(sum(p.numel() for p in net.parameters()) == 3895, "model size")
    return net, (x, y, labels)


def pair(job, n, first, model, arrays, server, barrier, deadline):
    train = tuple(x[:n] for x in arrays)
    order = ("adaptive_clear", "adaptive")
    result = {}
    for arm in (order if first == "clear" else order[::-1]):
        barrier.wait(timeout=25)
        net, stats = st.fit(model, arm, train, 61000 + job, 0, server, deadline)
        require(all(torch.isfinite(p).all().item() for p in net.parameters()), "weights")
        require(stats["steps"] == 24 and math.isfinite(stats["seconds"]) and
                stats["seconds"] > 0, "fit")
        result[arm] = stats
    c, e = result["adaptive_clear"], result["adaptive"]
    require(c["encrypted_steps"] == c["upload_bytes"] == c["reply_bytes"] == c["sum_error"] == 0,
            "unexpected encrypted work")
    require(e["encrypted_steps"] == 24 and e["upload_bytes"] > e["reply_bytes"] > 0 and
            0 <= e["sum_error"] < 1e-5, "encrypted work")
    return [job, n, first, c["seconds"], e["seconds"], c["steps"], e["encrypted_steps"],
            e["upload_bytes"], e["reply_bytes"], e["sum_error"]]


def driver(block, count, rank, barrier, deadline, output):
    spawn = mp.get_context("spawn")
    ctx = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=8192,
                     coeff_mod_bit_sizes=[60, 40, 40, 60], n_threads=1)
    ctx.global_scale = 2**40
    key = ctx.secret_key()
    ctx.make_context_public()
    require(not ctx.is_private(), "context")
    public = ctx.serialize(save_public_key=True, save_secret_key=False,
                           save_galois_keys=False, save_relin_keys=False)
    parent, child = spawn.Pipe()
    process = spawn.Process(target=st.coordinator, args=(child, public), daemon=True)
    process.start()
    child.close()
    try:
        require(st.receive(parent) == "ready", "coordinator")
        server = (ctx, key, parent)
        repeat = block > 2
        sizes = (6000, 1800) if repeat else (1800, 6000)
        warm = fixture(100 + rank)
        for n in sizes:
            pair(100 + rank, n, "clear", *warm, server, barrier, deadline)
        for job in range(rank, 10, count):
            data = fixture(job)
            first = "clear" if (job < 5) != repeat else "encrypted"
            for n in sizes:
                record = pair(job, n, first, *data, server, barrier, deadline)
                output.send([block, count, *record])
        parent.send(None)
        process.join(5)
        require(process.exitcode == 0, "addition worker")
    except BaseException:
        barrier.abort()
        raise
    finally:
        if process.is_alive():
            process.terminate()
            process.join(3)
        parent.close()
        output.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    require((torch.__version__.split("+")[0], st.np.__version__, ts.__version__) ==
            ("2.16.0", "2.6.0", "0.3.18"), "versions")
    deadline = time.monotonic() + 235
    spawn = mp.get_context("spawn")
    with args.destination.open("x", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(FIELDS)
        for block, count in enumerate((1, 5, 5, 1), 1):
            barrier = spawn.Barrier(count)
            procs = []
            try:
                for rank in range(count):
                    reader, sender = spawn.Pipe(False)
                    args = (block, count, rank, barrier, deadline, sender)
                    proc = spawn.Process(target=driver, args=args)
                    proc.start()
                    sender.close()
                    procs.append((proc, reader))
                for _ in range(20 // count):
                    for proc, reader in procs:
                        require(reader.poll(max(0, deadline - time.monotonic())), "pair timeout")
                        writer.writerow(reader.recv())
                        out.flush()
                for proc, reader in procs:
                    proc.join(min(15, max(0, deadline - time.monotonic())))
                    require(proc.exitcode == 0, "training worker")
                print("Completed block", block, "workers", count, "pairs", 20, flush=True)
            finally:
                barrier.abort()
                for proc, reader in procs:
                    reader.close()
                    if proc.is_alive():
                        proc.terminate()
                        proc.join(3)


if __name__ == "__main__":
    main()
