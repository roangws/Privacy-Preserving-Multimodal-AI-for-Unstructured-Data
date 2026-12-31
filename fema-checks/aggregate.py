"""New synthetic addition benchmark. Never reads examples, coefficients or stored keys."""
from pathlib import Path
from importlib.metadata import version
import multiprocessing as mp
import json
import hashlib
import time
import sys
import platform
import numpy as np
import tenseal as ts

LENGTHS = (4095, 4096, 4097, 8192, 8193, 32768)
CLIENTS = 10
WIDTH = 4096
ROOT = Path(__file__).resolve().parent

def require(ok, message):
    if not ok:
        raise ValueError(message)

def coordinator(conn, serialized_public_context):
    """A fresh spawned interpreter has no access to variables in the key holder."""
    try:
        public = ts.context_from(serialized_public_context, n_threads=1)
        require(not public.is_private() and public.has_public_key(), 'expected public context')
        conn.send('ready')
        while True:
            payloads = conn.recv()
            if payloads is None:
                return
            require(len(payloads) == CLIENTS, 'expected exactly ten packets')
            start = time.perf_counter_ns()
            total = ts.ckks_vector_from(public, payloads[0])
            for blob in payloads[1:]:
                total += ts.ckks_vector_from(public, blob)
            reply = total.serialize()
            conn.send((reply, time.perf_counter_ns() - start))
    finally:
        conn.close()

def receive(conn):
    if not conn.poll(12):
        raise TimeoutError('coordinator timeout')
    return conn.recv()

def trial(ctx, key, conn, x, seed):
    length = x.shape[1]
    start = time.perf_counter_ns()
    reference = x.sum(axis=0, dtype=np.float64)
    clear_ns = time.perf_counter_ns() - start
    start = time.perf_counter_ns()
    upload = reply_bytes = server_ns = 0
    result = []
    for first in range(0, length, WIDTH):
        packets = [ts.ckks_vector(ctx, row[first:first+WIDTH]).serialize() for row in x]
        upload += sum(map(len, packets))
        conn.send(packets)
        blob, elapsed = receive(conn)
        reply_bytes += len(blob)
        server_ns += elapsed
        result.extend(ts.ckks_vector_from(ctx, blob).decrypt(key))
    decoded = np.array(result)
    elapsed = time.perf_counter_ns() - start
    require(decoded.shape == reference.shape and np.isfinite(decoded).all(), 'shape or finite check failed')
    diff = decoded - reference
    return dict(seed=seed, length=length, blocks=(length + WIDTH - 1)//WIDTH,
                input_bytes=x.nbytes, upload_bytes=upload, reply_bytes=reply_bytes,
                max_abs=float(np.abs(diff).max()),
                relative_l2=float(np.linalg.norm(diff)/np.linalg.norm(reference)),
                clear_sum_ns=clear_ns, coordinator_ns=server_ns, encrypted_path_ns=elapsed)

def main(target):
    deadline = time.monotonic() + 235
    require(version('tenseal') == '0.3.18' and version('numpy') == '2.6.0', 'use pinned versions')
    ctx = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=8192,
                     coeff_mod_bit_sizes=[60,40,40,60], n_threads=1)
    ctx.global_scale = 2**40
    key = ctx.secret_key()
    ctx.make_context_public()
    require(not ctx.is_private(), 'client context contains private key')
    public = ctx.serialize(save_public_key=True, save_secret_key=False, save_galois_keys=False, save_relin_keys=False)
    spawn = mp.get_context('spawn')
    parent, child = spawn.Pipe()
    proc = spawn.Process(target=coordinator, args=(child,public), daemon=True)
    proc.start()
    child.close()
    try:
        require(receive(parent) == 'ready', 'missing public context')
        meta = dict(kind='synthetic component check', clients=CLIENTS, public_only_coordinator=True,
                    available_schemes=sorted(ts.SCHEME_TYPE.__members__), python=platform.python_version(),
                    system=platform.system(), architecture=platform.machine(), numpy=version('numpy'),
                    tenseal=version('tenseal'), protocol_sha256=hashlib.sha256((ROOT/'PROTOCOL.md').read_bytes()).hexdigest(),
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        with target.open('x') as out:
            def write(obj):
                print(json.dumps(obj, sort_keys=True, allow_nan=False), file=out, flush=True)
            write(meta)
            warm = trial(ctx, key, parent, np.random.default_rng(29099).normal(size=(CLIENTS,WIDTH)),29099)
            require(warm['max_abs'] < 1e-5, 'warmup outside tolerance')
            fails = 0
            for j in range(12):
                seed = 29100 + j
                pool = np.random.default_rng(seed).normal(size=(CLIENTS, max(LENGTHS)))
                k = j % len(LENGTHS)
                for n in LENGTHS[k:] + LENGTHS[:k]:
                    if time.monotonic() > deadline:
                        raise TimeoutError('run limit')
                    row = trial(ctx, key, parent, np.ascontiguousarray(pool[:,:n]), seed)
                    write(row)
                    fails += int(row['max_abs'] >= 1e-5)
                print('Completed',j+1,'of 12 seed panels',flush=True)
            require(fails == 0, 'out-of-tolerance sums recorded')
        parent.send(None)
        proc.join(5)
        require(proc.exitcode == 0, 'unexpected coordinator exit')
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(3)
        parent.close()

if __name__ == '__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path('new-results.jsonl'))
