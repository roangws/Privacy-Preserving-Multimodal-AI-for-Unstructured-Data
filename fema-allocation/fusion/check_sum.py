"""Functional test of addition with public context in a local worker."""
import multiprocessing as mp
from time import perf_counter

import numpy as np
import tenseal as ts


def receive(conn):
    if not conn.poll(20):
        raise TimeoutError('worker')
    return conn.recv()


def add(conn, public):
    try:
        ctx = ts.context_from(public, n_threads=1)
        if ctx.is_private() or not ctx.has_public_key():
            raise ValueError('unexpected context')
        conn.send('ready')
        while True:
            pair = conn.recv()
            if pair is None:
                break
            left, right = (ts.ckks_vector_from(ctx, item) for item in pair)
            conn.send((left+right).serialize())
    finally:
        conn.close()


def verify(parts):
    ctx = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=8192,
                     coeff_mod_bit_sizes=[60,40,40,60], n_threads=1)
    ctx.global_scale = 2**40
    key = ctx.secret_key()
    ctx.make_context_public()
    public = ctx.serialize(save_secret_key=False, save_public_key=True,
                           save_galois_keys=False, save_relin_keys=False)
    spawn = mp.get_context('spawn')
    parent, child = spawn.Pipe()
    proc = spawn.Process(target=add, args=(child, public), daemon=True)
    proc.start()
    child.close()
    result = {}
    try:
        if receive(parent) != 'ready':
            raise RuntimeError('setup')
        for name,(left,right) in parts.items():
            expected = left + right
            packed = (left.flatten(), right.flatten())
            up = down = chunks = 0
            values = []
            start = perf_counter()
            for i in range(0, expected.size, 4096):
                pair = tuple(ts.ckks_vector(ctx,v[i:i+4096]).serialize() for v in packed)
                parent.send(pair)
                reply = receive(parent)
                values.extend(ts.ckks_vector_from(ctx,reply).decrypt(key))
                up += sum(map(len,pair))
                down += len(reply)
                chunks += 1
            elapsed = perf_counter()-start
            actual = np.asarray(values).reshape(expected.shape)
            error = float(np.max(np.abs(actual-expected)))
            if not 0 <= error < 1e-5:
                raise ValueError('sum')
            changes = int((actual.argmax(1)!=expected.argmax(1)).sum())
            result[name] = dict(chunks=chunks, seconds=elapsed, upload_bytes=up,
                                reply_bytes=down, max_error=error, changes=changes)
        parent.send(None)
        proc.join(10)
        if proc.exitcode != 0:
            raise RuntimeError('worker exit')
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(5)
        parent.close()
    return result
