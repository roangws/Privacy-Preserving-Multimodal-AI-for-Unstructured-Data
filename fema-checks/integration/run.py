"""Exercise a small synthetic update path. Never use this seeded noise on private data."""
import copy
import csv
import math
import multiprocessing as mp
from pathlib import Path
import sys
import time

import numpy as np
import tenseal as ts
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aggregate import coordinator, receive, require

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
REGIMES = ("equal", "unequal", "masked")
POLICIES = ("uniform", "adaptive")


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(4, 6)
        self.b = nn.Linear(5, 6)
        self.head = nn.Linear(12, 1)

    def forward(self, x, y):
        a = self.a(x).tanh()
        b = self.b(y).tanh()
        scores = (a @ b.transpose(1, 2)) / math.sqrt(6)
        ab = (scores.softmax(-1) @ b).mean(1)
        ba = (scores.transpose(1, 2).softmax(-1) @ a).mean(1)
        return self.head(torch.cat([ab, ba], 1)).squeeze(-1)


def examples(seed, regime):
    rng = torch.Generator().manual_seed(seed + 100)
    counts = [6] * 10 if regime == "equal" else list(range(2, 12))
    a = torch.randn(sum(counts), 3, 4, generator=rng)
    b = torch.randn(sum(counts), 2, 5, generator=rng)
    target = (a[:, :, 0].mean(1) + b[:, :, 0].mean(1) > 0).double()
    batches = list(zip(a.split(counts), b.split(counts), target.split(counts)))
    if regime == "masked":
        for _, tokens, _ in batches[::2]:
            tokens.zero_()
    return (a, b, target), batches, torch.tensor(counts, dtype=torch.float64) / sum(counts)


def params(model):
    return nn.utils.parameters_to_vector(model.parameters()).detach().clone()


def assign(model, vector):
    nn.utils.vector_to_parameters(vector.detach().clone(), model.parameters())


def loss(model, batch):
    a, b, target = batch
    return nn.functional.binary_cross_entropy_with_logits(model(a, b), target)


def grad(model, batch):
    gradients = torch.autograd.grad(loss(model, batch), tuple(model.parameters()))
    return torch.cat([g.flatten() for g in gradients])


def maximum(v):
    return v.abs().max().item()


def controls(model, pooled, batches, weights):
    central = grad(model, pooled)
    local = torch.stack([grad(model, batch) for batch in batches])
    theta = params(model)
    direction = torch.arange(1, len(theta) + 1, dtype=torch.float64).cos()
    direction /= direction.norm()
    values = []
    with torch.no_grad():
        for sign in [1, -1]:
            assign(model, theta + sign * 1e-5 * direction)
            values.append(loss(model, pooled).item())
        assign(model, theta)
    diff = abs((values[0] - values[1]) / 2e-5 - (central @ direction).item())
    return dict(pooled_max_abs=maximum(weights @ local - central),
                unweighted_max_abs=maximum(local.mean(0) - central),
                directional_error=diff)


def scale(previous, policy, sizes):
    delta = 0.0
    if policy == "adaptive" and previous is not None:
        a, b, _ = previous.split(sizes)
        left, right = a.norm().item(), b.norm().item()
        delta = 0.25 * (left - right) / (left + right + 1e-12)
    return (0.01 * (1 + delta), 0.01 * (1 - delta), 0.01)


def contribute(model, batches, noise, previous, policy, sizes):
    scales = scale(previous, policy, sizes)
    local = torch.stack([grad(model, batch) for batch in batches])
    blocks = []
    clipped_norm = 0.0
    for block, draw, sd in zip(local.split(sizes, 1), noise.split(sizes, 1), scales):
        bounded = block * (0.25 / block.norm(dim=1, keepdim=True).clamp_min(0.25))
        clipped_norm = max(clipped_norm, bounded.norm(dim=1).max().item())
        blocks.append(bounded + draw * sd)
    return torch.cat(blocks, 1), scales[0], clipped_norm


def validate_slots(slots, step):
    require(len(slots) == 10, "missing slot")
    require(len(set(slots)) == 10, "repeated slot")
    require(all(r == step for r, _ in slots), "stale step")
    require(all(i == j for j, (_, i) in enumerate(slots)), "slot mismatch")


def negative_controls():
    valid = [(1, i) for i in range(10)]
    cases = [(valid[1:], "missing slot"), (valid[:-1] + [valid[0]], "repeated slot"),
             ([(0, 0)] + valid[1:], "stale step"), (valid[::-1], "slot mismatch")]
    for slots, reason in cases:
        try:
            validate_slots(slots, 1)
        except ValueError as ex:
            require(str(ex) == reason, "unexpected reason")
        else:
            raise AssertionError(reason)
    return len(cases)


def trajectory(seed, regime, policy, ctx, key, conn, deadline):
    torch.manual_seed(seed)
    clear = Model()
    cipher = copy.deepcopy(clear)
    sizes = tuple(sum(p.numel() for p in block.parameters())
                  for block in (clear.a, clear.b, clear.head))
    pooled, batches, weights = examples(seed, regime)
    initial = controls(clear, pooled, batches, weights)
    rng = torch.Generator().manual_seed(seed + 200)
    old_clear = old_cipher = None
    for step in range(1, 7):
        require(time.monotonic() < deadline, "time limit")
        noise = torch.randn(10, sum(sizes), generator=rng)
        x, sd, n1 = contribute(clear, batches, noise, old_clear, policy, sizes)
        y, other_sd, n2 = contribute(cipher, batches, noise, old_cipher, policy, sizes)
        old_clear = weights @ x
        messages = y * weights[:, None]
        require(torch.isfinite(messages).all().item(), "nonfinite update")
        packets = [((step, i), ts.ckks_vector(ctx, row.numpy()).serialize())
                   for i, row in enumerate(messages)]
        validate_slots([slot for slot, _ in packets], step)
        conn.send([blob for _, blob in packets])
        reply, _ = receive(conn)
        old_cipher = torch.tensor(ts.ckks_vector_from(ctx, reply).decrypt(key))
        require(old_cipher.shape == old_clear.shape, "wrong shape")
        assign(clear, params(clear) - 0.1 * old_clear)
        assign(cipher, params(cipher) - 0.1 * old_cipher)
        with torch.no_grad():
            a = clear(*pooled[:2])
            b = cipher(*pooled[:2])
            row = dict(seed=seed, regime=regime, policy=policy, step=step,
                       examples=len(a), coordinates=sum(sizes), **initial,
                       scale_a=sd, scale_a_difference=abs(sd - other_sd),
                       max_clipped_norm=max(n1, n2),
                       sum_max_abs=maximum(old_cipher - messages.sum(0)),
                       parameter_max_abs=maximum(params(clear) - params(cipher)),
                       logit_max_abs=maximum(a - b),
                       decision_differences=((a >= 0) != (b >= 0)).sum().item(),
                       upload_bytes=sum(len(blob) for _, blob in packets), reply_bytes=len(reply))
            require(all(math.isfinite(v) for v in row.values() if isinstance(v, float)), "nonfinite")
            yield row


def main(target):
    deadline = time.monotonic() + 235
    require((torch.__version__.split("+")[0], ts.__version__, np.__version__) ==
            ("2.16.0", "0.3.18", "2.6.0"), "pin mismatch")
    print("Invalid slot cases rejected", negative_controls())
    ctx = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=8192,
                     coeff_mod_bit_sizes=[60, 40, 40, 60], n_threads=1)
    ctx.global_scale = 2**40
    key = ctx.secret_key()
    ctx.make_context_public()
    require(not ctx.is_private(), "context must be public")
    public = ctx.serialize(save_secret_key=False, save_public_key=True,
                           save_galois_keys=False, save_relin_keys=False)
    spawn = mp.get_context("spawn")
    parent, child = spawn.Pipe()
    proc = spawn.Process(target=coordinator, args=(child, public), daemon=True)
    proc.start()
    child.close()
    try:
        require(receive(parent) == "ready", "coordinator")
        with target.open("x", newline="") as f:
            writer = None
            for seed in range(7701, 7705):
                for regime in REGIMES:
                    for policy in POLICIES:
                        for row in trajectory(seed, regime, policy, ctx, key, parent, deadline):
                            if writer is None:
                                writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                                writer.writeheader()
                            writer.writerow(row)
                            f.flush()
                        print("Completed", seed, regime, policy)
        parent.send(None)
        proc.join(5)
        require(proc.exitcode == 0, "worker failure")
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(3)
        parent.close()
    from verify_integration import verify
    print(verify(target))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
