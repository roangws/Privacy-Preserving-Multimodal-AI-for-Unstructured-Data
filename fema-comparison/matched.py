"""Train the alternative network under the record-level FEMA protocol."""

import copy, math, time
import run as r
from run import torch as t, nn, ts, mp


def start():
    ctx = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=8192,
        coeff_mod_bit_sizes=[60, 40, 40, 60],
        n_threads=1,
    )
    ctx.global_scale = 2**40
    sk = ctx.secret_key()
    ctx.make_context_public()
    assert not ctx.is_private()
    blob = ctx.serialize(
        save_public_key=True,
        save_secret_key=False,
        save_galois_keys=False,
        save_relin_keys=False,
    )
    spawn = mp.get_context("spawn")
    parent, child = spawn.Pipe()
    proc = spawn.Process(target=r.st.coordinator, args=(child, blob), daemon=True)
    proc.start()
    child.close()
    assert r.st.receive(parent) == "ready"
    return ctx, sk, parent, proc


def fit(base, data, context):
    timer = time.monotonic()
    model = copy.deepcopy(base)
    opt = t.optim.Adam(model.parameters(), lr=0.02)
    bound = math.sqrt(3) * 0.25
    sd = 20 * bound
    n = len(data[2])
    events = []

    def objective(params, x, y, target):
        logits = t.func.functional_call(model, params, (x[None], y[None]))
        return r.losses(logits, target[None])[0]

    derivative = t.func.vmap(t.func.grad(objective), in_dims=(None, 0, 0, 0))
    sizes = [len(a) for a in data[2].tensor_split(10)]
    count = sum(p.numel() for p in model.parameters())
    for step in range(1, 25):
        params = {k: v.detach() for k, v in model.named_parameters()}
        parts = []
        offset = 0
        for size in sizes:
            contribution = t.zeros(count)
            for j in range(offset, offset + size, 560):
                batch = tuple(a[j : min(j + 560, offset + size)] for a in data)
                g = derivative(params, *batch)
                mat = t.cat([value.flatten(1) for value in g.values()], dim=1)
                if step == 1 and not j:
                    actual = t.autograd.grad(
                        r.losses(model(batch[0][:4], batch[1][:4]), batch[2][:4]).sum(),
                        tuple(model.parameters()),
                    )
                    ref = nn.utils.parameters_to_vector(actual)
                    assert t.allclose(ref, mat[:4].sum(0), atol=1e-8, rtol=1e-7)
                factors = bound / mat.norm(dim=1).clamp_min(bound)
                mat.mul_(factors[:, None])
                assert mat.norm(dim=1).max() <= bound + 1e-9
                contribution += mat.sum(0)
            parts.append(contribution)
            offset += size
        assert offset == n
        messages = (t.stack(parts) + sd * r.fresh_normal((10, count))) / n
        dec, up, down = r.sound.aggregate(messages, context[:3])
        error = (dec - messages.sum(0)).abs().max().item()
        assert error < 1e-5
        opt.zero_grad(set_to_none=True)
        for p, g in zip(
            model.parameters(),
            dec.split([p.numel() for p in model.parameters()]),
            strict=True,
        ):
            p.grad = g.view_as(p)
        opt.step()
        events.append(
            dict(
                step=step,
                blocks=math.ceil(count / 4096),
                max_error=error,
                clip=bound,
                sd=sd,
                rho=0.5 * (2 * bound / sd) ** 2,
                upload=up,
                reply=down,
            )
        )
        if step in (1, 12, 24):
            print("matched", step, round(time.monotonic() - timer, 1), flush=True)
    return lambda data, training: model(*data[:2]), events
