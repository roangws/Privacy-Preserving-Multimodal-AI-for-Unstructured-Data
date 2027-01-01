"""Implementation checks on artificial tensors, no source inputs required."""

from compare import Joint, Average, t, nn, r
import math

t.manual_seed(7)
for classes in [23, 223]:
    model = Joint(classes)
    x, y = t.randn(10, 48), t.randn(10, 48)
    pred = model(x, y)
    assert pred.shape == (10, classes)
    assert sum(p.numel() for p in model.parameters()) == (
        6735 if classes == 23 else 8535
    )
    assert t.allclose(
        pred, t.cat([model(a[None], b[None]) for a, b in zip(x, y)]), atol=1e-10
    )
    xx = x.clone()
    xx[0] += 10
    changed = model(xx, y)
    assert not t.allclose(changed[:1], pred[:1]) and t.allclose(changed[1:], pred[1:])
    pred.square().mean().backward()
    assert all(
        p.grad is not None and t.isfinite(p.grad).all() for p in model.parameters()
    )
avg = Average()
for width in (62, 63, 64, 207, 2007):
    a = t.randn(10, width)
    v, k = avg(a)
    assert (a.mean(0) - v).abs().max() < 2**-23 + 1e-12 and k == math.ceil(width / 63)
print("Verified independent records, gradients, shapes and encrypted head averaging")
