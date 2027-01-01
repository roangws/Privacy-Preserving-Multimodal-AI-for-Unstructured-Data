"""Exercise the accounting verifier using copies in memory."""
import composition as c
from unittest.mock import patch


def mutate(which):
    first = True
    for key, step, rho in original(c.ROOT):
        if first:
            first = False
            if which=="duplicate":
                yield key,step,rho
            elif which=="missing":
                continue
            elif which=="scaled":
                rho *= .1
            elif which=="unplanned":
                key = (*key[:-1],"skew_equal")
        yield key,step,rho


if __name__=="__main__":
    original = c.events
    c.report(c.ROOT)
    for error in ("duplicate", "missing", "scaled", "unplanned"):
        with patch.object(c,"events",lambda _:mutate(error)):
            try:
                c.report(c.ROOT)
            except ValueError:
                print("Rejected",error)
            else:
                raise RuntimeError(error)
