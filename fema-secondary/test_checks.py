"""Inject one known error at a time into a copy of an aggregate unit."""
import copy
import gzip
import json
import sys
from check import audit


def trial(row):
    audit(row)
    for label, edit in [
        ("wrong timing",lambda r:r["early"]["events"][0].__setitem__(2,.0025)),
        ("active width",lambda r:r["head"]["events"][0][4].__setitem__(0,1)),
        ("scale",lambda r:r["encoders"]["events"][0][3].__setitem__(1,1.)),
        ("mask",lambda r:r["quarter"]["events"][0][4].__setitem__(0,1568)),
        ("wrong sum",lambda r:r["adaptive"]["events"][0].__setitem__(-1,1e-5)),
        ("missing arm",lambda r:r.pop("placebo")),
        ("shift score",lambda r:r["reverse"]["swap"].update(value=-1)),
        ("extra outputs",lambda r:r["equal"].update(other=[])),
    ]:
        bad = copy.deepcopy(row)
        edit(bad["results"])
        try:
            audit(bad)
        except ValueError:
            print("Rejected",label)
        else:
            raise RuntimeError(label)


if __name__=="__main__":
    with gzip.open(sys.argv[1],"rt") as f:
        trial(json.loads(next(f)))
