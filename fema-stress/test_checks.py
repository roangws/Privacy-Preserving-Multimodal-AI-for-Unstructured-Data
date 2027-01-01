"""Negative controls on one aggregate unit. No model or original examples required."""
import copy
import gzip
import json
import sys
from verify import audit


def main():
    with gzip.open(sys.argv[1], "rt") as f:
        row = json.loads(next(f))
    audit(row)
    for field, mutation in [
        ("wrong clipping cost", lambda arm: arm["events"][0].__setitem__(6, .01)),
        ("out of tolerance sum", lambda arm: arm.update(max_error=.00001)),
        ("missing view", lambda arm: arm["scores"].pop("shift_a")),
        ("altered score", lambda arm: arm["scores"]["intact"].update(value=-1)),
        ("altered rank", lambda arm: arm.update(rank2=-1)),
        ("unplanned fields", lambda arm: arm.update(extra=[])),
    ]:
        bad = copy.deepcopy(row)
        mutation(bad["results"]["adaptive"])
        try:
            audit(bad)
        except ValueError:
            print("Rejected", field)
        else:
            raise RuntimeError(field)


if __name__ == "__main__":
    main()
