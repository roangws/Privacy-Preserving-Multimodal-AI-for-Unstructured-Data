"""Negative controls on one aggregate unit. No model or original examples required."""
import copy
import gzip
from io import StringIO
import json
import sys
from verify import audit, verify_summary


def summary_checks():
    # A mislabeled column can reverse interpretation even if all values match.
    header = "task,left,right,seeds,mean_left,mean_right,difference,lower95,upper95,wins,ties,losses"
    values = "movie,adaptive,equal,10,2,1,1,1,1,10,0,0"
    rows = [values.split(",")]
    verify_summary(StringIO(header + "\n" + values), rows)
    for label, bad in [
        ("reversed means", header.replace("mean_left,mean_right", "mean_right,mean_left")),
        ("reversed outcomes", header.replace("wins,ties,losses", "losses,ties,wins")),
        ("reversed interval", header.replace("lower95,upper95", "upper95,lower95")),
        ("missing header", ""),
    ]:
        try:
            verify_summary(StringIO(bad + "\n" + values), rows)
        except ValueError as error:
            if str(error) != "summary header mismatch":
                raise
            print("Rejected", label)
        else:
            raise RuntimeError(label)


def main():
    summary_checks()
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
