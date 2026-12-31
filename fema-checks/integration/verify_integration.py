"""Verify the complete grid and declared bounds using the Python standard library."""
import csv
import math
from pathlib import Path
import sys

ERRORS = ("sum_max_abs", "parameter_max_abs", "logit_max_abs")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def verify(path):
    with open(path, newline="") as f:
        raw = list(csv.DictReader(f))
    order = [(str(s), g, p, str(r)) for s in range(7701, 7705)
             for g in ("equal", "unequal", "masked") for p in ("uniform", "adaptive")
             for r in range(1, 7)]
    require([(x["seed"], x["regime"], x["policy"], x["step"]) for x in raw] == order,
            "missing, repeated or misordered round")
    rows = []
    for x in raw:
        a = {k: float(v) for k, v in x.items() if k not in ("regime", "policy")}
        require(all(math.isfinite(v) and v >= 0 for v in a.values()), "invalid number")
        require(a["examples"] == (60 if x["regime"] == "equal" else 65)
                and a["coordinates"] == 79, "wrong shape")
        require(a["max_clipped_norm"] <= 0.25 + 1e-12, "clip exceeded")
        require(0 < a["reply_bytes"] < a["upload_bytes"], "payload")
        require(a["pooled_max_abs"] < 1e-10 and a["directional_error"] < 1e-7, "gradient")
        require(all(a[k] < 1e-5 for k in ERRORS), "round disagreement")
        require(a["decision_differences"].is_integer() and
                a["decision_differences"] <= a["examples"], "decision count")
        if x["regime"] == "equal":
            require(a["unweighted_max_abs"] < 1e-10, "equal weighting")
        if x["policy"] == "uniform" or a["step"] == 1:
            require(a["scale_a"] == 0.01 and a["scale_a_difference"] == 0, "uniform noise")
        require(0.0075 <= a["scale_a"] <= 0.0125, "scale range")
        rows.append(a)
    require(any(r["unweighted_max_abs"] > 1e-8 for r in rows), "weight control")
    for i in range(0, len(rows), 12):
        require(any(row["scale_a"] != 0.01 for row in rows[i+7:i+12]), "inactive adaptation")
        for k in ("directional_error", "unweighted_max_abs", "pooled_max_abs"):
            require(len({row[k] for row in rows[i:i+12]}) == 1, "initial controls changed")
    return {"rounds": len(rows), "decision_differences": sum(int(a["decision_differences"]) for a in rows),
            **{k: max(r[k] for r in rows) for k in ERRORS +
               ("pooled_max_abs", "unweighted_max_abs", "directional_error", "scale_a_difference")}}


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("rounds.csv")
    print(verify(path))
