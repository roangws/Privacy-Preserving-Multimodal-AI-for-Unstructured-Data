"""Check the published synthetic diagnostics with the Python standard library."""
from decimal import Decimal
import json
import math
from pathlib import Path
import sys


def verify(report):
    if report["failures"] != [] or report["scope"] != "synthetic Gaussian composition only":
        raise ValueError("Incorrect scope or failed execution")
    pins = dict(line.split("==") for line in
                Path(__file__).with_name("requirements.txt").read_text().splitlines())
    if report["packages"] != pins or report["orders"] != [2, 3, 5, 10, 20]:
        raise ValueError("Unexpected software or evaluation grid")
    if set(report["curves"]) != {"equal", "fixed", "alternating"}:
        raise ValueError("Incorrect schedule coverage")
    calculated = []
    for row in report["curves"].values():
        if row["invalid_traces_rejected"] != 23:
            raise ValueError("Missing rejection checks")
        for key in ("complete", "omission_control"):
            if len(row[key]) != len(report["orders"]) or any(
                type(cost) not in (int, float) or not math.isfinite(cost) for cost in row[key]
            ):
                raise ValueError("Missing or nonfinite costs")
        for order, full, control in zip(report["orders"], row["complete"],
                                        row["omission_control"]):
            # One round costs alpha * (4/16 + 4/16 + 1/16) / 2.
            base = Decimal(order) * 4 * 9 / 32
            extra = Decimal(order) / 18
            if not 0 < control < full:
                raise ValueError("Invalid omission control")
            calculated.extend([abs(full - float(base + extra)),
                               abs(control - float(base)),
                               abs((full - control) - float(extra))])
    for name in ("complete", "omission_control"):
        for entries in zip(*(row[name] for row in report["curves"].values())):
            calculated.append(max(entries) - min(entries))
    if max(calculated) > 1e-12 or max(calculated) != report["maximum_absolute_error"]:
        raise ValueError("Numerical error or maximum mismatch")


if __name__ == "__main__":
    path = Path(sys.argv[1]) if sys.argv[1:] else Path(__file__).with_name("diagnostics.json")
    verify(json.loads(path.read_text()))
    print("PASS synthetic curves, omitted release, grid, dependency labels and rejection counts")
