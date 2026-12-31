"""Synthetic release ledger fixture. No records, model or private inputs."""
from dataclasses import dataclass, replace
from fractions import Fraction
from importlib.metadata import version
import json
import math
from pathlib import Path
import sys

import dp_accounting as dp

ORDERS = (2, 3, 5, 10, 20)
SCHEDULES = ("equal", "fixed", "alternating")
TOL = 1e-12


@dataclass(frozen=True)
class Event:
    step: int
    block: str
    clip: float
    stddev: float
    source: str = "public_schedule"


def build(schedule):
    trace = []
    for step in range(1, 5):
        a = {"equal": 2, "fixed": 3, "alternating": 3 if step % 2 else 1}[schedule]
        trace.extend([Event(step, "A", 1, math.sqrt(8 / a)),
                      Event(step, "B", 2, 2 * math.sqrt(8 / (4 - a))),
                      Event(step, "S", 0.5, 2)])
    return trace + [Event(5, "auxiliary", 1, 3)]


def validate(schedule, trace):
    """Check against the fixed plan, independent of the event builder."""
    if schedule not in SCHEDULES or len(trace) != 13:
        raise ValueError("Unsupported schedule or incomplete event count")
    for i, event in enumerate(trace):
        step = i // 3 + 1
        block = ("A", "B", "S")[i % 3] if i < 12 else "auxiliary"
        if (event.step, event.block, event.source) != (step, block, "public_schedule"):
            raise ValueError("Event identity or allocation source mismatch")
        if event.clip != {"A": 1, "B": 2, "S": 0.5, "auxiliary": 1}[block]:
            raise ValueError("Incorrect sensitivity bound")
        if not math.isfinite(event.stddev) or event.stddev <= 0:
            raise ValueError("Invalid noise")
        weights = {"A": 0.25, "B": 0.25, "S": 1 / 16, "auxiliary": 1 / 9}
        if schedule != "equal":
            high = "B" if schedule == "alternating" and step in (2, 4) else "A"
            weights.update(A=1 / 8, B=1 / 8)
            weights[high] = 3 / 8
        if not math.isclose(event.stddev, event.clip / math.sqrt(weights[block]),
                            rel_tol=1e-14, abs_tol=0):
            raise ValueError("Unexpected noise scale")


def mutations(trace):
    for i in range(len(trace)):
        yield trace[:i] + trace[i+1:]
    yield trace + [trace[-1]]
    yield [trace[0], trace[0]] + trace[2:]
    yield [trace[1], trace[0]] + trace[2:]
    for change in (dict(clip=2), dict(stddev=1), dict(stddev=float("nan")),
                   dict(stddev=float("inf")), dict(stddev=0), dict(stddev=-1),
                   dict(source="raw_private_input")):
        yield [replace(trace[0], **change)] + trace[1:]


def costs(events):
    accountant = dp.rdp.RdpAccountant(
        orders=ORDERS, neighboring_relation=dp.NeighboringRelation.ADD_OR_REMOVE_ONE)
    for event in events:
        accountant.compose(dp.GaussianDpEvent(event.stddev / event.clip))
    return accountant.rdp.tolist()


def run():
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("Use Python 3.12")
    packages = {}
    for pin in Path(__file__).with_name("requirements.txt").read_text().splitlines():
        name, expected = pin.split("==")
        packages[name] = version(name)
        if packages[name] != expected:
            raise RuntimeError(f"Dependency mismatch for {name}")
    curves = {}
    errors = []
    failures = []
    for schedule in SCHEDULES:
        events = build(schedule)
        validate(schedule, events)
        rejected = 0
        for index, bad in enumerate(mutations(events)):
            try:
                validate(schedule, bad)
            except ValueError:
                rejected += 1
            else:
                failures.append(f"{schedule} accepted mutation {index}")
        full = costs(events)
        truncated = costs(events[:-1])  # Deliberate arithmetic control only.
        if len(full) != len(ORDERS) or len(truncated) != len(ORDERS):
            raise RuntimeError("Incorrect curve length")
        for order, total, partial in zip(ORDERS, full, truncated, strict=True):
            base = Fraction(9 * order, 8)
            extra = Fraction(order, 18)
            errors.extend([abs(total - float(base + extra)), abs(partial - float(base)),
                           abs((total - partial) - float(extra))])
            if not total > partial:
                failures.append(f"{schedule} nonpositive omission effect at {order}")
        curves[schedule] = {"complete": full, "omission_control": truncated,
                            "invalid_traces_rejected": rejected}
        if rejected != 23:
            failures.append(f"{schedule} rejection count mismatch")
    for key in ("complete", "omission_control"):
        for column in zip(*(value[key] for value in curves.values()), strict=True):
            errors.append(max(column) - min(column))
    if any(not math.isfinite(x) or x > TOL for x in errors):
        failures.append("Numerical tolerance exceeded")
    return {"scope": "synthetic Gaussian composition only", "packages": packages,
            "orders": ORDERS, "curves": curves, "maximum_absolute_error": max(errors),
            "failures": failures}


if __name__ == "__main__":
    report = run()
    print(json.dumps(report, indent=2, allow_nan=False))
    sys.exit(int(bool(report["failures"])))
