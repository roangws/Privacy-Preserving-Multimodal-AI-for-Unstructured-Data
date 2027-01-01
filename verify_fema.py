"""Replay published FEMA aggregate checks offline. Run with Python 3.12."""
import csv
from itertools import zip_longest
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent
FOLLOWUP = ROOT / "fema-followup"
STRESS = ROOT / "fema-stress"
SECONDARY = ROOT / "fema-secondary"


def run(folder, script, *args):
    result = subprocess.run(
        [sys.executable, "-B", script, *args], cwd=folder,
        text=True, stdout=subprocess.PIPE, check=True,
    )
    return result.stdout


def compare_csv(saved, generated):
    with saved.open(newline="") as a, generated.open(newline="") as b:
        for i, (left, right) in enumerate(zip_longest(csv.reader(a), csv.reader(b)), 1):
            if left is None or right is None or len(left) != len(right):
                raise ValueError(f"{saved.name}, missing row or column at row {i}")
            for j, (x, y) in enumerate(zip(left, right, strict=True), 1):
                if x == y:
                    continue
                if i == 1 or not math.isclose(float(x), float(y), abs_tol=1e-12, rel_tol=1e-12):
                    raise ValueError(f"{saved.name}, row {i}, column {j} differs")


def check_copies():
    # Cross-check each plotting input against the independently audited base records.
    sources = {
        "real": ("fresh", "fresh-summary", "large-summary", "small-summary"),
        "sound": ("class-check", "sound-fits", "sound-summary"),
        "crema/out": ("crema-fits", "crema-summary"),
        "rebuild": ("payload", "privacy-fits", "privacy-summary", "projection-check",
                    "rank-pairs", "start-fits", "start-summary"),
    }
    for folder, names in sources.items():
        for name in names:
            short = name.removeprefix("crema-").removeprefix("privacy-").removeprefix("sound-")
            base = ROOT / "fema-checks" / folder / (short + ".csv")
            copy = FOLLOWUP / "records" / (name + ".csv")
            if base.read_text() != copy.read_text():
                raise ValueError(f"{copy.name} differs from {base.relative_to(ROOT)}")


def followup(tmp):
    check_copies()
    run(FOLLOWUP / "extension", "verify.py")
    timing = FOLLOWUP / "timing"
    if run(timing, "audit.py", "measured").strip() != (timing / "summary.csv").read_text().strip():
        raise ValueError("Timing summaries differ")
    stats = FOLLOWUP / "stats"
    shutil.copyfile(stats / "stats.py", tmp / "stats.py")
    run(tmp, "stats.py", FOLLOWUP / "records")
    for name in ("estimates.csv", "membership-counts.csv", "sign-tests.csv", "units.csv"):
        compare_csv(stats / name, tmp / name)


def sensitivity(tmp):
    print(run(STRESS, "verify.py", "results", "--blocks", "6").strip())
    for block in range(1, 7):
        name = f"block-{block}.jsonl.gz"
        shutil.copyfile(STRESS / "results" / name, tmp / name)
        run(STRESS, "test_checks.py", tmp / name)
    run(STRESS, "influence.py", tmp, "--blocks", "6")
    compare_csv(STRESS / "results/influence.csv", tmp / "influence.csv")


def main():
    if not __debug__ or sys.version_info[:2] != (3, 12) or len(sys.argv) != 1:
        sys.exit("Use Python 3.12 with assertions enabled and no script arguments.")
    print(run(ROOT / "fema-checks", "audit.py").splitlines()[-1])
    for script in ("verify.py", "diagnostics.py"):
        print(run(ROOT / "fema-comparison", script).splitlines()[-1])
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        followup(tmp)
        print("PASS 16 base CSV copies, allocation curves, timing and paired statistics")
        sensitivity(tmp)
        print("PASS six blocks, validation controls and influence estimates")
    print(run(STRESS, "shares.py").splitlines()[-1])
    print(run(STRESS, "calibration.py").splitlines()[-1])
    print(run(STRESS, "participation.py").splitlines()[-1])
    print(run(SECONDARY, "check.py", "results").strip())
    run(SECONDARY, "test_checks.py", "results/records.jsonl.gz")
    run(SECONDARY, "composition.py")
    run(SECONDARY, "test_composition.py")
    print("PASS FEMA aggregate replay and conditional training ledger")


if __name__ == "__main__":
    main()
