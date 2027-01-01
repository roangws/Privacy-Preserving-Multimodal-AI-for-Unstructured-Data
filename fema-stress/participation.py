"""Reconstruct the scheduled client denominators from recorded sizes, without fitting."""
import csv

from calibration import HERE, records
from verify import check, near, summarize


def schedule(groups):
    """Index each opposite pair once per cycle, starting with clients 0 and 5."""
    check(len(groups) == 10 and min(groups) > 0, "client partition")
    counts = []
    for step in range(24):
        pair = step % 5
        counts.append(sum(groups) - groups[pair] - groups[pair + 5])
    return tuple(counts)


def replay(items, table):
    # This also checks event counts, slot counts, split sizes, arm names,
    # the paired seed grid, block scales and all intact scores from counts.
    rows = summarize(items, 6)
    contrasts = {("pooled", "equal"), ("skew_adaptive", "skew_equal"),
                 ("omit_adaptive", "omit_equal")}
    selected = [list(map(str, row)) for row in rows if tuple(row[1:3]) in contrasts]
    check(len(selected) == 6 and selected == [r for r in table if tuple(r[1:3]) in contrasts],
          "client contrasts or intervals")
    by_size = {}
    for item in items:
        n = item["sizes"][0]
        active = schedule(item["groups"])
        check(by_size.setdefault(n, active) == active, "inconsistent denominators")
        results = item["results"]
        for step, count in enumerate(active):
            for arm in ("equal", "skew_equal", "omit_equal", "pooled"):
                _, slots, _, a, b, h, _ = results[arm]["events"][step]
                divisor = count if arm == "omit_equal" else n
                for sd in (a, b, h):
                    # Variance of an averaged coordinate under independent noise.
                    variance = slots * (sd / divisor)**2
                    pooled = (results["pooled"]["events"][step][3] / n)**2
                    expected = 1 if arm == "pooled" else 10 * (n / divisor)**2
                    near(variance / pooled, expected)
    return by_size


if __name__ == "__main__":
    with (HERE / "results/summary.csv").open(newline="") as f:
        sizes = replay(list(records()), list(csv.reader(f))[1:])
    fractions = []
    for n, counts in sorted(sizes.items()):
        fractions.extend(k / n for k in counts)
        print(f"n={n}, active fitting records by step (period 5): {counts[:5]}")
    lo, hi = min(fractions), max(fractions)
    print(f"Active fraction {lo:.2%} to {hi:.2%}, equal-share noise SD ratios "
          f"{1/hi:.4f} to {1/lo:.4f} relative to all ten contributing.")
    print("PASS scheduled participation and six paired contrasts")
