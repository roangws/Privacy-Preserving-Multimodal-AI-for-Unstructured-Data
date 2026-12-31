"""Independent comparison using dp-accounting 0.7.0 REPLACE_ONE semantics."""
from importlib.metadata import version
import sys
from pathlib import Path
import dp_accounting as dp
from audit_rebuild import ROOT, check, data, key, multiplier, verify

folder = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT
orders=(2,3,5,10,20)
check(version("dp-accounting")=="0.7.0","version")
events=data(folder/"events.csv")
verify(data(folder/"fits.csv"),events)
by_fit = {}
for r in events:
    k = key(r)
    if k not in by_fit:
        by_fit[k]=dp.rdp.RdpAccountant(orders=orders,neighboring_relation=dp.NeighboringRelation.REPLACE_ONE)
    for field in ("sd_a","sd_b","sd_head"):
        # This version adjusts for the factor of two internally for REPLACE_ONE.
        by_fit[k].compose(dp.GaussianDpEvent(float(r[field]) / .25))
check(len(by_fit)==140,"fit count")
errors = [abs(x-alpha*12/multiplier(k[-1])**2)
          for k,account in by_fit.items() for alpha,x in zip(orders,account.rdp)]
check(max(errors)<1e-10, "RDP curves")
print(f"PASS {len(by_fit)} fits, {len(events)*3} block events, {len(errors)} comparisons, max error {max(errors):.4g}")

if (folder / "start-events.csv").exists():
    import audit_start
    events=data(folder/"start-events.csv")
    audit_start.verify(data(folder/"start-fits.csv"),events)
    by_fit={}
    for r in events:
        k=key(r)
        if k not in by_fit:
            by_fit[k]=dp.rdp.RdpAccountant(orders=orders,neighboring_relation=dp.NeighboringRelation.REPLACE_ONE)
        for field in ("sd_a","sd_b","sd_head"):
            by_fit[k].compose(dp.GaussianDpEvent(float(r[field]) / .25))
    errors=[abs(x-alpha*.12) for account in by_fit.values() for alpha,x in zip(orders,account.rdp)]
    check(len(by_fit)==60 and max(errors)<1e-10, "calibration RDP curves")
    print(f"PASS {len(by_fit)} follow-up fits, {len(events)*3} block events, {len(errors)} comparisons, max error {max(errors):.4g}")
