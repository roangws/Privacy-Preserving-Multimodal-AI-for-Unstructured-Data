"""Independent comparison for the ideal fixed-slot mechanism, dp-accounting 0.7.0."""
from importlib.metadata import version
import json
import math
from pathlib import Path
import sys
import dp_accounting as dp

if version('dp-accounting') != '0.7.0':
    raise ValueError('version')
cap = .25
sigma = 2*cap/math.sqrt(.24)
if len(sys.argv)>1:
    row = json.loads(Path(sys.argv[1]).read_text())
    if row['steps']!=1 or row['cap']!=cap or row['clients']!=10:
        raise ValueError('design')
    sigma = row['sigma']
orders = (2,3,5,10,20)
def accountant():
    return dp.rdp.RdpAccountant(orders=orders,neighboring_relation=dp.NeighboringRelation.REPLACE_ONE)

old, new = accountant(), accountant()
# At equal shares all three original scales are identical. The adaptive rule preserves their summed cost.
old.compose(dp.GaussianDpEvent(2*10*math.sqrt(3)),count=3*24)
new.compose(dp.GaussianDpEvent(sigma/cap))
for alpha, before, after in zip(orders, old.rdp, new.rdp, strict=True):
    if max(abs(before-alpha*.12),abs(after-before))>1e-10:
        raise ValueError('cost mismatch')
print('PASS fixed-slot Gaussian costs match at all five orders')
