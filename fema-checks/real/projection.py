"""Test the compact feature projection on synthetic inputs, without loading a cache."""
import csv
from pathlib import Path
import sys
import time
from unittest.mock import patch
import numpy as np
import torch

from study import project, require


def partitions(n):
    ids = torch.arange(n)
    if n == 15519:
        yield ids[:11000], ids[11000:13000], ids[13000:]
        return
    blocks = ids.chunk(5)
    for f in range(5):
        valid = (f+1) % 5
        fit = torch.cat([b for i,b in enumerate(blocks) if i not in (f,valid)])
        yield fit, blocks[valid], blocks[f]


def delta(x,y):
    result = (x-y).abs().max().item()
    require(np.isfinite(result), "nonfinite difference")
    return result


def run(x, fold, groups, deadline):
    n,d = x.shape
    fit, valid, evaluation = groups
    require(torch.equal(torch.cat(groups).sort().values, torch.arange(n)), "split")
    clients = fit.chunk(10)
    require(len(clients)==10 and all(len(c)*10==len(fit) for c in clients), "clients")
    kept = torch.stack([c[:16] for c in clients[1:]])

    def transform(value, selection):
        require(time.monotonic()<deadline, "deadline")
        torch.manual_seed(92000+d+fold)
        z = project(value, selection)
        require(torch.isfinite(z).all().item() and z.shape==(len(value),48), "output")
        return z

    # Keep the original basis locally to test a genuinely frozen projection.
    basis = []
    pca = torch.pca_lowrank

    def capture(*args, **kwargs):
        u,s,v = pca(*args, **kwargs)
        basis.append(v[:,:48].clone())
        return u,s,v

    with patch.object(torch, "pca_lowrank", capture):
        original = transform(x,fit)
    require(len(basis)==1, "basis")
    direct = transform(x[fit], slice(None))
    err = delta(original[fit],direct)
    require(err<=1e-9, "fitting subset mismatch")
    values = []
    for ids,shift in [(valid,20.),(evaluation,-20.)]:
        other = x.clone()
        other[ids] += shift
        changed = transform(other,fit)
        drift = delta(original[fit],changed[fit])
        effect = delta(original[ids],changed[ids])
        wrong = abs(float(other[:,0].mean()-x[:,0].mean()))
        require(drift<=1e-9 and effect>1e-6 and wrong>1e-6, "partition control")
        values.extend([drift,effect,wrong])
        del other,changed

    replaced = x.clone()
    rng = np.random.default_rng(97000+d+fold)
    replaced[fit[0]] = torch.from_numpy(rng.standard_normal(d))
    require(torch.equal(x[kept],replaced[kept]), "unchanged inputs")
    center = x[fit].mean(0)
    scale = ((x[fit]-center) @ basis[0]).std(0).clamp_min(1e-6)

    def fixed(data):
        return ((data[kept]-center) @ basis[0])/scale

    frozen = delta(fixed(x),fixed(replaced))
    reconstruction = delta(fixed(x),original[kept])
    require(frozen==0 and reconstruction<=1e-9, "frozen projection")
    refit = transform(replaced,fit)
    a,b = original[kept],refit[kept]
    difference = (a @ a.transpose(1,2) - b @ b.transpose(1,2)).abs().amax(dim=(1,2))
    require(torch.isfinite(difference).all().item(), "nonfinite inner product")
    return [n,fold+1,d,len(fit),len(valid),len(evaluation),err,*values,frozen,reconstruction,
            int((difference>1e-6).sum()),float(difference.min()),float(difference.max())]


def main(dest):
    start = time.monotonic()
    fields = ("rows split width fit validation evaluation direct_error "
              "valid_fit_drift valid_effect valid_wrong_center "
              "eval_fit_drift eval_effect eval_wrong_center frozen_drift frozen_error "
              "other_clients_changed min_gram_change max_gram_change").split()
    rows = []
    for d in (300,4096):
        x = torch.from_numpy(np.random.default_rng(81200+d).standard_normal((15519,d)))
        for sub in (x[:3000],x[3000:13000],x):
            for fold,groups in enumerate(partitions(len(sub))):
                row = run(sub,fold,groups,start+235)
                rows.append(row)
                print("Synthetic",row[:3],"affected",row[-3],"elapsed",round(time.monotonic()-start,1))
    require(len(rows)==22 and time.monotonic()-start<235, "incomplete")
    with dest.open("x",newline="") as stream:
        writer = csv.writer(stream,lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


if __name__=="__main__":
    main(Path(sys.argv[1]))
