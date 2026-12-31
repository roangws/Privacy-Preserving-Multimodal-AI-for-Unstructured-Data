"""Synthetic replacement checks on the actual record-level preparation and gradient paths."""
import argparse
from collections import Counter
from io import BytesIO
import os
from types import SimpleNamespace
from unittest.mock import patch
from audit_rebuild import ROOT, check, encode

os.environ.pop("FEMA_TRAIN_DEV", None)
from run import C, clipped_blocks, nn, np, prepare, st, torch

TOL = 1e-10


def inputs(task):
    n = 15519 if task == "movie" else 7049
    rng = np.random.default_rng(47281 + n)
    x, y = (rng.normal(size=(n, 64)) for _ in range(2))
    target = (rng.integers(2, size=(n, 23)).astype(float) if task == "movie"
              else np.arange(n) % 223)
    return x, y, target


def process(task, fold, arrays):
    args = SimpleNamespace(task=task, job=fold + 1)
    if task == "movie":
        sample = [torch.from_numpy(a) for a in arrays], {"accepted": 15519}
        with patch.object(st, "sample", return_value=sample) as loader:
            result = prepare(args)
            loader.assert_called_once_with("fresh")
    else:
        x, y, target = arrays
        args.cache = BytesIO()
        np.savez(args.cache, audio=x, video=y, y=target, source=np.arange(len(x)),
                 folds=np.arange(len(x)) % 5, names=np.arange(223))
        args.cache.seek(0)
        result = prepare(args)
        args.cache.close()
    check(result[0] == fold+1, "fold")
    return result[2]


def assignment(task, fold):
    if task == "movie":
        fit, cal, evaluation = torch.arange(11000), torch.arange(11000,13000), torch.arange(13000,15519)
    else:
        ix = torch.arange(7049)
        evaluation = ix[ix % 5 == fold]
        cal = ix[ix % 5 == (fold+1) % 5]
        fit = ix[(ix % 5 != fold) & (ix % 5 != (fold+1) % 5)]
    order = torch.randperm(len(fit), generator=torch.Generator().manual_seed(91000+fold))
    return fit[order], cal, evaluation


def change(arrays, i):
    x, y, t = (a.copy() for a in arrays)
    x[i] = -3*x[i]+1
    y[i] = y[i][::-1]*4
    t[i] = 1-t[i] if t.ndim == 2 else (t[i]+1)%223
    return x, y, t


def compare(old, new):
    check(len(old)==len(new)==3, "blocks")
    norms = torch.stack([(a-b).norm(dim=1) for a,b in zip(old,new)])
    check(torch.isfinite(norms).all().item(), "nonfinite difference")
    return norms, set(torch.where(norms.amax(dim=0)>TOL)[0].tolist())


def changed_slots(original, other):
    mask = torch.zeros(len(original[0]), dtype=torch.bool)
    for a,b in zip(original, other, strict=True):
        check(a.shape==b.shape, "shape")
        mask |= ((a-b).abs().reshape(len(a),-1).amax(dim=1)>TOL)
    return set(torch.where(mask)[0].tolist())


def check_layout(task, fold):
    arrays = inputs(task)
    ids = assignment(task,fold)
    baseline = process(task,fold,arrays)
    for order, partition in zip(ids,baseline,strict=True):
        check(torch.equal(partition[2],torch.from_numpy(arrays[2])[order]), "assignment")
    torch.manual_seed(62211+fold)
    model = st.Fusion()
    if task=="sound":
        model.head = nn.Linear(32,223)
    ref = clipped_blocks(model,baseline[0],C,10)
    pooled = clipped_blocks(model,baseline[0],C,1)
    check(all(torch.allclose(a.sum(0),b[0],atol=TOL,rtol=0)
              for a,b in zip(ref,pooled)), "pooled control")
    max_local, max_pooled, other_changes = 0.,0.,0
    positions = torch.arange(len(ids[0])).tensor_split(10)
    for j,group in enumerate(positions):
        slot = int(group[0])
        perturbed = process(task,fold,change(arrays,int(ids[0][slot])))
        masks = [changed_slots(old,new) for old,new in zip(baseline,perturbed)]
        check(masks==[{slot},set(),set()], "slot isolation")
        current = clipped_blocks(model,perturbed[0],C,10)
        direct = clipped_blocks(model,perturbed[0],C,1)
        dev, changed = compare(ref,current)
        pooled_dev,_ = compare(pooled,direct)
        other_changes += len(changed - {j})
        check(changed=={j}, "unrelated client")
        check(torch.allclose(dev[:,j],pooled_dev[:,0],atol=TOL,rtol=0), "pooled change")
        max_local=max(max_local,float(dev.max()))
        max_pooled=max(max_pooled,float(pooled_dev.max()))
        check(max(max_local,max_pooled)<=2*C+TOL,"sensitivity")
    clients=[]
    for role in (1,2):
        perturbed=process(task,fold,change(arrays,int(ids[role][0])))
        _,changed=compare(ref,clipped_blocks(model,perturbed[0],C,10))
        clients.append(len(changed))
        check(changed_slots(baseline[role],perturbed[role]),"empty intervention")
        if role==2:
            check(not changed and not any(changed_slots(baseline[r],perturbed[r]) for r in (0,1)),
                  "evaluation affected fitting")
    return dict(task=task,layout=fold+1,fitting=len(ids[0]),calibration=len(ids[1]),evaluation=len(ids[2]),
                substitutions=len(positions),unrelated_clients=other_changes,
                largest_client_change=f"{max_local:.10f}",largest_pooled_change=f"{max_pooled:.10f}",
                limit=2*C,calibration_affected=clients[0],evaluation_affected=clients[1])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args=parser.parse_args()
    for role,counts in enumerate((3,1,1)):
        hist=Counter(i for f in range(5) for i in assignment("sound",f)[role].tolist())
        check(len(hist)==7049 and set(hist.values())=={counts},"rotating roles")
    result=[check_layout("movie",0)]+[check_layout("sound",i) for i in range(5)]
    path=ROOT/"projection-check.csv"
    if args.write:
        with path.open("xb") as stream:
            stream.write(encode(result))
    if not args.write:
        import csv
        with path.open() as file:
            stored=list(csv.DictReader(file))
        check(len(stored)==len(result),"layouts")
        for row,prior in zip(result,stored):
            for field,x in row.items():
                if field.startswith("largest_"):
                    check(abs(float(prior[field])-float(x))<1e-7,"numeric tolerance")
                else:
                    check(str(x)==prior[field],"result mismatch")
    print("PASS 60 artificial fitting replacements, 6 calibration and 6 evaluation controls")


if __name__ == "__main__":
    main()
