"""Exercise the original scoring loops with synthetic data and controlled logits."""
import contextlib
import csv
import io
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch
import numpy as np
import torch
import study
import attribution
import fresh
import report
import audit_fresh
import audit_replay
from audit_selection import CASES, CUTS, FIELDS, SIZES, best, check, reference, verify


def completion(selections, scored):
    check(scored==9*selections, "early evaluation")


def chosen(actual, valid, offset):
    check(actual==max(best(valid,offset))/1000, "wrong threshold")


def reject(fn,*args):
    try:
        fn(*args)
    except ValueError:
        return 1
    raise ValueError("negative control passed")


def run(name, block, valid, evaluation, deadline):
    # A block denotes a fold except for fresh, where it is a four-seed worker.
    n = dict(small=3000,large=10000,replay=10000,fresh=15519)[name]
    size = SIZES[name]
    ids = torch.arange(n)
    if name=="fresh":
        fit, val, test = ids[:11000],ids[11000:13000],ids[13000:]
        seeds = range(21001+4*block,21005+4*block)
        arms = audit_fresh.ARMS
    else:
        membership = ids//(n//5)
        test = ids[membership==block]
        val = ids[membership==((block+1)%5)]
        fit = ids[(membership!=block) & (membership!=((block+1)%5))]
        seeds = report.SEEDS["small" if name=="small" else "large"]
        arms = audit_replay.ARMS if name=="replay" else report.ARMS+(
            ["label_sorted"] if name=="large" else [])
    # Float probabilities and label masks are separate from the integer oracle.
    p = torch.tensor(([.075,.125,.175,.225,.375,.425,.475,.525]*3)[:23])
    labels = torch.zeros((n,23))
    labels[fit,0] = 1
    for subset,mode in [(val,valid),(test,evaluation)]:
        labels[subset] = (p>=dict(low=.15,high=.40,plateau=.25,empty=1.)[mode]).double()
    tags = (ids+1).double().reshape(-1,1)
    data = [tags,tags.clone(),labels]
    projections = fitted = scored = evaluations = 0
    real_scores = study.scores
    trace = []

    def project(x, index):
        nonlocal projections
        check(torch.equal(ids[index],fit),"projection rows")
        projections += 1
        return x

    def membership_check(a,b,index,allow_empty=False):
        for v in (a,b):
            check(torch.equal(v,tags[index]) or not torch.count_nonzero(v), "wrong features")
        check(allow_empty or torch.count_nonzero(a) or torch.count_nonzero(b),"empty features")

    def fake_fit(base,arm,train,seed,fold,server,end,diagnostics=None,**kwargs):
        nonlocal fitted
        check(time.monotonic()<deadline and scored==9*fitted and evaluations==0,"order or deadline")
        membership_check(*train[:2],fit)
        check(torch.equal(train[2],labels[fit]),"training labels")
        pos = fitted
        trace.append(seed)
        fitted += 1
        if diagnostics is not None:
            diagnostics["shares"].append(.5)
        logits = torch.logit(p+.05*(pos%2))
        calls = 0

        def predict(a,b):
            nonlocal calls
            calls += 1
            if calls==1:
                check(pos==fitted-1 and scored==9*pos,"validation order")
                membership_check(a,b,val)
            else:
                completion(size,scored)
                membership_check(a,b,test,True)
            return logits.expand(len(a),-1)

        return predict,dict(sum_error=0.,encrypted_steps=0)

    def score(pred, truth):
        nonlocal scored,evaluations
        result = real_scores(pred, truth)
        if scored<9*fitted:
            i,j = divmod(scored,9)
            check(fitted==i+1 and torch.equal(truth,labels[val]), "validation labels")
            wanted = (p+.05*(i%2)>=CUTS[j]/1000).expand_as(truth)
            check(torch.equal(pred,wanted), "candidate decisions")
            expected = reference(valid,50*(i%2),CUTS[j])
            check(abs(result["micro"]-float(expected))<1e-10,"candidate score")
            scored += 1
        else:
            completion(size,scored)
            check(torch.equal(truth,labels[test]),"evaluation labels")
            evaluations += 1
        return result

    with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as scope:
        folder = Path(tmp)
        scope.enter_context(contextlib.redirect_stdout(io.StringIO()))
        for func,new in [("project",project),("fit",fake_fit),("scores",score),
                         ("independent",lambda *_: {})]:
            scope.enter_context(patch.object(study,func,new))
        scope.enter_context(patch.object(attribution,"bootstrap",lambda *_:np.zeros((5000,7))))
        driver = {"fresh":fresh.run,"replay":attribution.replay}.get(name,study.fold_run)
        driver("large" if name=="replay" else name,data,dict(accepted=n,scanned=15552),
               block,(None,None,None),folder,deadline)
        with (folder/f"{name}-{block+1}.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
    check(projections==2 and len(rows)==fitted==size and evaluations>=size, "incomplete execution")
    completion(fitted,scored)
    keys = {(int(row["seed"]),row["arm"]) for row in rows}
    check(keys=={(s,a) for s in seeds for a in arms}, "conditions")
    wrong_source = wrong_tie = common = 0
    values, selected = [], []
    for pos,r in enumerate(rows):
        offset = 50*(pos%2)
        check(trace[pos]==int(r["seed"]), "seed order")
        threshold = float(r["threshold"])
        chosen(threshold,valid,offset)
        selected.append(round(threshold*1000))
        value = float(r["micro"])
        check(abs(value-float(reference(evaluation,offset,selected[-1])))<1e-10,"exported score")
        values.append(value)
        if name=="fresh":
            # Centralized is the first condition of every even-length seed block.
            chosen(float(r["common_threshold"]),valid,0)
            ref = reference(evaluation,offset,max(best(valid,0)))
            check(abs(float(r["common_micro"])-float(ref))<1e-10,"common score")
            common += 1
        if (valid,evaluation)==("low","high"):
            wrong_source += reject(chosen,max(best(evaluation,offset))/1000,valid,offset)
        if valid in ("plateau","empty"):
            wrong_tie += reject(chosen,min(best(valid,offset))/1000,valid,offset)
    return [name,block+1,valid,evaluation,fitted,scored,*selected[:2],
            f"{sum(values)/size:.12f}",common,wrong_source,wrong_tie,reject(completion,size,scored-1)]


def main(dest):
    start = time.monotonic()
    output = []
    for name in SIZES:
        for block in range(5):
            cases = [run(name,block,v,e,start+235) for v,e in CASES]
            output.extend(cases)
            print(name,block+1,len(cases),"cases completed",flush=True)
    records = [dict(zip(FIELDS,map(str,r),strict=True)) for r in output]
    check(verify(records)==3625 and time.monotonic()-start<235,"coverage or timeout")
    with dest.open("x",newline="") as stream:
        writer = csv.writer(stream,lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(output)
    print("PASS synthetic threshold tests",round(time.monotonic()-start,2),"seconds")


if __name__=="__main__":
    main(Path(sys.argv[1]))
