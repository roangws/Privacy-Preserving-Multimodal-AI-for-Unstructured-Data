"""Artificial session test only. No participant records or files are read."""
from collections import Counter
from fractions import Fraction
import csv
import io
import sys

LABEL = {"ang":0, "sad":1, "neu":2, "hap":3, "exc":3}
SESSIONS = set(range(1, 6))


def check(test, name):
    if not test:
        raise ValueError(name)


def index(rows):
    keyed = {k:(s, actor, val) for k,s,actor,val in rows}
    check(len(keyed) == len(rows), "duplicate ID")
    return keyed


def align(annotations, audio, face):
    truth, a, v = map(index, (annotations, audio, face))
    check(set(truth) == set(a) == set(v), "unpaired")
    out, speaker_sessions = [], {}
    for k, (session, actor, code) in truth.items():
        check(a[k][:2] == v[k][:2] == (session, actor), "alignment")
        check(session in SESSIONS and actor and k, "identity")
        check(speaker_sessions.setdefault(actor, session) == session, "speaker overlap")
        check(code in LABEL or code == "xxx", "label")
        if code != "xxx":
            out.append((k, session, actor, LABEL[code], a[k][2], v[k][2]))
    return out


def rotations(records):
    require_once = Counter()
    for outer in range(1, 6):
        valid = outer % 5 + 1
        parts = [[i for i,r in enumerate(records) if r[1] in group]
                 for group in [SESSIONS-{outer,valid}, {valid}, {outer}]]
        for ix in parts:
            check({records[i][3] for i in ix} == set(range(4)), "class absent")
        for col in range(3):
            groups = [{records[i][col] for i in ix} for ix in parts]
            check(sum(map(len,groups)) == len(set.union(*groups)), "overlap")
        require_once.update(parts[2])
        yield parts
    check(require_once == Counter(range(len(records))), "evaluation coverage")


def scores(truth, pred):
    check(len(truth) == len(pred) and set(truth) == set(range(4)), "support")
    check(set(pred) <= set(range(4)), "invalid predictions")
    hits = Counter(t for t,p in zip(truth,pred) if t == p)
    return Fraction(sum(hits.values()),len(truth)), sum(Fraction(hits[i],truth.count(i)) for i in range(4))/4


def tests():
    labels = list(LABEL) + ["xxx"]
    rows = [(100*s+i, s, 10*s+i%2, labels[(i//2)%6]) for s in range(1,6) for i in range(72)]
    a = [(k,s,p,i) for i,(k,s,p,_) in enumerate(rows)]
    v = [(k,s,p,i+1000) for i,(k,s,p,_) in enumerate(rows)][::-1]
    records = align(rows,a,v)
    check(len(records) == 300 and all(r[5]-r[4] == 1000 for r in records), "join")
    check(Counter(r[3] for r in records) == {0:60,1:60,2:60,3:120}, "mapping")
    blocks = list(rotations(records))
    check([list(map(len,b)) for b in blocks] == [[180,60,60]]*5, "partitions")
    check(scores([0,0,1,2,3],[0,0,1,0,0]) == (Fraction(3,5),Fraction(1,2)), "metrics")
    k,s,p,_ = rows[0]
    def swap_actor(data):
        return [(key,sess,20 if key == k else speaker,val) for key,sess,speaker,val in data]
    bad = [
        lambda: align(rows,a[:-1],v), lambda: align(rows,a,v[1:]),
        lambda: align(rows+[rows[0]],a,v), lambda: align(rows,a+a[:1],v),
        lambda: align(rows,[(k,s+1,p,0)]+a[1:],v),
        lambda: align(rows,a,[(k,s,p+1,0)]+v[:-1]),
        lambda: align([(k,s,p,"")]+rows[1:],a,v),
        lambda: align(*map(swap_actor,(rows,a,v))),
        lambda: list(rotations([r for r in records if r[1] != 1 or r[3] != 0])),
        lambda: scores([0,1,2,3],[0,1,2]), lambda: scores([0,1,2,3],[0,1,2,9]),
        lambda: scores([0,1,2],[0,1,2])]
    for invalid in bad:
        try:
            invalid()
        except ValueError:
            continue
        raise ValueError("invalid fixture accepted")
    return records, blocks[0], len(bad)


def exercise(records, split):
    import train
    from train import torch, st, ts, mp, time, nn
    started = time.monotonic()
    deadline = started + 110
    torch.manual_seed(95920)
    full = (torch.randn(len(records),64), torch.randn(len(records),64))
    def features(matrix):
        check(torch.isfinite(matrix).all().item(), "finite features")
        return st.project(matrix,torch.tensor(split[0]))
    try:
        features(torch.full((len(records),64),float("nan")))
    except ValueError:
        pass
    else:
        raise ValueError("nonfinite features accepted")
    a,v = map(features, full)
    target = torch.tensor([r[3] for r in records])
    base = st.Fusion()
    base.head = nn.Linear(32,4)
    ctx = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=8192,
                     coeff_mod_bit_sizes=[60,40,40,60], n_threads=1)
    ctx.global_scale = 2**40
    key = ctx.secret_key()
    ctx.make_context_public()
    public = ctx.serialize(save_public_key=True, save_secret_key=False,
                           save_galois_keys=False, save_relin_keys=False)
    spawn = mp.get_context("spawn")
    parent, child = spawn.Pipe()
    proc = spawn.Process(target=st.coordinator, args=(child,public), daemon=True)
    proc.start()
    child.close()
    try:
        check(st.receive(parent) == "ready", "coordinator")
        frozen = {}
        steps = 0
        for arm in train.ARMS:
            model, stats = train.fit(base,arm,tuple(t[split[0]] for t in (a,v,target)),
                                     (ctx,key,parent), 96920, deadline)
            steps += stats["encrypted_steps"]
            check(stats["steps"] == 24 and stats["sum_error"] < 1e-5, "update")
            frozen[arm] = model
        with torch.no_grad():
            for arm, model in frozen.items():
                for indices in split[1:]:
                    logits = model(*train.transform(a[indices], v[indices], arm))
                    check(torch.isfinite(logits).all().item(), "scores")
                    pred = logits.argmax(1)
                    top, macro = scores(target[indices].tolist(), pred.tolist())
                    check(float(top) == int((pred==target[indices]).sum()) / len(indices), "top1")
                    check(0 <= macro <= 1, "macro")
        parent.send(None)
        proc.join(5)
        check(proc.exitcode == 0 and steps == 120, "completion")
        return len(frozen),steps
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(3)
        parent.close()


if __name__ == "__main__":
    records, split, rejected = tests()
    if sys.argv[1:] == ["--exercise"]:
        fits, steps = exercise(records, split)
        print("synthetic_utterances,retained,ambiguous,rotations,malformed_records_rejected,nonfinite_rejected,fit_paths,encrypted_steps")
        print(f"360,{len(records)},60,5,{rejected},1,{fits},{steps}")
    else:
        check(len(sys.argv)==1,"arguments")
        print(f"PASS synthetic sessions only, 5 rotations, {rejected} rejections")
