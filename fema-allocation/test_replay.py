"""Deterministic test fixtures only. No source labels or evaluation records."""
from copy import deepcopy
import io
from contextlib import redirect_stdout
import unittest
from replay import audit, analyze, contrast, SIZES, CASES, jobs, key, RULES, np
from design import next_share, scales


def fixture(task,fold,seed):
    movie = task=="movie"
    sizes=SIZES[task][fold-1]
    y=({"tp":1,"fp":0,"fn":6276,"value":200/6278,"distinct":1} if movie else
       {"correct":0,"value":0.,"distinct":1})
    constant={"internal":y}
    if not movie:constant["external"]=y
    out={}
    for m,mask,rule in CASES:
        w={"fixed40":.4,"fixed60":.6}.get(rule,.5)
        events=[]
        coins=np.random.default_rng(10*seed+fold).integers(2,size=24)
        for step in range(24):
            sd=scales(m,w)
            ea,eb=1+step*.02,1.
            events.append([w,*sd,.5/m**2,ea,eb,1e-9])
            w=next_share(rule,[ea,eb],[10*1568*(s/sizes[0])**2 for s in sd[:2]],coins[step])
        result=dict(internal=y,threshold=.5 if movie else None,events=events,seconds=1,upload=1,reply=1,max_error=1e-9)
        if movie:result["common"]=y
        elif m==10 and mask=="clean" and rule in RULES:result["external"]=y
        out[key(m,mask,rule)]=result
    return dict(task=task,fold=fold,seed=seed,sizes=sizes,constant=constant,results=out)


class ReplayTests(unittest.TestCase):
    def test_negative(self):
        base=fixture('sound',1,106001)
        audit(base)
        for i in (0,1,2,3,4,7):
            changed=deepcopy(base)
            changed["results"]["10-clean-corrected"]["events"][1][i]+=.001
            with self.assertRaises(ValueError):audit(changed)
        for name in ("external","events"):
            changed=deepcopy(base)
            del changed["results"]["10-clean-equal"][name]
            with self.assertRaises(ValueError):audit(changed)
        with self.assertRaises(ValueError):analyze([base])
        with self.assertRaises(ValueError):analyze([base,base])

    def test_grid(self):
        data=[fixture(*job) for job in jobs()]
        with redirect_stdout(io.StringIO()):
            summaries=analyze(data)
        self.assertIn(b'sound,external,10-clean-corrected,10-clean-equal,20',summaries['contrasts.csv'])
        for row in data:
            if row['task']=='sound':
                row['results']['10-clean-corrected']['external']={'value':row['fold']}
        contrast_row=contrast(data,'sound','external','10-clean-corrected','10-clean-equal')
        self.assertEqual(contrast_row[4:],[20,3,0,3,3,3,20,0,0])


if __name__=='__main__':unittest.main()
