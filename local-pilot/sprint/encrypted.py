"""Separate engineering check. The encrypted sum drives all ten updates.
Uses the same MM-IMDb development protocol with fresh noise. No raw updates are saved.
"""
from run import D, write, features, grad, score, he_context, adapt, SEEDS, T, N, K, SIGMA, SPLIT, NOW, stamp, deadline, checks
from pathlib import Path
import numpy as np
import tenseal as ts
import fcntl,hashlib,json,os
def encrypt_sum(blocks,ctx,key):
    assert len(blocks)==K and not ctx.is_private()
    t0=NOW()
    answer=np.empty(blocks[0].size)
    up=down=0
    for i in range(0,answer.size,4096):
        summed=None
        for block in blocks:
            buf=ts.ckks_vector(ctx,block.ravel()[i:i+4096]).serialize()
            up+=len(buf)
            on_server=ts.ckks_vector_from(ctx,buf)
            if summed is None:summed=on_server
            else:summed+=on_server
        blob=summed.serialize()
        down+=len(blob)
        answer[i:i+4096]=ts.ckks_vector_from(ctx,blob).decrypt(key)
    return answer.reshape(blocks[0].shape),dict(seconds=NOW()-t0,upload=up,download=down)
def simulate(x,y,seed):
    rng=np.random.default_rng(seed)
    noise=np.random.default_rng()
    w=rng.normal(0,.005,size=(x.shape[1],23))
    clients=np.array_split(rng.permutation(N),K)
    assert np.array_equal(np.sort(np.concatenate(clients)),np.arange(N))
    data=[(x[c],y[c]) for c in clients]
    public,key=he_context()
    steps=[]
    share=.5
    start=NOW()
    for step in range(1,T+1):
        deadline()
        beat.update(seed=seed,step=step,state='running',heartbeat=stamp())
        write(D/'encrypted-status.json',beat)
        parts=[grad(u,v,w,True) for u,v in data]
        for part in parts:
            part[:SPLIT]+=noise.normal(0,SIGMA/np.sqrt(K*share),part[:SPLIT].shape)
            part[SPLIT:]+=noise.normal(0,SIGMA/np.sqrt(K*(1-share)),part[SPLIT:].shape)
        recovered,metrics=encrypt_sum(parts,public,key)
        err=float(np.max(np.abs(recovered-sum(parts))))
        assert err<1e-5 and np.isfinite(recovered).all()
        steps.append(dict(step=step,text_share=share,error=err,**metrics))
        w-=recovered/N
        share=adapt(recovered)
    return dict(seed=seed,steps=steps,seconds=NOW()-start,**score(x[N:]@w>=0,y[N:]))
def main():
    if not __debug__:raise RuntimeError('Enable assertions')
    h=hashlib.sha256()
    for f in ['encrypted.py','run.py','requirements.txt','protocol.md','../input-checks.json']:h.update((D/f).read_bytes())
    folder=D/'encrypted-runs'/h.hexdigest()[:12]
    folder.mkdir(parents=True,exist_ok=True)
    beat.update(folder=str(folder.relative_to(D)),started=stamp(),done=0,planned=len(SEEDS))
    checks()
    x,y=features()
    for seed in SEEDS:
        file=folder/f'{seed}.json'
        if not file.exists():
            row=simulate(x,y,seed)
            write(file,row)
        else:row=json.loads(file.read_text())
        assert row['seed']==seed and len(row['steps'])==T and all(s['error']<1e-5 for s in row['steps'])
        beat['done']+=1
        print(seed,row['micro'],row['macro'],flush=True)
    beat.update(state='complete',heartbeat=stamp())
    write(D/'encrypted-status.json',beat)
if __name__=='__main__':
    beat={}
    with (D/'.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:main()
        except BaseException as ex:
            beat.update(state='failed',reason=repr(ex),heartbeat=stamp())
            write(D/'encrypted-status.json',beat)
            raise
