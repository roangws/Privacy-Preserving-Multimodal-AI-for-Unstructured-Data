"""Local pilot with atomic results, per-condition restart and fail-closed validation."""
from pathlib import Path
import json, time, hashlib, os, sys, math, tempfile, platform, threading, traceback
from datetime import datetime, timezone
from importlib.metadata import version
import numpy as np
from scipy.special import expit
from dp_accounting import rdp, NeighboringRelation, GaussianDpEvent
import tenseal as ts
import fcntl

D=Path(__file__).resolve().parent
P=D.parent
N=15552
K=10
T=10
SEEDS=range(41,46)
MODES=['plot','poster','central','federated','clipped','uniform','adaptive']
DELTA=1e-5
SIGMA=12.
SPLIT=301
NOW=time.monotonic
START=NOW()
def stamp():return datetime.now(timezone.utc).isoformat()
def write(file,obj):
    tmp=file.with_suffix('.partial')
    tmp.write_text(json.dumps(obj,allow_nan=False,indent=2)+'\n')
    os.replace(tmp,file)
state={'started':stamp(),'state':'testing','done':0,'planned':len(SEEDS)*len(MODES)}
stop=threading.Event()
def pulse():
    while not stop.wait(3):
        write(D/'status.json',dict(state,heartbeat=stamp()))
def deadline():
    if NOW()-START>=86400:raise TimeoutError('Local 24h deadline')
def features():
    ref=json.loads((P/'input-checks.json').read_text())
    with np.load(P/'.cache/mmimdb-train-dev.npz',allow_pickle=False) as data:
        arrays={k:data[k] for k in ref}
    for k,v in arrays.items():
        assert list(v.shape)==ref[k]['shape'] and hashlib.sha256(v).hexdigest()==ref[k]['sha256']
    assert len(np.unique(arrays['imdb_ids']))==18160
    def norm(v):
        v=v.astype(np.float64)
        return 10*v/np.maximum(1e-15,np.linalg.norm(v,axis=1,keepdims=True))
    x=np.column_stack([np.ones(18160),norm(arrays['features']),norm(arrays['vgg_features'])])
    y=arrays['genres'].astype(np.float64)
    assert x.shape==(18160,4397) and y.shape==(18160,23)
    assert np.isfinite(x).all() and set(np.unique(y))=={0,1}
    return x,y

def accounting():
    acc=rdp.RdpAccountant(neighboring_relation=NeighboringRelation.REPLACE_ONE)
    acc.compose(GaussianDpEvent(SIGMA),count=T)
    np.testing.assert_allclose(acc.rdp,T*np.array(acc.orders)*2/SIGMA**2,rtol=1e-10)
    return dict(epsilon=float(acc.get_epsilon(DELTA)),delta=DELTA,noise_multiplier=SIGMA,adjacency='replace one movie',rounds=T)

def score(pred,y):
    tp=(pred*y).sum(0)
    den=pred.sum(0)+y.sum(0)
    return dict(micro=float(2*tp.sum()/max(1,den.sum())),macro=float(np.mean(2*tp/np.maximum(1,den))))

def grad(x,y,w,clip):
    # The gradient of a linear layer is a rank-one outer product per record.
    err=(expit(x@w)-y)*(1+3*y)/y.shape[1]
    if not clip:return x.T@err
    en=np.linalg.norm(err,axis=1)
    blocks=[]
    for z in (x[:,:SPLIT],x[:,SPLIT:]):
        scale=np.maximum(1.,np.linalg.norm(z,axis=1)*en)
        blocks.append(z.T@(err/scale[:,None]))
    return np.vstack(blocks)

def adapt(g):
    rms=[np.sqrt(np.mean(v*v)) for v in (g[:SPLIT],g[SPLIT:])]
    return float(np.clip(rms[0]/max(sum(rms),1e-15),.25,.75))

def he_context():
    ctx=ts.context(ts.SCHEME_TYPE.CKKS,poly_modulus_degree=8192,coeff_mod_bit_sizes=[60,40,40,60],n_threads=2)
    ctx.global_scale=2**40
    key=ctx.secret_key()
    ctx.make_context_public()
    assert not ctx.is_private()
    return ctx,key

def shadow(parts,reference,ctx,key):
    tic=NOW()
    size=0
    down=0
    error=0.
    for start in range(0,reference.size,4096):
        stop=min(start+4096,reference.size)
        total=None
        for part in parts:
            payload=ts.ckks_vector(ctx,part.ravel()[start:stop]).serialize()
            size+=len(payload)
            received=ts.ckks_vector_from(ctx,payload)
            if total is None:total=received
            else:total+=received
        blob=total.serialize()
        down+=len(blob)
        recovered=np.array(ts.ckks_vector_from(ctx,blob).decrypt(key))
        target=reference.ravel()[start:stop]
        assert np.isfinite(recovered).all() and recovered.shape==target.shape
        error=max(error,float(np.max(np.abs(recovered-target))))
    assert error<1e-5
    return dict(max_abs_error=error,seconds=NOW()-tic,client_bytes=size,aggregate_bytes=down,plain_client_bytes=sum(v.nbytes for v in parts))

def checks():
    a=accounting()
    rng=np.random.default_rng(682)
    x=rng.normal(size=(8,310))
    y=rng.integers(0,2,(8,3))
    w=rng.normal(size=(310,3))*.01
    g=grad(x,y,w,True)
    test=np.zeros_like(w)
    for xi,yi in zip(x,y):
        raw=np.outer(xi,(expit(xi@w)-yi)*(1+3*yi)/3)
        for sl in [slice(None,SPLIT),slice(SPLIT,None)]:
            test[sl]+=raw[sl]/max(1.,np.linalg.norm(raw[sl]))
    np.testing.assert_allclose(g,test,atol=1e-12)
    def objective(v):
        z=x@v
        return np.sum((1+3*y)*(np.logaddexp(0,z)-y*z))/3
    u=rng.normal(size=w.shape)
    fd=(objective(w+1e-6*u)-objective(w-1e-6*u))/2e-6
    np.testing.assert_allclose(fd,(grad(x,y,w,False)*u).sum(),rtol=1e-6)
    m=score(np.array([[1,0],[0,1],[0,0]]),np.array([[1,0],[1,1],[0,0]]))
    assert abs(m['micro']-.8)<1e-12 and abs(m['macro']-5/6)<1e-12
    assert abs(adapt(np.ones_like(w))-.5)<1e-12
    for share in [.25,.5,.75]:
        assert abs(sum((2/(SIGMA/math.sqrt(v)))**2 for v in (share,1-share))-(2/SIGMA)**2)<1e-12
    return a

def fit(x,y,seed,mode,he):
    rng=np.random.default_rng(seed)
    private_noise=np.random.default_rng()
    w=rng.normal(0,.005,size=(x.shape[1],23))
    ids=np.array_split(rng.permutation(N),K)
    assert np.array_equal(np.sort(np.concatenate(ids)),np.arange(N))
    if mode in ['plot','poster','central']:ids=[np.arange(N)]
    data=[(x[j],y[j]) for j in ids]
    xx=x[N:].copy()
    if mode in ['plot','poster']:
        hide=slice(SPLIT,None) if mode=='plot' else slice(1,SPLIT)
        data[0][0][:,hide]=0
        xx[:,hide]=0
    clip=mode in ['clipped','uniform','adaptive']
    noisy=mode in ['uniform','adaptive']
    enc=[]
    shares=[]
    seconds=0.
    share=.5
    for step in range(T):
        deadline()
        state['round']=step+1
        tic=NOW()
        parts=[grad(u,v,w,clip) for u,v in data]
        if noisy:
            shares.append(share)
            for c in parts:
                for z,p in [(c[:SPLIT],share),(c[SPLIT:],1-share)]:
                    z+=private_noise.normal(0,SIGMA/math.sqrt(K*p),z.shape)
        total=sum(parts)
        w-=total/N
        if mode=='adaptive':share=adapt(total)
        assert np.isfinite(w).all()
        seconds+=NOW()-tic
        if he is not None:enc.append(shadow(parts,total,*he))
    return dict(seed=seed,mode=mode,seconds=seconds,shares=shares,encrypted_checks=enc,**score((xx@w)>=0,y[N:])),w

def main():
    assert __debug__
    version_id=hashlib.sha256(b''.join((D/v).read_bytes() for v in ['run.py','protocol.md','requirements.txt'])+(P/'input-checks.json').read_bytes()).hexdigest()
    dest=D/'runs'/version_id[:12]
    dest.mkdir(parents=True,exist_ok=True)
    state['run']=dest.name
    acct=checks()
    x,y=features()
    state['state']='running'
    rows=[]
    for seed in SEEDS:
        central=None
        for mode in MODES:
            deadline()
            file=dest/f'{seed}-{mode}.json'
            state.update(seed=seed,condition=mode,round=0)
            if file.exists() and mode not in ('central','federated'):
                row=json.loads(file.read_text())
                assert row['mode']==mode and row['seed']==seed
            else:
                he=he_context() if mode=='adaptive' and seed==41 else None
                row,w=fit(x,y,seed,mode,he)
                if mode=='central':central=w
                if mode=='federated':
                    np.testing.assert_allclose(w,central,rtol=1e-8,atol=1e-10)
                write(file,row)
            rows.append(row)
            state['done']=len(rows)
            print(seed,mode,round(row['micro'],4),round(row['macro'],4),flush=True)
    he=[h for row in rows for h in row['encrypted_checks']]
    assert len(he)==T and all(v['max_abs_error']<1e-5 for v in he)
    assert len(rows)==35 and all(0<=row[m]<=1 for row in rows for m in ['micro','macro'])
    result=dict(version=version_id,accounting=acct,hardware=platform.platform(),
      environment={k:version(k) for k in ('numpy','scipy','tenseal','dp-accounting')},seconds=NOW()-START,
      completed=stamp(),runs=rows)
    write(dest/'report.json',result)
    state.update(state='complete',report=str(dest.relative_to(D)/'report.json'))
if __name__=='__main__':
    with (D/'.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        worker=threading.Thread(target=pulse,daemon=True)
        worker.start()
        try:main()
        except BaseException as exc:
            state.update(state='failed',reason=repr(exc))
            raise
        finally:
            stop.set()
            worker.join()
            write(D/'status.json',dict(state,heartbeat=stamp()))
