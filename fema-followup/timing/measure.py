"""Synthetic timing only. Run from run.sh with a new output directory."""
import os, sys, platform, time, json, csv, math, subprocess, hashlib, statistics
from pathlib import Path
from multiprocessing import get_context
ROOT=Path(os.environ['FEMA_CHECKS']).resolve()
sys.path.insert(0,str(ROOT/'rebuild'))
import run as r
from run import torch, nn, np, ts, st, sound, require
LAYOUTS=[('movie',11000,23),('sound',4229,223),('emotion',4371,6)]
clock=time.perf_counter
def raw_worker(pipe):
    pipe.send('ready')
    while True:
        parts=pipe.recv()
        if parts is None: break
        assert len(parts)==10
        parts=[np.frombuffer(blob,dtype='<f8') for blob in parts]
        total=parts[0].copy()
        for p in parts[1:]: total+=p
        pipe.send(total.tobytes())
    pipe.close()
def raw(messages,conn):
    up=down=0
    decoded=[]
    for block in messages.split(4096,1):
        parts=[row.contiguous().numpy().astype('<f8',copy=False).tobytes() for row in block]
        conn.send(parts)
        result=st.receive(conn)
        decoded.extend(np.frombuffer(result,dtype='<f8').tolist())
        up+=sum(map(len,parts))
        down+=len(result)
    value=torch.tensor(decoded)
    assert value.numel()==messages.shape[1] and torch.isfinite(value).all()
    return value,up,down
def pair(rep,index,ck,plain,end):
    name,n,k=LAYOUTS[index]
    seed=45321+index*100+rep
    torch.manual_seed(seed)
    labels=torch.randint(2,(n,k)).double() if k==23 else torch.randint(k,(n,))
    batch=torch.randn(n,48),torch.randn(n,48),labels
    base=st.Fusion()
    if k!=23: base.head=nn.Linear(32,k)
    d=sum(p.numel() for p in base.parameters())
    assert d==3136+33*k
    traces=[]
    native=sound.aggregate
    def tap(x,server):
        traces.append(x)
        return native(x,server)
    row=dict(layout=name,repeat=rep,seed=seed,rows=n,coordinates=d,blocks=math.ceil(d/4096))
    order=['clear','ckks'][::(-1 if rep%2 else 1)]
    row['first']=order[0]
    for path in order:
        sound.aggregate=tap
        try:
            start=clock()
            _,stats,events=r.train(base,batch,'adaptive10' if path=='ckks' else 'clear10',ck,end)
            row[path+'_fit_s']=clock()-start
        finally:
            sound.aggregate=native
        assert stats['steps']==len(events)==24 and stats['clients']==10 and stats['multiplier']==10
        assert stats['encrypted_steps']==(24 if path=='ckks' else 0)
        if path=='ckks':
            row.update(fit_error=stats['max_error'],fit_upload=stats['upload'],fit_reply=stats['reply'])
    assert len(traces)==24 and all(t.shape==(10,d) and not t.requires_grad for t in traces)
    for path in reversed(order):
        f,server=(native,ck) if path=='ckks' else (raw,plain)
        assert time.monotonic()<end
        start=clock()
        result=[f(x,server) for x in traces]
        row[path+'_replay_s']=clock()-start
        row[path+'_replay_upload']=sum(v[1] for v in result)
        row[path+'_replay_reply']=sum(v[2] for v in result)
        err=max((v[0]-x.sum(0)).abs().max().item() for x,v in zip(traces,result,strict=True))
        assert err<1e-5 and (path=='ckks' or err<1e-12)
        row[path+'_replay_error']=err
    assert row['clear_replay_upload']==24*10*d*8 and row['clear_replay_reply']==24*d*8
    return row
def info():
    def cpu(key):
        return subprocess.check_output(['sysctl','-n',key],text=True).strip() if sys.platform=='darwin' else None
    src=['aggregate.py','rebuild/run.py','real/study.py','sound/train.py','real/requirements.txt']
    return dict(cpu=cpu('machdep.cpu.brand_string'),ram=cpu('hw.memsize'),cores=cpu('hw.ncpu'),
        platform=platform.platform(),python=platform.python_version(),numpy=np.__version__,
        torch=torch.__version__,tenseal=ts.__version__,threads=torch.get_num_threads(),
        source_sha256={k:hashlib.sha256((ROOT/k).read_bytes()).hexdigest() for k in src})
def main(dest):
    assert __debug__ and r.STEPS==24 and r.C==.25 and sound.WIDTH==4096
    assert (torch.__version__.split('+')[0],np.__version__,ts.__version__)==('2.16.0','2.6.0','0.3.18')
    dest.mkdir(exist_ok=False)
    (dest/'host.json').write_text(json.dumps(info(),indent=2)+'\n')
    end=time.monotonic()+200
    ctx=ts.context(ts.SCHEME_TYPE.CKKS,poly_modulus_degree=8192,coeff_mod_bit_sizes=[60,40,40,60],n_threads=1)
    ctx.global_scale=2**40
    key=ctx.secret_key()
    ctx.make_context_public()
    assert not ctx.is_private()
    blob=ctx.serialize(save_public_key=True,save_secret_key=False,save_galois_keys=False,save_relin_keys=False)
    mp=get_context('spawn')
    workers=[]
    try:
        for fn,extra in [(st.coordinator,(blob,)),(raw_worker,())]:
            parent,child=mp.Pipe()
            proc=mp.Process(target=fn,args=(child,*extra),daemon=True)
            proc.start();child.close()
            workers.append((proc,parent))
            assert st.receive(parent)=='ready'
        ck=(ctx,key,workers[0][1]); plain=workers[1][1]
        with (dest/'pairs.csv').open('x',newline='') as out:
            writer=None
            for rep in range(7):
                for j in range(3):
                    row=pair(rep,(rep+j)%3,ck,plain,end)
                    if writer is None:
                        writer=csv.DictWriter(out,fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row);out.flush()
                    print('warmup' if rep==0 else rep,row['layout'],round(row['clear_fit_s'],3),round(row['ckks_fit_s'],3),flush=True)
                    assert time.monotonic()<end
        for proc,pipe in workers:
            pipe.send(None);proc.join(5)
            assert proc.exitcode==0
        print('COMPLETE')
    finally:
        for proc,pipe in workers:
            if proc.is_alive():proc.terminate();proc.join(3)
            pipe.close()
if __name__=='__main__':main(Path(sys.argv[1]))
