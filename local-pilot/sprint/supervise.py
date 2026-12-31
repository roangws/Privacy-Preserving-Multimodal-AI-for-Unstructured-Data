"""Launch an isolated local experiment or resume a previously interrupted one on macOS."""
import sys,os,json,subprocess,time,shutil,fcntl,signal,argparse
from pathlib import Path
from datetime import datetime,timezone
from verify import inputs,phase,read,require,D
from audit import check

def now():return datetime.now(timezone.utc).isoformat()
def record(p,kind,**fields):
    with (p/'events.jsonl').open('a') as f:
        f.write(json.dumps(dict(time=now(),event=kind,**fields))+'\n')
def command(folder,program,seconds,status=None):
    start=time.monotonic()
    prev=None
    changed=start
    record(folder,'launch',command=program)
    with (folder/'worker.log').open('a') as log:
        job=subprocess.Popen(program,cwd=folder,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            while job.poll() is None:
                elapsed=time.monotonic()-start
                if elapsed>=seconds:raise TimeoutError('Whole-job budget exhausted')
                if status and (folder/status).is_file():
                    s=read(folder/status)
                    current=(s.get('done'),s.get('seed'),s.get('condition'),s.get('round',s.get('step')))
                    if current!=prev:
                        prev=current
                        changed=time.monotonic()
                        record(folder,'progress',worker=status,progress=current)
                    if elapsed>30 and phase(s)=='stale':raise TimeoutError('Stale heartbeat')
                if time.monotonic()-changed>600:raise TimeoutError('No progress in ten minutes')
                time.sleep(.5)
            if job.returncode:raise RuntimeError('Worker failed. Review worker.log before restarting.')
        finally:
            if job.poll() is None:
                os.killpg(job.pid,signal.SIGTERM)
                try:job.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(job.pid,signal.SIGKILL)
                    job.wait()
    record(folder,'finished',elapsed=round(time.monotonic()-start,3),command=program)

def supervise(root,resume):
    run_id=resume or datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    require(run_id.isalnum() and run_id.endswith('Z'),'Invalid run ID')
    folder=root/run_id/'sprint'
    if not resume:
        check(local=True)
        folder.mkdir(parents=True)
        (folder.parent/'.cache').symlink_to(D.parent/'.cache',target_is_directory=True)
        shutil.copy2(D.parent/'input-checks.json',folder.parent)
        for f in ['run.py','run.sh','encrypted.py','encrypted.sh','verify.py','requirements.txt','protocol.md']:
            shutil.copy2(D/f,folder)
        (folder/'deadline.txt').write_text(str(time.time()+86400))
    else:
        require(folder.is_dir(),'Run not found')
        for f in ['run.py','run.sh','encrypted.py','encrypted.sh','verify.py','requirements.txt','protocol.md','../input-checks.json']:
            require((D/f).read_bytes()==(folder/f).read_bytes(),'Run code or manifest changed')
        require(not (folder/'PASS').exists(),'Already complete')
        inputs()
    end=float((folder/'deadline.txt').read_text())
    print('Local run:',run_id,flush=True)
    record(folder,'resumed' if resume else 'new',deadline_epoch=end)
    try:
        for script,status in [('run.sh','status.json'),('encrypted.sh','encrypted-status.json')]:
            path=folder/status
            if path.exists():
                st=phase(read(path))
                if st=='complete':continue
                require(st!='failed','Failed scientific check or worker error. Inspect before starting a new run.')
            require(end>time.time(),'Deadline expired')
            command(folder,['./'+script],end-time.time(),status)
            require(phase(read(path))=='complete','Worker did not reach complete')
        require(end>time.time(),'Deadline expired')
        command(folder,[sys.executable,'verify.py'],end-time.time())
        record(folder,'verified')
        (folder/'PASS').write_text(now())
        print('PASS',folder/'RESULTS.md')
    except BaseException as ex:
        record(folder,'stopped',reason=repr(ex))
        raise
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume',metavar='RUN_ID')
    opt=parser.parse_args()
    root=D/'.local-runs'
    root.mkdir(exist_ok=True)
    with (D/'.supervisor.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        supervise(root,opt.resume)
