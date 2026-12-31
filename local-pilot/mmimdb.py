# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch==2.16.0", "numpy==2.6.0", "h5py==3.16.0", "requests==2.34.2"]
# ///
"""Read only selected public numeric arrays via HTTP Range. No external code or pickles."""
import io, time, os, json, hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests, h5py, numpy as np

URL='https://archive.org/download/mmimdb/multimodal_imdb.hdf5'
class PartialFile(io.RawIOBase):
    def __init__(self):
        self.s=requests.Session()
        r=self.s.head(URL,allow_redirects=True,timeout=15)
        r.raise_for_status()
        self.url=r.url
        self.size=int(r.headers['content-length'])
        self.pos=0
        self.cache={}
        self.used=0
    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=[0,self.pos,self.size][whence]+offset
        return self.pos
    def readinto(self,b):
        if not len(b):return 0
        start=self.pos
        stop=start+len(b)
        for off,block in self.cache.items():
            if off<=start and stop<=off+len(block):
                b[:]=block[start-off:stop-off]
                self.pos=stop
                return len(b)
        end=min(self.size,max(stop,start+131072))
        if self.used+end-start>335_000_000: raise ValueError('335MB pilot download cap')
        with self.s.get(self.url,headers={'Range':f'bytes={start}-{end-1}','Accept-Encoding':'identity'},stream=True,timeout=55) as r:
            if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{end-1}/{self.size}':
                raise ValueError(('Range unavailable',start,end,r.status_code,r.headers.get('Content-Range')))
            data=r.content
        if len(data)!=end-start:raise ValueError('Incomplete range')
        self.used+=len(data)
        self.cache[start]=data
        b[:]=data[:len(b)]
        self.pos=stop
        return len(b)
def load():
    # Only training and validation feature matrices, labels and movie IDs. Never read test rows for a score.
    src=PartialFile()
    out={}
    with h5py.File(src,'r') as f:
        splits={(r['split'].decode(),r['source'].decode()):(int(r['start']),int(r['stop'])) for r in f.attrs['split']}
        for k in ('genres','features','vgg_features'):
            assert splits['train',k]==(0,15552) and splits['dev',k]==(15552,18160)
        tasks=[]
        for k in ('imdb_ids','genres','features','vgg_features'):
            a=f[k]
            assert a.dtype.kind in ('i','f','S') and a.chunks is None and a.id.get_offset() is not None
            data=np.empty((18160,*a.shape[1:]),dtype=np.dtype(a.dtype.str))
            out[k]=data
            for i in range(0,data.nbytes,4*1024*1024):
                tasks.append((k,i,a.id.get_offset()+i,min(data.nbytes-i,4*1024*1024)))
    assert sum(t[-1] for t in tasks)<335_000_000
    def fetch(start,size):
        for trial in range(3):
            try:
                end=start+size-1
                with requests.get(src.url,headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'},stream=True,timeout=30) as r:
                    r.raise_for_status()
                    if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{end}/{src.size}':
                        raise ValueError('Server did not return requested byte range')
                    raw=r.content
                    if len(raw)!=size:raise ValueError('Truncated response')
                    return raw
            except (requests.RequestException,ValueError):
                if size>1048576:
                    mid=size//2
                    return fetch(start,mid)+fetch(start+mid,size-mid)
                if trial==2:raise
                time.sleep(1+trial)
    def fill(task):
        k,offset,start,size=task
        cache=os.environ.get('TEMP_CHUNKS')
        part=Path(cache)/f'{start}-{size}' if cache else None
        if part and part.is_file() and part.stat().st_size==size:
            raw=part.read_bytes()
        else:
            raw=fetch(start,size)
            if part:part.write_bytes(raw)
        memoryview(out[k]).cast('B')[offset:offset+size]=raw
        return size
    with ThreadPoolExecutor(max_workers=4) as pool:
        for count,size in enumerate(pool.map(fill,tasks),1):
            src.used+=size
            if count%10==0:print('Read chunks',count,'of',len(tasks),flush=True)
    assert not set(out['imdb_ids'][:15552]) & set(out['imdb_ids'][15552:])
    assert set(np.unique(out['genres']))=={0,1}
    print('Bytes transferred',src.used,flush=True)
    return out

if __name__=='__main__':
    from train_local import compare
    folder=Path(__file__).parent
    cache=folder/'.cache'/'mmimdb-train-dev.npz'
    if cache.exists():
        with np.load(cache,allow_pickle=False) as saved:
            data=dict(saved)
    else:
        data=load()
    checks=folder/'input-checks.json'
    if checks.is_file():
        expected=json.loads(checks.read_text())
        for k,ref in expected.items():
            if list(data[k].shape)!=ref['shape'] or hashlib.sha256(data[k]).hexdigest()!=ref['sha256']:
                raise ValueError('Input differs from the original pilot for '+k)
    if not cache.exists():
        cache.parent.mkdir(exist_ok=True)
        np.savez(cache,**data)
    compare(data)
