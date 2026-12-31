"""Read-only offline verification using only the Python standard library."""
from pathlib import Path
import hashlib, json, math, statistics, sys

ROOT = Path(__file__).resolve().parent
SIZES = [4095,4096,4097,8192,8193,32768]
SEEDS = range(29100,29112)
def check(test, note):
    if not test:
        raise ValueError(note)
def summarize(records):
    meta, *rows = records
    check(set(meta)==set('architecture available_schemes clients kind numpy protocol_sha256 public_only_coordinator python source_sha256 system tenseal'.split()), 'unexpected metadata')
    check(meta['public_only_coordinator'] is True and meta['clients']==10 and meta['kind']=='synthetic component check','metadata')
    check(meta['numpy']=='2.6.0' and meta['tenseal']=='0.3.18' and meta['available_schemes']==['BFV','CKKS','NONE'],'environment')
    for key, filename in [('protocol_sha256','PROTOCOL.md'),('source_sha256','aggregate.py')]:
        check(hashlib.sha256((ROOT/filename).read_bytes()).hexdigest()==meta[key], filename)
    expected=[]
    for i,seed in enumerate(SEEDS):
        offset=i%6
        expected.extend((seed,n) for n in SIZES[offset:]+SIZES[:offset])
    check([(x['seed'],x['length']) for x in rows]==expected,'order, duplicates or missing condition')
    for x in rows:
        check(set(x)==set('blocks clear_sum_ns coordinator_ns encrypted_path_ns input_bytes length max_abs relative_l2 reply_bytes seed upload_bytes'.split()), 'unexpected field')
        check(all(type(v) in (float,int) and math.isfinite(v) for v in x.values()),'nonnumeric or nonfinite')
        check(x['input_bytes']==10*x['length']*8 and x['blocks']==math.ceil(x['length']/4096),'length mismatch')
        check(0<x['reply_bytes']<x['upload_bytes'] and 0<x['coordinator_ns']<=x['encrypted_path_ns'] and x['clear_sum_ns']>0,'bytes or timing')
        check(0<=x['max_abs']<1e-5 and x['relative_l2']>=0,'numerical check')
    med=statistics.median
    out=['# Synthetic addition results','',
         'All 72 measured sums met the absolute error threshold of 0.00001. '
         'The largest observed coordinate difference was %.4g. The largest relative L2 difference was %.4g.' %
         (max(x['max_abs'] for x in rows),max(x['relative_l2'] for x in rows)), '',
         'Ten simulated clients supplied synthetic float64 arrays. The table uses medians over 12 trials. Upload is the sum sent by ten clients. Reply measures one encrypted aggregate. MB denotes one million bytes.','',
         '| Coordinates per client | Blocks | Plain input MB | Upload MB | Reply MB | Clear sum ms | Coordinator ms | Encrypted path ms |',
         '|---:|---:|---:|---:|---:|---:|---:|---:|']
    for n in SIZES:
        sub=[x for x in rows if x['length']==n]
        nums=[med(x[k] for x in sub)/1e6 for k in ('input_bytes','upload_bytes','reply_bytes','clear_sum_ns','coordinator_ns','encrypted_path_ns')]
        out.append('| '+str(n)+' | '+str(sub[0]['blocks'])+' | '+' | '.join(f'{v:.4f}' for v in nums)+' |')
    out+=['','## Paired changes in upload size','']
    uploads={(x['seed'],x['length']):x['upload_bytes'] for x in rows}
    for n in (4096,8192):
        ratios=[uploads[s,n+1]/uploads[s,n] for s in SEEDS]
        out.append(f'- From {n:,} to {n+1:,} coordinates, uploads grew in {sum(v>1 for v in ratios)} of 12 pairs. The median size ratio was {med(ratios):.3f}.')
    out+=['','An extra coordinate at either boundary requires another encrypted block in this implementation. For a fair cost comparison, record both the number of coordinates and how the sender packs them.',
          '', 'The coordinator ran in a separate local process with a public context. The harness held the secret key and decrypted only sums. All processes shared a computer. Timings exclude setup. The clear sum and encrypted path cover different operations, so their ratio cannot estimate a training slowdown.',
          '', 'These measurements cannot identify the historical encryption stack, establish a privacy guarantee, or validate a predictive model. The checks verify internal consistency of saved records. Exact timings and ciphertext sizes vary between runs.']
    return '\n'.join(out)+'\n'

def load(p):
    return [json.loads(line) for line in p.read_text().splitlines()]

if __name__=='__main__':
    path=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'measurements.jsonl'
    report=summarize(load(path))
    if len(sys.argv)==1:
        check(report==(ROOT/'RESULTS.md').read_text(),'report differs from data')
    print(report,end='')
