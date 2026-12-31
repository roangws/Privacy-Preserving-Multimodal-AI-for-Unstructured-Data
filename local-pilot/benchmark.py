# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch==2.16.0", "numpy==2.6.0"]
# ///
"""Local hardware check only. All inputs are random. No research data or privacy claims."""
import json, platform, time, copy
from pathlib import Path
import torch
from torch import nn

SEED=6463
CLIENTS, PER_CLIENT, ROUNDS, BATCH=10,1536,10,128
torch.manual_seed(SEED)
torch.set_num_threads(min(6,torch.get_num_threads()))

class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=nn.Linear(512,128)
        self.b=nn.Linear(512,128)
        self.out=nn.Linear(256,23)
    def forward(self,x):
        a,b=x.chunk(2,dim=-1)
        return self.out(torch.cat((self.a(a).relu(),self.b(b).relu()),dim=-1))

initial=Fusion()
inputs=torch.randn(CLIENTS,PER_CLIENT,1024)
labels=(torch.rand(CLIENTS,PER_CLIENT,23)<.15).float()
def run(dev):
    model=copy.deepcopy(initial).to(dev)
    local=copy.deepcopy(model)
    x,y=inputs.to(dev),labels.to(dev)
    criterion=nn.BCEWithLogitsLoss()
    optimizer=torch.optim.SGD(local.parameters(),lr=0.05,foreach=False)
    def sync():
        if dev=='mps': torch.mps.synchronize()
    def one_round():
        total=[torch.zeros_like(p) for p in model.parameters()]
        for c in range(CLIENTS):
            local.load_state_dict(model.state_dict())
            for j in range(0,PER_CLIENT,BATCH):
                optimizer.zero_grad(set_to_none=True)
                loss=criterion(local(x[c,j:j+BATCH]),y[c,j:j+BATCH])
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                for agg,p in zip(total,local.parameters()):
                    agg.add_(p)
        with torch.no_grad():
            for p,agg in zip(model.parameters(),total):
                p.copy_(agg.div_(CLIENTS))
    # Warm up and reset. Timings cover sequential clients and equal-weight averaging.
    one_round()
    model.load_state_dict(initial.state_dict())
    sync()
    times=[]
    for r in range(ROUNDS):
        t=time.perf_counter()
        one_round()
        sync()
        times.append(time.perf_counter()-t)
    assert all(torch.isfinite(p).all().item() for p in model.parameters())
    assert not torch.equal(next(model.parameters()).cpu(),next(initial.parameters()))
    return dict(device=dev,seconds=round(sum(times),4),seconds_per_round=[round(v,4) for v in times],finite_updated_weights=True)
if __name__=='__main__':
    report=dict(purpose='Synthetic training throughput only. No original experiments, raw encoding, privacy accounting, encryption, real network, or validation.',os=platform.platform(),torch=torch.__version__,cpu_threads=torch.get_num_threads(),seed=SEED,clients=CLIENTS,examples_per_client=PER_CLIENT,rounds=ROUNDS,batch=BATCH,params=sum(p.numel() for p in initial.parameters()),devices=[])
    for device in ['cpu']+(['mps'] if torch.backends.mps.is_available() else []):
        result=run(device)
        report['devices'].append(result)
        print(result,flush=True)
    Path(__file__).with_name('timings.json').write_text(json.dumps(report,indent=2)+'\n')
