"""Future-release desk check. No experimental data, parameters, training or predictions."""
import argparse
from dataclasses import dataclass, replace
import itertools
import math
from audit_rebuild import ROOT, encode, check

TRAIN_RHO, EVAL_RHO = .10, .02
ORDERS=(2,3,5,10,20)
FOLDS=range(5)
POLICIES=("uniform","adaptive")
# Slot use across two policies and five rotations. All input indices fixed in advance.
TRAIN_M=math.sqrt((len(FOLDS)-1)*len(POLICIES)*24/(2*TRAIN_RHO))
COUNT_M=math.sqrt(len(POLICIES)/(2*EVAL_RHO))


@dataclass(frozen=True)
class Event:
    fold: int
    policy: str
    step: int
    output: str
    share: float
    scales: tuple
    preprocessing: str="independent"
    noise: str="fresh"
    allocation: str="prior_noisy_only"


def make(task):
    schedule=[]
    for f,a in itertools.product(FOLDS,POLICIES):
        for step in range(1,25):
            # Boundary and interior values only. This is not a trajectory from real gradients.
            w=.5 if a=="uniform" or step==1 else (.35,.41,.55,.65)[step%4]
            scale=tuple(.5*TRAIN_M*math.sqrt(1.5/s) for s in (w,1-w,.5))
            schedule.append(Event(f,a,step,"messages",w,scale))
        sensitivity=1 if task=="sound" else 23*math.sqrt(2)
        schedule.append(Event(f,a,25,"noisy_counts",0,(sensitivity*COUNT_M,)))
    return schedule


def sensitivities(task):
    check(task in ("movie","sound"),"unknown task")
    if task=="sound":
        return 1.
    vertices=((0,0,0),(1,0,0),(0,1,0),(0,0,1))
    # Triangle inequality over 23 labels, with equality possible for repeated extreme pairs.
    return max(math.dist(x,y) for x,y in itertools.product(vertices,repeat=2))*23


def verify(task,events):
    delta=sensitivities(task)
    remaining=set(itertools.product(range(5),("uniform","adaptive"),range(1,26)))
    for e in events:
        slot=(e.fold,e.policy,e.step)
        check(slot in remaining,"unplanned or duplicate event")
        remaining.remove(slot)
        check(e.preprocessing=="independent" and e.noise=="fresh" and
              e.allocation=="prior_noisy_only","assumptions")
        check(all(math.isfinite(v) and v>0 for v in e.scales),"bad scale")
        if e.step==25:
            check(e.output=="noisy_counts" and len(e.scales)==1 and e.share==0,"evaluation")
            check(abs((delta/e.scales[0])**2/2-.01)<1e-14,"count budget")
        else:
            check(e.output=="messages" and len(e.scales)==3,"update")
            check(.35<=e.share<=.65 and (e.share==.5 or e.policy=="adaptive" and e.step>1),"allocation")
            for scale,weight in zip(e.scales,(e.share,1-e.share,.5),strict=True):
                check(abs(weight*scale**2-360)<1e-9,"block scale")
    check(not remaining,"missing event")


def check_failures(task,events):
    r=events[1]
    bad=[events[:-1],events[1:],events+[r]]
    for change in (dict(step=25),dict(output="raw_loss"),dict(share=.1),
                   dict(scales=(1.,1.,1.)),dict(noise="shared"),dict(preprocessing="private"),
                   dict(allocation="current_gradient"),dict(scales=(float('nan'),)*3)):
        bad.append([events[0], replace(r,**change)]+events[2:])
    bad.append(events[:-1]+[replace(events[-1],scales=(1.,))])
    bad.append(events[:-1]+[replace(events[-1],output="raw_counts")])
    for trial in bad:
        try:
            verify(task,trial)
        except ValueError:
            continue
        raise ValueError("accepted invalid release")
    return len(bad)


def account(task,events,slot,independent):
    train,counts=[],[]
    for e in events:
        if e.fold==slot and e.output=="noisy_counts":
            counts.append(e.scales[0]/sensitivities(task))
        elif e.fold!=slot and e.output=="messages":
            train.extend(s/.5 for s in e.scales)
    check(len(train)==576 and len(counts)==2,"role counts")
    components=[math.fsum(.5/(s*s) for s in scales) for scales in (train,counts)]
    check(abs(components[0]-.10)<1e-12 and abs(components[1]-.02)<1e-12,"role budget")
    if independent:
        from importlib.metadata import version
        import dp_accounting as dp
        check(version("dp-accounting")=="0.7.0","accountant version")
        ac=dp.rdp.RdpAccountant(orders=ORDERS,neighboring_relation=dp.NeighboringRelation.REPLACE_ONE)
        for sd_over_sensitivity in train+counts:
            # Version 0.7.0 halves the supplied multiplier for replacement adjacency.
            ac.compose(dp.GaussianDpEvent(2*sd_over_sensitivity))
        check(all(abs(rdp-.12*order)<1e-10 for order,rdp in zip(ORDERS,ac.rdp)),"independent curve")
    return components


def render(independent=False):
    rows=[]
    rejected=0
    for task in ("movie","sound"):
        events=make(task)
        verify(task,events)
        rejected+=check_failures(task,events)
        for role in FOLDS:
            t,e=account(task,events,role,independent)
            joint=t+e
            naive=8*24/(2*10**2)+e
            check(naive>.12,"single-fit control")
            rows.append(dict(scope="prospective_only",task=task,slot_fold=role+1,fits=8,
                             updates=192,evaluations=2,training_multiplier=f"{TRAIN_M:.8f}",
                             count_noise_sd=f"{sensitivities(task)*COUNT_M:.8f}",
                             training_rho=f"{t:.6f}",evaluation_rho=f"{e:.6f}",joint_rho=f"{joint:.6f}",
                             projected_epsilon=f"{joint+2*math.sqrt(joint*math.log(1e6)):.8f}",
                             delta="0.000001",rho_if_m10=f"{naive:.6f}"))
    check(rejected==26,"controls")
    return encode(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    p.add_argument("--independent",action="store_true")
    args=p.parse_args()
    payload=render(args.independent)
    path=ROOT/"release-plan.csv"
    if args.write:
        with path.open("xb") as file:
            file.write(payload)
    check(path.read_bytes()==payload,"plan mismatch")
    print("PASS prospective schedule only, 10 roles, 26 rejections")
    if args.independent:
        print("PASS all 50 prospective RDP checks")
