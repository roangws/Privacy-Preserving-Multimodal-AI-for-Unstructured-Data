"""Exploratory standardization using the direct, clipped, noise-free control."""
import argparse
import csv
import gzip
import json
import sys
import time
from pathlib import Path
from statistics import mean

from compare import nn, projection, r, require, t, train

HERE = Path(__file__).resolve().parent


@t.no_grad()
def score(model, data):
    y = data[2]
    correct = model(*data[:2]).argmax(1) == y
    return int(correct.sum()), t.bincount(y[correct], minlength=223).double()


def main(args):
    t.set_num_threads(1)
    args.task = 'sound'
    with gzip.open(args.reference / 'records.jsonl.gz') as archive:
        refs = {(a['fold'], a['seed']): a['results']['clipped'] for a in map(json.loads, archive)}
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['fold', 'internal_rare_pct', 'external_rare_pct', 'internal_pct',
                     'internal_external_mix_pct', 'external_pct'])
    for args.job in range(1, 6):
        _, _, (fit, cal, internal) = r.prepare(args)
        external = projection(args.cache, args.external, args.job, cal)
        n, ni, ne = [t.bincount(x[2], minlength=223).double() for x in (fit, internal, external)]
        require(ni.min() > 0 and ne.sum() == 548, 'coverage')
        rows = []
        for seed in range(106001, 106021):
            t.manual_seed(seed)
            base = r.st.Fusion()
            base.head = nn.Linear(32, 223)
            model, _ = train(base, fit, 'clipped', None, time.monotonic()+180)
            ic, hits = score(model, internal)
            ec, _ = score(model, external)
            ref = refs[args.job, seed]
            require((ic, ec) == (ref['internal'], ref['external']), 'control mismatch')
            standardized = ((hits / ni) * ne).sum().item() / ne.sum().item()
            rows.append([ic / len(internal[2]), standardized, ec / len(external[2])])
        rare = [float(x[n < 10].sum() / x.sum()) for x in (ni, ne)]
        values = rare + list(map(mean, zip(*rows)))
        writer.writerow([args.job, *['%.8f' % (100*x) for x in values]])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('cache', type=Path)
    p.add_argument('external', type=Path)
    p.add_argument('--reference', type=Path, default=HERE / 'results')
    main(p.parse_args())
