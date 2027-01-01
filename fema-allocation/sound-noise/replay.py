"""Rebuild the diagnostic tables from aggregate counts, using only the standard library."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from fractions import Fraction
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'results' / 'records.jsonl.gz'
DIGEST = '94f46cc5c2cf87ec4cbcd047666bc5866866343905c3286e912fb09e7b14341a'
SEEDS = range(106001, 106021)
FOLDS = range(1, 6)
GRID = {(f, s) for s in SEEDS for f in FOLDS}
ARM = ('encrypted_zero', 'clipped', 'central', 'pooled10', 'direct4', 'direct10')
PREVIOUS = ('adaptive', 'equal', 'constant')
VIEWS = {'fit': 0, 'internal': 2, 'external': 3}
PAIRS = [('encrypted_zero', 'adaptive'), ('clipped', 'encrypted_zero'),
         ('central', 'clipped'), ('direct4', 'direct10'), ('direct10', 'adaptive'),
         ('pooled10', 'equal'), ('adaptive', 'constant'), ('adaptive', 'equal')]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def validate(rows):
    indexed = {}
    for r in rows:
        check(set(r) == {'fold', 'seed', 'sizes', 'results'}, 'unexpected fields')
        k = r['fold'], r['seed']
        check(all(type(i) is int for i in k) and k in GRID and k not in indexed, 'key')
        sizes = r['sizes']
        check(all(type(i) is int for i in sizes) and len(sizes) == 4 and sizes[3] == 548, 'sizes')
        check(set(r['results']) == set(ARM), 'conditions')
        for arm, a in r['results'].items():
            extra = set()
            if arm == 'encrypted_zero':
                extra = {'sums', 'max_error'}
                check(type(a['sums']) is int and a['sums'] == 24 and
                      type(a['max_error']) is float and 0 <= a['max_error'] < 1e-5, 'sums')
            if arm.startswith('direct'):
                extra = {'median_noise_to_signal', 'mean_cosine'}
                check(all(type(a[x]) is float and math.isfinite(a[x]) for x in extra)
                      and -1 <= a['mean_cosine'] <= 1 and a['median_noise_to_signal'] > 0, 'norms')
            check(set(a) == set(VIEWS) | extra, 'unexpected metric')
            for view, i in VIEWS.items():
                check(type(a[view]) is int and 0 <= a[view] <= sizes[i], 'correct count')
        indexed[k] = r
    check(set(indexed) == GRID, 'incomplete grid')
    return indexed


def table(rows):
    buf = io.StringIO()
    csv.writer(buf, lineterminator='\n').writerows(rows)
    return buf.getvalue()


def summarize(grid):
    check(hashlib.sha256(BASE.read_bytes()).hexdigest() == DIGEST, 'prior archive')
    original = {(a['fold'], a['seed']): a for a in map(json.loads, gzip.open(BASE))
                if a['task'] == 'sound'}
    check(set(original) == GRID, 'prior grid')
    counts = {}
    for k, row in grid.items():
        old = original[k]
        check(row['sizes'] == old['sizes'] + [548], 'split mismatch')
        counts[k] = dict(row['results'])
        for arm in PREVIOUS:
            ref = old['constant'] if arm == 'constant' else old['results']['10-clean-' + arm]
            counts[k][arm] = {v: ref[v]['correct'] for v in ('internal', 'external')}
        check(counts[k]['constant']['external'] == 9, 'reference')

    scores = [['view', 'arm', 'mean_accuracy_pct']]
    contrasts = [['view', 'left', 'right', 'difference_pp', 'low95_pp', 'high95_pp',
                  'wins', 'ties', 'losses']]
    for view, i in VIEWS.items():
        by_start = {}
        for a in ARM + (() if view == 'fit' else PREVIOUS):
            by_start[a] = [mean(Fraction(100 * counts[f, s][a][view], grid[f, s]['sizes'][i])
                                for f in FOLDS) for s in SEEDS]
            scores.append([view, a, '%.6f' % mean(by_start[a])])
        for a, b in PAIRS:
            if a not in by_start or b not in by_start:
                continue
            diff = [x - y for x, y in zip(by_start[a], by_start[b])]
            center = float(mean(diff))
            half = 2.093024054408263 * stdev(diff) / math.sqrt(len(diff))
            contrasts.append([view, a, b, *['%.6f' % x for x in (center, center-half, center+half)],
                              sum(x > 0 for x in diff), diff.count(0), sum(x < 0 for x in diff)])
    diag = [['arm', 'mean_of_fit_median_rms_ratios', 'mean_cosine']]
    for a in ('direct4', 'direct10'):
        diag.append([a, *['%.8f' % mean(c[a][field] for c in counts.values())
                          for field in ('median_noise_to_signal', 'mean_cosine')]])
    return {'accuracy.csv': table(scores), 'contrasts.csv': table(contrasts),
            'diagnostics.csv': table(diag)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('output', type=Path, nargs='?', default=HERE / 'results')
    p.add_argument('--export-from', type=Path)
    args = p.parse_args()
    archive = args.output / 'records.jsonl.gz'
    if args.export_from:
        grid = validate(json.loads(path.read_text()) for path in args.export_from.glob('*.json'))
        tables = summarize(grid)
        args.output.mkdir(parents=True, exist_ok=False)
        data = ''.join(json.dumps(grid[k], sort_keys=True, allow_nan=False,
                                  separators=(',', ':')) + '\n' for k in sorted(grid))
        archive.write_bytes(gzip.compress(data.encode(), mtime=0))
        for name, body in tables.items():
            (args.output / name).write_text(body)
    with gzip.open(archive) as records:
        grid = validate(map(json.loads, records))
    for name, body in summarize(grid).items():
        check((args.output / name).read_text() == body, name)
    print('Verified 100 matched jobs, 600 fits, 2400 encrypted sums and three tables.')


if __name__ == '__main__':
    main()
