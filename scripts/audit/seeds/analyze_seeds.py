"""Benchmark audit, step 4 analysis: seed variance versus test-sample variance for fine-tuned retrieval (rules in
seedvar.py). Reads runs/<recipe>-s<seed>.json and per-query npz files.
Usage: analyze_seeds.py --runs DIR --out report.json
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np


def cluster_se(values, g):
    k = g.max() + 1; resid = np.bincount(g, values - values.mean(), minlength=k)
    return float(np.sqrt(k / (k - 1) * (resid ** 2).sum()) / len(values))


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--runs', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True); a = p.parse_args()
    runs = [json.loads(f.read_text()) for f in sorted(a.runs.glob('R*-s*.json'))]
    zero = json.loads((a.runs / 'zeroshot.json').read_text()) if (a.runs / 'zeroshot.json').exists() else None
    recipes = sorted({r['recipe'] for r in runs}); report = {'zeroshot': zero and zero['tests'], 'tests': {}}
    for test in ('flickr', 'coco'):
        rep = {'recipes': {}, 'pairs': {}}
        hits = {}
        for r in runs:
            z = np.load(a.runs / f"{r['run']}__{test}.npz"); owner = z['owner']
            hits.setdefault(r['recipe'], {})[r['seed']] = (z['t2i'] < 1).astype(float) * 100
        for rec in recipes:
            r1 = np.array([h.mean() for h in hits[rec].values()])
            i2t = np.array([x['tests'][test]['i2t_R@1'] for x in runs if x['recipe'] == rec])
            rep['recipes'][rec] = {'seeds': len(r1), 't2i_R@1_mean': float(r1.mean()), 't2i_R@1_sd': float(r1.std(ddof=1)),
                                   't2i_R@1_range': [float(r1.min()), float(r1.max())],
                                   'i2t_R@1_mean': float(i2t.mean()), 'i2t_R@1_sd': float(i2t.std(ddof=1))}
        _, g = np.unique(owner, return_inverse=True)
        for x, y in itertools.combinations(recipes, 2):
            mx = np.array([hits[x][s].mean() for s in hits[x]]); my = np.array([hits[y][s].mean() for s in hits[y]])
            diff = float(mx.mean() - my.mean())
            se_seed = float(np.sqrt(mx.var(ddof=1) / len(mx) + my.var(ddof=1) / len(my)))
            d_q = np.mean([hits[x][s] for s in hits[x]], 0) - np.mean([hits[y][s] for s in hits[y]], 0)
            se_test = cluster_se(d_q, g)
            # se_test above also contains query-level seed noise (already in se_seed). Remove it with a split-half
            # cross-covariance of image totals (seeds 0-4 vs 5-9), which keeps only the shared test-sampling part.
            half = lambda h, ss: np.mean([h[s] for s in ss], 0)
            s_all = sorted(hits[x]); A, B = s_all[:len(s_all) // 2], s_all[len(s_all) // 2:]
            da, db = half(hits[x], A) - half(hits[y], A), half(hits[x], B) - half(hits[y], B)
            k = g.max() + 1; ta, tb = np.bincount(g, da - da.mean(), minlength=k), np.bincount(g, db - db.mean(), minlength=k)
            var_test_cc = max(0.0, k / (k - 1) * float((ta * tb).sum())) / len(d_q) ** 2
            single = []
            for s1, s2 in itertools.product(hits[x], hits[y]):
                d = hits[x][s1] - hits[y][s2]; naive = d.std(ddof=1) / np.sqrt(len(d))
                single.append((d.mean(), abs(d.mean()) > 1.96 * naive, abs(d.mean()) > 1.96 * cluster_se(d, g)))
            single = np.array(single)
            rep['pairs'][f'{x} - {y}'] = {
                'diff_mean_over_seeds': diff, 'se_seed': se_seed, 'se_test_clustered': se_test,
                'se_combined_upper': float(np.hypot(se_seed, se_test)), 'se_test_crosscov': float(np.sqrt(var_test_cc)),
                'se_combined': float(np.sqrt(se_seed ** 2 + var_test_cc)),
                'single_seed_diffs_range': [float(single[:, 0].min()), float(single[:, 0].max())],
                'single_seed_wrong_winner_rate': float((np.sign(single[:, 0]) == -np.sign(diff)).mean()),
                'single_seed_ties': int((single[:, 0] == 0).sum()), 'single_seed_pairings': int(len(single)),
                'single_seed_naive_significant_rate': float(single[:, 1].mean()),
                'single_seed_clustered_significant_rate': float(single[:, 2].mean()),
                'single_seed_naive_significant_but_wrong_winner': float(((np.sign(single[:, 0]) == -np.sign(diff)) & (single[:, 1] == 1)).mean())}
        report['tests'][test] = rep
        print(test, json.dumps(rep, indent=1))
    a.out.write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
