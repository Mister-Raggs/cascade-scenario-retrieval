"""Benchmark audit, step 1 (2026-11-24): how much paraphrase clustering shrinks CASCADE's effective test size.

A scenario is a set of queries with the identical relevant-clip set (paraphrases of one situation). Treating paraphrases
as independent overstates precision; this measures by how much, on real retrieval systems built from cached frozen
Qwen3-VL-Embedding-8B vectors (no training, CPU only):
  pooled       cosine of the query and the pooled clip vector
  win-mean     cosine with the mean of 5 time-window vectors
  win-max      the best window's cosine
All three rank the 1,549 development clips (the clips with window vectors); relevant sets are restricted to them.

Reported per split (train: 7,454 queries; validation: 3,108):
  structure    queries, scenarios, cluster sizes
  icc          one-way ICC(1) of per-query R-Precision within scenarios, per system and for paired differences
  design       design effect 1 + (m - 1) ICC with m the size-weighted mean cluster size, and the effective sample size
  se           standard error of a mean paired difference: naive (queries iid), analytic cluster-robust, and scenario
               bootstrap; minimum detectable effect (MDE) at 80% power, two-sided alpha 0.05 = 2.8 SE
  dev-like     scenario subsamples of the size of our development set (64 scenarios): MDE, and how often the observed
               sign of a real difference flips
Usage: cascade_power.py [--boot 2000] [--seed 0]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DATA = ROOT / 'data/retrieval/cascade-v1.0'
EMB = ROOT / 'runs/finalist-canonical-2026-10-11-v2/canonical-refit/results/embed-8b'
WIN = ROOT / 'runs/perception-batch-v2/encode-windows/results'
OUT = ROOT / 'runs/audit/cascade-power.json'


def rows(path):
    return [json.loads(line) for line in open(path)]


def normalize(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def systems():
    manifest = json.load(open(EMB / 'features/feature_manifest.json'))
    pooled = dict(zip(manifest['video_ids'], normalize(np.load(EMB / 'features/aggregate.npz')['vectors'])))
    keys = json.load(open(WIN / 'window-manifest.json'))['keys']
    wv = normalize(np.load(WIN / 'window-vectors.npz')['vectors'])
    windows = {}
    for key, vec in zip(keys, wv):
        windows.setdefault(key.split('@')[0], []).append(vec)
    clips = sorted(c for c in windows if len(windows[c]) == 5 and c in pooled)
    return clips, np.stack([pooled[c] for c in clips]), np.stack([np.stack(windows[c]) for c in clips])


def queries(split, clips):
    qs = rows(DATA / split / 'queries.jsonl'); rel = {r['query_id']: r['relevant_video_ids'] for r in rows(DATA / split / 'qrels.jsonl')}
    if split == 'train':
        ids = json.load(open(EMB / 'features/feature_manifest.json'))['query_ids']
        vec = dict(zip(ids, np.load(EMB / 'features/queries-train.npz')['vectors']))
        qv = np.stack([vec[q['query_id']] for q in qs])
    else:
        qv = np.load(EMB / 'queries-val.npz')['vectors']
    scenario = [tuple(sorted(rel[q['query_id']])) for q in qs]  # identical full relevant set = one scenario
    index = {c: i for i, c in enumerate(clips)}
    positive = np.zeros((len(qs), len(clips)), bool)
    for i, q in enumerate(qs):
        positive[i, [index[c] for c in rel[q['query_id']] if c in index]] = True
    keep = positive.any(1)
    return normalize(qv[keep]), positive[keep], [s for s, k in zip(scenario, keep) if k], len(qs), len(set(scenario))


def r_precision(scores, positive):
    order = np.argsort(-scores, axis=1, kind='stable'); r = positive.sum(1)
    hits = np.take_along_axis(positive, order, 1)
    return np.array([hits[i, :r[i]].mean() for i in range(len(r))])


def icc1(values, groups):
    """One-way random-effects ICC(1) for unbalanced clusters (ANOVA estimator)."""
    labels, g = np.unique(groups, return_inverse=True); k = len(labels); n = len(values)
    sizes = np.bincount(g); means = np.bincount(g, values) / sizes; grand = values.mean()
    msb = (sizes * (means - grand) ** 2).sum() / (k - 1)
    msw = ((values - means[g]) ** 2).sum() / (n - k)
    n0 = (n - (sizes ** 2).sum() / n) / (k - 1)
    return float((msb - msw) / (msb + (n0 - 1) * msw))


def cluster_se(values, groups):
    """Cluster-robust standard error of the mean (clusters = scenarios)."""
    _, g = np.unique(groups, return_inverse=True); k = g.max() + 1
    resid = np.bincount(g, values - values.mean())
    return float(np.sqrt(k / (k - 1) * (resid ** 2).sum()) / len(values))


def scenario_bootstrap(values, groups, reps, rng):
    _, g = np.unique(groups, return_inverse=True); k = g.max() + 1
    sums, sizes = np.bincount(g, values), np.bincount(g)
    draws = rng.integers(0, k, (reps, k))
    return (sums[draws].sum(1) / sizes[draws].sum(1)).std(ddof=1)


def analyse(split, clips, pooled, windows, reps, rng):
    qv, positive, scenario, n_all, s_all = queries(split, clips)
    labels, g = np.unique(np.array(['|'.join(s) for s in scenario]), return_inverse=True)  # stable labels
    sizes = np.bincount(g)
    scores = {'pooled': qv @ pooled.T, 'win-mean': qv @ normalize(windows.mean(1)).T,
              'win-max': np.einsum('qd,cwd->qcw', qv, windows).max(2)}
    rp = {name: r_precision(s, positive) for name, s in scores.items()}
    m = float((sizes ** 2).sum() / sizes.sum())  # size-weighted mean cluster size, as in the design effect
    out = {'queries_total': n_all, 'scenarios_total': s_all, 'queries_scored': len(g), 'scenarios_scored': int(g.max() + 1),
           'cluster_size': {'mean': float(sizes.mean()), 'weighted_mean': m, 'max': int(sizes.max()),
                            'singletons': int((sizes == 1).sum())},
           'systems': {}, 'differences': {}}
    for name, v in rp.items():
        icc = icc1(v, g)
        out['systems'][name] = {'mean_rp': float(v.mean()), 'icc': icc, 'design_effect': 1 + (m - 1) * icc,
                                'effective_n': len(v) / (1 + (m - 1) * icc)}
    for a, b in (('win-max', 'pooled'), ('win-mean', 'pooled'), ('win-max', 'win-mean')):
        d = rp[a] - rp[b]; icc = icc1(d, g)
        naive = float(d.std(ddof=1) / np.sqrt(len(d))); robust = cluster_se(d, g); boot = float(scenario_bootstrap(d, g, reps, rng))
        # Development-set-sized tests: 64 scenarios drawn without replacement, all their paraphrases kept.
        means, ses = [], []
        for _ in range(reps):
            pick = rng.choice(g.max() + 1, 64, replace=False); mask = np.isin(g, pick)
            means.append(d[mask].mean()); ses.append(cluster_se(d[mask], g[mask]))
        means = np.array(means)
        out['differences'][f'{a} - {b}'] = {
            'mean': float(d.mean()), 'icc': icc, 'design_effect': 1 + (m - 1) * icc,
            'se_naive': naive, 'se_cluster': robust, 'se_scenario_bootstrap': boot, 'se_ratio': boot / naive,
            'mde_naive': 2.8 * naive, 'mde_cluster': 2.8 * boot,
            'dev_like_64': {'mde': 2.8 * float(np.mean(ses)), 'sign_flip_rate': float((np.sign(means) != np.sign(d.mean())).mean()),
                            'observed_range_5_95': [float(np.percentile(means, 5)), float(np.percentile(means, 95))]}}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--boot', type=int, default=2000); p.add_argument('--seed', type=int, default=0)
    a = p.parse_args(); rng = np.random.default_rng(a.seed)
    clips, pooled, windows = systems()
    report = {'kind': 'CASCADE paraphrase-clustering power audit', 'clips': len(clips), 'bootstrap': a.boot, 'seed': a.seed,
              'splits': {s: analyse(s, clips, pooled, windows, a.boot, rng) for s in ('val', 'train')}}
    OUT.parent.mkdir(parents=True, exist_ok=True); OUT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
