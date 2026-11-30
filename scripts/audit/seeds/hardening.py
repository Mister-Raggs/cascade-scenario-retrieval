"""Benchmark audit, step 5 (GPU): two hardening experiments, rules fixed before any result (2026-11-29).

A  Fine-tuned families. Step 3's detectable differences came from zero-shot models (Flickr R@1 57-79); published
   comparisons are between fine-tuned models (R@1 80-90), which may disagree on fewer queries. Five ViT-B/16 models
   from different pretraining families are each fine-tuned ONCE (seed 0) with the same recipe as step 4's R0
   (lr 1e-5, 5 epochs, batch 256, Flickr30k train): openai, laion2b_s34b_b88k, datacomp_xl_s13b_b90k, dfn2b,
   metaclip_fullcc (quickgelu). SigLIP is excluded (different training loss). For every pair, on Flickr30k 1k and
   COCO 5k text-to-image R@1: paired difference, ICC of the difference within images, naive / cluster-robust /
   image-bootstrap SEs, MDE (2.8 SE, image-level), and naive-but-not-clustered significance. Compared with step 3.
B  Seed generality. Step 4 used ViT-B/32 with gentle learning rates. Here ViT-B/16 laion2b_s34b_b88k with
   B0 = R0 (lr 1e-5) and B3 = lr 5e-5 (aggressive), 5 epochs, seeds 0-4 each (10 runs; the B0 seed-0 run is shared with
   A). Reported as in step 4: seed SD per recipe, seed vs image-clustered test SE, combined SE, 5 x 5 single-seed
   wrong-winner and naive-significance rates, plus the rate at which two seeds of the SAME recipe look naively
   significantly different (expected 5% under a calibrated test).
Usage: hardening.py run|analyze --data DIR --out DIR
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seedvar  # noqa: E402

FAMILIES = [('ViT-B-16', 'openai'), ('ViT-B-16', 'laion2b_s34b_b88k'), ('ViT-B-16', 'datacomp_xl_s13b_b90k'),
            ('ViT-B-16', 'dfn2b'), ('ViT-B-16-quickgelu', 'metaclip_fullcc')]
SEED_MODEL = ('ViT-B-16', 'laion2b_s34b_b88k')
seedvar.RECIPES['B0'] = {'lr': 1e-5, 'epochs': 5}
seedvar.RECIPES['B3'] = {'lr': 5e-5, 'epochs': 5}


def name(model, pre, recipe, seed):
    return f"{model}__{pre}__{recipe}-s{seed}"


def run_one(data, out, model, pre, recipe, seed):
    tag = name(model, pre, recipe, seed)
    if (out / f'{tag}.json').exists():
        return
    seedvar.MODEL, seedvar.PRETRAINED = model, pre
    seedvar.train(data, out, recipe, seed, 'cuda')
    # seedvar names outputs '<recipe>-s<seed>'; rename to keep model identity
    for f in out.glob(f'{recipe}-s{seed}*'):
        f.rename(out / f.name.replace(f'{recipe}-s{seed}', tag, 1))
    j = json.loads((out / f'{tag}.json').read_text()); j.update({'run': tag, 'model': model, 'pretrained': pre})
    (out / f'{tag}.json').write_text(json.dumps(j, indent=2))


def cluster_se(v, g):
    k = g.max() + 1; r = np.bincount(g, v - v.mean(), minlength=k)
    return float(np.sqrt(k / (k - 1) * (r ** 2).sum()) / len(v))


def boot_se(v, g, reps, rng):
    k = g.max() + 1; s = np.bincount(g, v, minlength=k); n = np.bincount(g, minlength=k); d = rng.integers(0, k, (reps, k))
    return float((s[d].sum(1) / n[d].sum(1)).std(ddof=1))


def icc1(v, g):
    k = g.max() + 1; n = len(v); sz = np.bincount(g, minlength=k); m = np.bincount(g, v, minlength=k) / sz; gm = v.mean()
    msb = (sz * (m - gm) ** 2).sum() / (k - 1); msw = ((v - m[g]) ** 2).sum() / (n - k); n0 = (n - (sz ** 2).sum() / n) / (k - 1)
    return float((msb - msw) / (msb + (n0 - 1) * msw))


def hits(out, tag, test):
    z = np.load(out / f'{tag}__{test}.npz'); return (z['t2i'] < 1).astype(float) * 100, z['owner']


def analyze(out, reps=1000):
    rng = np.random.default_rng(0); report = {'A_families': {}, 'B_seeds': {}}
    for test in ('flickr', 'coco'):
        tags = [name(m, p, 'B0', 0) for m, p in FAMILIES]
        h = {t: hits(out, t, test) for t in tags}; g = next(iter(h.values()))[1]
        rep = {'models': {t: float(h[t][0].mean()) for t in tags}, 'pairs': {}}
        for a, b in itertools.combinations(tags, 2):
            d = h[a][0] - h[b][0]; naive = float(d.std(ddof=1) / np.sqrt(len(d))); bs = boot_se(d, g, reps, rng)
            rep['pairs'][f'{a} vs {b}'] = {'diff': float(d.mean()), 'icc_diff': icc1(d, g), 'se_naive': naive,
                                           'se_cluster': cluster_se(d, g), 'se_boot': bs, 'se_ratio': bs / naive,
                                           'mde_naive': 2.8 * naive, 'mde_cluster': 2.8 * bs,
                                           'sig_naive': bool(abs(d.mean()) > 1.96 * naive), 'sig_cluster': bool(abs(d.mean()) > 1.96 * bs)}
        report['A_families'][test] = rep
        m, p = SEED_MODEL; per = {r: {s: hits(out, name(m, p, r, s), test)[0] for s in range(5)} for r in ('B0', 'B3')}
        recs = {r: {'mean': float(np.mean([v.mean() for v in per[r].values()])), 'sd': float(np.std([v.mean() for v in per[r].values()], ddof=1)),
                    'values': [float(v.mean()) for v in per[r].values()]} for r in per}
        same = {}
        for r in per:
            flags = []
            for s1, s2 in itertools.combinations(per[r], 2):
                d = per[r][s1] - per[r][s2]; naive = d.std(ddof=1) / np.sqrt(len(d))
                flags.append((abs(d.mean()) > 1.96 * naive, abs(d.mean()) > 1.96 * cluster_se(d, g)))
            same[r] = {'pairs': len(flags), 'naive_sig_rate': float(np.mean([f[0] for f in flags])), 'clustered_sig_rate': float(np.mean([f[1] for f in flags]))}
        mx = np.array(recs['B0']['values']); my = np.array(recs['B3']['values']); diff = float(mx.mean() - my.mean())
        dq = np.mean(list(per['B0'].values()), 0) - np.mean(list(per['B3'].values()), 0)
        single = [(per['B0'][a].mean() - per['B3'][b].mean(),
                   abs((per['B0'][a] - per['B3'][b]).mean()) > 1.96 * (per['B0'][a] - per['B3'][b]).std(ddof=1) / np.sqrt(len(g)))
                  for a, b in itertools.product(range(5), range(5))]
        report['B_seeds'][test] = {'recipes': recs, 'same_recipe_seed_pairs': same, 'B0 - B3': {
            'diff': diff, 'se_seed': float(np.sqrt(mx.var(ddof=1) / 5 + my.var(ddof=1) / 5)), 'se_test_clustered': cluster_se(dq, g),
            'single_seed_range': [float(min(s[0] for s in single)), float(max(s[0] for s in single))],
            'wrong_winner_rate': float(np.mean([np.sign(s[0]) != np.sign(diff) for s in single])),
            'naive_sig_rate': float(np.mean([s[1] for s in single]))}}
    (out.parent / 'report-hardening.json').write_text(json.dumps(report, indent=2)); print(json.dumps(report, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('job', choices=['run', 'analyze']); p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, default=Path('runs-hardening')); a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    if a.job == 'run':
        m, pre = SEED_MODEL
        for s in range(5):  # B first so seed runs exist even if A is interrupted
            for r in ('B0', 'B3'):
                run_one(a.data, a.out, m, pre, r, s)
        for m, pre in FAMILIES:
            run_one(a.data, a.out, m, pre, 'B0', 0)
    analyze(a.out)


if __name__ == '__main__':
    main()
