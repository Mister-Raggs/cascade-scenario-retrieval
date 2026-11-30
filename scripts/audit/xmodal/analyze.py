"""Benchmark audit, step 3 analysis: caption clustering in COCO 5k and Flickr30k 1k (zero-shot open_clip models).

Text-to-image (the clustered direction): every caption is a query with one relevant image, and the captions of an image
form a cluster. Image-to-text (the control): one query per image, hit if any of its captions ranks within K.
Per model: R@1/5/10 both directions, and the ICC of per-caption R@1 hits within images.
Per model pair: the paired R@1 difference with a naive SE (captions iid), a cluster-robust SE (clusters = images) and an
image-level bootstrap SE; their ratio; the minimum detectable effect (80% power, two-sided 0.05: 2.8 SE); and whether
the difference is significant under each.
Usage: analyze.py --emb DIR --out report.json [--boot 1000]
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np


def icc1(values, g):
    k = g.max() + 1; n = len(values); sizes = np.bincount(g, minlength=k)
    means = np.bincount(g, values, minlength=k) / sizes; grand = values.mean()
    msb = (sizes * (means - grand) ** 2).sum() / (k - 1); msw = ((values - means[g]) ** 2).sum() / (n - k)
    n0 = (n - (sizes ** 2).sum() / n) / (k - 1)
    return float((msb - msw) / (msb + (n0 - 1) * msw)) if (msb + (n0 - 1) * msw) > 0 else float('nan')


def cluster_se(values, g):
    k = g.max() + 1; resid = np.bincount(g, values - values.mean(), minlength=k)
    return float(np.sqrt(k / (k - 1) * (resid ** 2).sum()) / len(values))


def boot_se(values, g, reps, rng):
    k = g.max() + 1; sums = np.bincount(g, values, minlength=k); sizes = np.bincount(g, minlength=k)
    draws = rng.integers(0, k, (reps, k))
    return float((sums[draws].sum(1) / sizes[draws].sum(1)).std(ddof=1))


def ranks(img, txt, owner, chunk=2048):
    """Rank (0 = first) of the gold image for every caption, and the best caption rank for every image."""
    img = img.astype(np.float32); txt = txt.astype(np.float32)
    t2i = np.empty(len(txt), np.int64)
    for s in range(0, len(txt), chunk):
        sim = txt[s:s + chunk] @ img.T; gold = sim[np.arange(sim.shape[0]), owner[s:s + chunk]]
        t2i[s:s + chunk] = (sim > gold[:, None]).sum(1)
    i2t = np.empty(len(img), np.int64)
    for s in range(0, len(img), chunk):
        sim = img[s:s + chunk] @ txt.T; best = np.full(sim.shape[0], np.inf)
        for j in range(sim.shape[0]):
            own = sim[j, owner == s + j].max(); best[j] = (sim[j] > own).sum()
        i2t[s:s + chunk] = best
    return t2i, i2t


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--emb', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--boot', type=int, default=1000)
    p.add_argument('--save-ranks', type=Path, help='also write per-query ranks per dataset and model')
    a = p.parse_args(); rng = np.random.default_rng(0); report = {}
    for ds in sorted(d for d in a.emb.iterdir() if d.is_dir()):
        models = {}
        for f in sorted(ds.glob('*.npz')):
            z = np.load(f); owner = z['owner']; t2i, i2t = ranks(z['image'], z['text'], owner)
            models[f.stem] = {'t2i': t2i, 'i2t': i2t}
            if a.save_ranks:
                (a.save_ranks / ds.name).mkdir(parents=True, exist_ok=True)
                np.savez(a.save_ranks / ds.name / f'{f.stem}.npz', t2i=t2i, i2t=i2t, owner=owner)
        if not models:
            continue
        g = owner; m = float((np.bincount(g) ** 2).sum() / len(g))
        rep = {'images': int(g.max() + 1), 'captions': int(len(g)), 'captions_per_image': m, 'models': {}, 'pairs': {}}
        for name, r in models.items():
            hit1 = (r['t2i'] < 1).astype(float); icc = icc1(hit1, g)
            rep['models'][name] = {**{f't2i_R@{k}': float((r['t2i'] < k).mean() * 100) for k in (1, 5, 10)},
                                   **{f'i2t_R@{k}': float((r['i2t'] < k).mean() * 100) for k in (1, 5, 10)},
                                   'icc_t2i_hit1': icc, 'design_effect': 1 + (m - 1) * icc}
        for a_, b_ in itertools.combinations(sorted(models), 2):
            d = ((models[a_]['t2i'] < 1).astype(float) - (models[b_]['t2i'] < 1).astype(float)) * 100
            naive = float(d.std(ddof=1) / np.sqrt(len(d))); cl = cluster_se(d, g); bs = boot_se(d, g, a.boot, rng)
            di = ((models[a_]['i2t'] < 1).astype(float) - (models[b_]['i2t'] < 1).astype(float)) * 100
            rep['pairs'][f'{a_} vs {b_}'] = {
                't2i_diff': float(d.mean()), 'se_naive': naive, 'se_cluster': cl, 'se_boot': bs, 'se_ratio': bs / naive,
                'icc_diff': icc1(d, g), 'mde_naive': 2.8 * naive, 'mde_cluster': 2.8 * cl, 'mde_boot': 2.8 * bs,
                'sig_naive': bool(abs(d.mean()) > 1.96 * naive), 'sig_cluster': bool(abs(d.mean()) > 1.96 * cl),  # analytic CR1 SE
                'i2t_diff': float(di.mean()), 'i2t_se': float(di.std(ddof=1) / np.sqrt(len(di)))}
        report[ds.name] = rep
        r = rep['pairs'].values(); ratios = [x['se_ratio'] for x in r]
        print(f"{ds.name}: {rep['images']} images, {rep['captions']} captions, {len(models)} models, {len(ratios)} pairs; "
              f"SE ratio median {np.median(ratios):.2f}; MDE cluster median {np.median([x['mde_cluster'] for x in r]):.2f} pts; "
              f"naive-only significant {sum(x['sig_naive'] and not x['sig_cluster'] for x in r)}", flush=True)
    a.out.write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
