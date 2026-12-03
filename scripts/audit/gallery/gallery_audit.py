"""Benchmark audit, step 7 (GPU): how much do error bars change when the retrieval pool is resampled too?

Rules fixed before any result (2026-12-02):
  data      Flickr30k 1k and COCO 5k Karpathy test sets, the same files as step 3 (nlphuji, via xmodal/encode.py)
  models    the 16 zero-shot OpenCLIP models of step 3 (embeddings re-encoded with xmodal/encode.py)
  metric    text-to-image R@1 (hit@1), queries = captions, items = images; all 120 pairs per benchmark
  method    retriewell.gallery_bootstrap: 1,000 draws of images with replacement (seed 0); each draw keeps the
            captions of the drawn images and re-ranks them against the drawn pool. Compared with the standard
            clustered SE (CR2 over images, pool fixed), from the same per-caption hits.
  outputs   per pair: gap, SE with the pool fixed, SE with the pool resampled, their ratio; per benchmark: median
            and range of the ratio, and how many pairs change verdict (|gap| > 1.96 SE) or detectable gap (2.8 SE).
  gate      the GPU implementation must reproduce retriewell's CPU gallery_bootstrap exactly on the first two
            Flickr30k pairs; otherwise stop.
  prediction  ratio modestly above 1 (about 1.0-1.3), larger on Flickr30k (smaller pool) than COCO. Reported
            whatever the outcome.
Usage: gallery_audit.py --emb DIR --out report.json   (DIR as written by xmodal/encode.py)
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

import retriewell as rw

REPS, SEED, BATCH = 1000, 0, 100


def beats(text, image, owner, dev):
    """(captions x images) indicator that an image outscores the caption's own image; float32 on the GPU."""
    t = torch.as_tensor(text, dtype=torch.float32, device=dev); i = torch.as_tensor(image, dtype=torch.float32, device=dev)
    sim = t @ i.T; o = torch.as_tensor(owner, device=dev)
    gold = sim[torch.arange(len(sim), device=dev), o]
    return (sim > gold[:, None]).float()


def bootstrap_gpu(Ba, Bb, owner, dev, k=1):
    """Same algorithm and random draws as retriewell.gallery_bootstrap, with the matrix products on the GPU."""
    ni = Ba.shape[1]; rng = np.random.default_rng(SEED); own = torch.as_tensor(owner, device=dev); diffs = []
    for start in range(0, REPS, BATCH):
        m = min(BATCH, REPS - start)
        counts = np.stack([np.bincount(rng.integers(0, ni, ni), minlength=ni) for _ in range(m)], 1).astype(np.float32)
        c = torch.as_tensor(counts, device=dev); w = c[own]
        ha = ((Ba @ c) < k).float(); hb = ((Bb @ c) < k).float()
        diffs.append((((ha - hb) * w).sum(0) / w.sum(0)).cpu().numpy())
    return np.concatenate(diffs) * 100


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--emb', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    a = p.parse_args(); dev = 'cuda' if torch.cuda.is_available() else 'cpu'; report = {}
    for ds in ('flickr', 'coco'):
        files = sorted((a.emb / ds).glob('*.npz'))
        z = {f.stem: np.load(f) for f in files}; owner = next(iter(z.values()))['owner']
        hits = {}; B = {}
        for name, e in z.items():
            B[name] = beats(e['text'], e['image'], owner, dev)
            hits[name] = (B[name].sum(1) < 1).float().cpu().numpy()
        pairs = {}
        for n, (x, y) in enumerate(itertools.combinations(sorted(z), 2)):
            diffs = bootstrap_gpu(B[x], B[y], owner, dev)
            if ds == 'flickr' and n < 2:                                   # gate: identical to the CPU tool
                sim = lambda e: e['text'].astype(np.float32) @ e['image'].astype(np.float32).T
                cpu = rw.gallery_bootstrap(sim(z[x]), sim(z[y]), owner, reps=REPS, seed=SEED)
                assert abs(cpu.se_resampled - diffs.std(ddof=1)) < 1e-9, (cpu.se_resampled, diffs.std(ddof=1))
            fixed = rw.compare(hits[x], hits[y], owner, scale=100)
            se_r = float(diffs.std(ddof=1))
            pairs[f'{x} vs {y}'] = {'diff': fixed.diff, 'se_fixed': fixed.se_test, 'se_resampled': se_r,
                                    'ratio': se_r / fixed.se_test,
                                    'sig_fixed': bool(abs(fixed.diff) > 1.96 * fixed.se_test),
                                    'sig_resampled': bool(abs(fixed.diff) > 1.96 * se_r),
                                    'mde_fixed': 2.8 * fixed.se_test, 'mde_resampled': 2.8 * se_r}
            print(json.dumps({'dataset': ds, 'pair': f'{x} vs {y}', **{k: round(v, 4) if isinstance(v, float) else v
                                                                      for k, v in pairs[f'{x} vs {y}'].items()}}),
                  flush=True)
        r = [v['ratio'] for v in pairs.values()]
        report[ds] = {'images': int(owner.max() + 1), 'captions': int(len(owner)), 'models': len(z), 'pairs': pairs,
                      'summary': {'ratio_median': float(np.median(r)), 'ratio_range': [float(min(r)), float(max(r))],
                                  'mde_fixed_median': float(np.median([v['mde_fixed'] for v in pairs.values()])),
                                  'mde_resampled_median': float(np.median([v['mde_resampled'] for v in pairs.values()])),
                                  'verdict_changes': sum(v['sig_fixed'] != v['sig_resampled'] for v in pairs.values())}}
        print(ds, json.dumps(report[ds]['summary']), flush=True)
        del B; torch.cuda.empty_cache()
    a.out.write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
