"""Step-3 statistics from saved per-query ranks (runs/audit/xmodal/ranks/<dataset>/<model>.npz), no embeddings needed.
Same pair statistics as analyze.py (significance and MDE from the analytic cluster-robust SE; bootstrap SE reported).
Usage: reanalyze_ranks.py --ranks DIR --out report.json [--boot 1000]
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import boot_se, cluster_se, icc1  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--ranks', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True); p.add_argument('--boot', type=int, default=1000)
    a = p.parse_args(); rng = np.random.default_rng(0); report = {}
    for ds in sorted(d for d in a.ranks.iterdir() if d.is_dir()):
        runs = {f.stem: np.load(f) for f in sorted(ds.glob('*.npz'))}
        g = next(iter(runs.values()))['owner']; m = float((np.bincount(g) ** 2).sum() / len(g))
        rep = {'images': int(g.max() + 1), 'captions': int(len(g)), 'models': {}, 'pairs': {}}
        for n, z in runs.items():
            h = (z['t2i'] < 1).astype(float); icc = icc1(h, g)
            rep['models'][n] = {'t2i_R@1': float(h.mean() * 100), 'i2t_R@1': float((z['i2t'] < 1).mean() * 100),
                                'icc_t2i_hit1': icc, 'design_effect': 1 + (m - 1) * icc}
        for x, y in itertools.combinations(sorted(runs), 2):
            d = ((runs[x]['t2i'] < 1).astype(float) - (runs[y]['t2i'] < 1).astype(float)) * 100
            naive = float(d.std(ddof=1) / np.sqrt(len(d))); cl = cluster_se(d, g); bs = boot_se(d, g, a.boot, rng)
            rep['pairs'][f'{x} vs {y}'] = {'t2i_diff': float(d.mean()), 'icc_diff': icc1(d, g), 'se_naive': naive,
                                           'se_cluster': cl, 'se_boot': bs, 'se_ratio': cl / naive, 'mde_naive': 2.8 * naive,
                                           'mde_cluster': 2.8 * cl, 'sig_naive': bool(abs(d.mean()) > 1.96 * naive),
                                           'sig_cluster': bool(abs(d.mean()) > 1.96 * cl)}
        report[ds.name] = rep
        P = rep['pairs'].values()
        print(f"{ds.name}: {len(runs)} models, {len(rep['pairs'])} pairs; SE ratio median {np.median([q['se_ratio'] for q in P]):.3f} "
              f"(range {min(q['se_ratio'] for q in P):.2f}-{max(q['se_ratio'] for q in P):.2f}); MDE cluster median {np.median([q['mde_cluster'] for q in P]):.2f}; "
              f"naive-only significant {sum(q['sig_naive'] and not q['sig_cluster'] for q in P)}")
    a.out.write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
