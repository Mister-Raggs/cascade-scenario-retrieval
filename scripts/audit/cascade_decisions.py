"""Benchmark audit, step 2 (2026-11-25): the project's own development-fold decisions, re-read with scenario statistics.

Inputs are stored per-query R-Precision for real arms on the 711 development queries (3 folds x 2 head seeds):
  directions   the 2026-10-16 batch, seven variants against the entry-2 'combo' recipe (runs/audit/directions-cells,
               downloaded from the private bucket's directions-2026-10-16-r2 results)
  heads        the 2026-10-13 head-duration and raw-weight arms against the submitted entry-1 recipe
               (runs/post-submission-2026-10-12-v1, runs/light-heads-2026-10-13-v1)
For each arm the per-query difference to its reference is averaged over the cells in which the query was scored. The
mean difference then gets a naive standard error (queries iid, as the 6-cell gate implicitly assumed) and a scenario
standard error (cluster-robust, scenarios = identical relevant sets in the training qrels). Reported: 95% intervals, the
gate's verdict at the time, and whether the gain is distinguishable from zero at the scenario level.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/audit'))
from cascade_power import cluster_se, icc1  # noqa: E402

OUT = ROOT / 'runs/audit/cascade-decisions.json'
GATE = {'motionnet': 'pass', 'parser2': 'pass', 'attrft': 'fail', 'expert': 'fail', 'temporal': 'fail', 'mlp': 'fail',
        'learned': 'fail'}  # DIRECTIONS_RESEARCH_2026-10-14.md


def scenarios():
    rel = {json.loads(l)['query_id']: tuple(sorted(json.loads(l)['relevant_video_ids']))
           for l in open(ROOT / 'data/retrieval/cascade-v1.0/train/qrels.jsonl')}
    return rel


def per_query(cells, key, ref_key):
    """query -> mean over shared cells of (arm - reference) R-Precision."""
    sums, counts = {}, {}
    by_cell = {}
    for c in cells:
        by_cell.setdefault((c['fold'], c['seed']), {})[key(c)] = {q['query_id']: q['r_precision'] for q in c['per_query']}
    for arms in by_cell.values():
        if ref_key not in arms:
            continue
        ref = arms[ref_key]
        for name, values in arms.items():
            if name == ref_key:
                continue
            for qid, r in values.items():
                if r is None or ref.get(qid) is None:
                    continue
                sums.setdefault(name, {}).setdefault(qid, 0.0); counts.setdefault(name, {}).setdefault(qid, 0)
                sums[name][qid] += r - ref[qid]; counts[name][qid] += 1
    return {name: {q: sums[name][q] / counts[name][q] for q in sums[name]} for name in sums}


def summarise(diffs, rel):
    out = {}
    for name, d in sorted(diffs.items()):
        qids = sorted(d); v = np.array([d[q] for q in qids]); groups = np.array(['|'.join(rel[q]) for q in qids])
        _, g = np.unique(groups, return_inverse=True)
        naive = v.std(ddof=1) / np.sqrt(len(v)); robust = cluster_se(v, g)
        out[name] = {'queries': len(v), 'scenarios': int(g.max() + 1), 'mean_gain': float(v.mean()), 'icc': icc1(v, g),
                     'se_naive': float(naive), 'se_scenario': robust, 'se_ratio': robust / naive,
                     'ci95_naive': [float(v.mean() - 1.96 * naive), float(v.mean() + 1.96 * naive)],
                     'ci95_scenario': [float(v.mean() - 1.96 * robust), float(v.mean() + 1.96 * robust)],
                     'significant_naive': bool(abs(v.mean()) > 1.96 * naive),
                     'significant_scenario': bool(abs(v.mean()) > 1.96 * robust),
                     'gate_at_the_time': GATE.get(name)}
    return out


def main():
    rel = scenarios()
    directions = [c for f in sorted((ROOT / 'runs/audit/directions-cells').glob('dir-fold-[0-9].json')) for c in json.load(open(f))]
    heads = [c for f in ('runs/post-submission-2026-10-12-v1/cached-heads/cells.json', 'runs/light-heads-2026-10-13-v1/cached-heads/cells.json')
             for c in json.load(open(ROOT / f))]
    head_key = lambda c: f"E{c['epoch']}/raw{c['raw_weight']}"
    report = {'directions_vs_combo': summarise(per_query(directions, lambda c: c['arm'], 'combo'), rel),
              'heads_vs_E4_raw0.25': summarise(per_query(heads, head_key, 'E4/raw0.25'), rel)}
    OUT.write_text(json.dumps(report, indent=2))
    for section, rows in report.items():
        print(f'== {section}')
        for name, r in rows.items():
            print(f"  {name:14s} gain {r['mean_gain']:+.4f}  95% CI naive [{r['ci95_naive'][0]:+.4f}, {r['ci95_naive'][1]:+.4f}]"
                  f"  scenario [{r['ci95_scenario'][0]:+.4f}, {r['ci95_scenario'][1]:+.4f}]  SE x{r['se_ratio']:.2f}"
                  f"  sig naive/scen {r['significant_naive']!s:5s}/{r['significant_scenario']!s:5s}  gate {r['gate_at_the_time']}")


if __name__ == '__main__':
    main()
