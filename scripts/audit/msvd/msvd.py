"""Benchmark audit, step 6 (GPU): caption clustering on MSVD, the video benchmark with ~41 captions per video.

Rules fixed before any MSVD result (2026-11-30). Nothing below may change after test-set numbers are seen; anything
added later is labelled exploratory.

Data
  friedrichor/MSVD at revision 9aa95a3039c106ee9e0969d82d7ce5a9efab1196 (MSVD_Videos.zip, msvd_{train,val,test}.json),
  downloaded to the GPU machine only. Official split: train 1,200 videos / 48,774 captions, val 100 / 4,290,
  test 670 / 27,763. Gates (abort if any fails): these exact counts; no video id and no YouTube source id shared
  between splits; every video decodes.
  Frames: 12 per video at the centres of 12 equal segments, short side resized to 224 (bicubic) and centre-cropped,
  each model's own mean/std. A video is the mean of its L2-normalised frame embeddings, renormalised (mean pooling).

Queries and clusters (test set)
  primary    all 27,763 captions as given (the standard multi-caption protocol), text-to-video R@1, one gold video
  S1         sensitivity: captions repeating an earlier caption of the same video removed (lower-cased, whitespace
             collapsed, trailing period dropped), 24,033 captions; 13.4% of captions are such repeats
  clusters   video (670, primary); YouTube source video (522, secondary: 66 sources contribute 2-23 clips)
  control    video-to-text R@1 (one query per video, hit if any own caption ranks within K)

Statistics (as steps 3 and 5): ICC(1) of per-caption hit@1 within videos and of paired differences; naive SE
(captions iid), cluster-robust CR1 SE and cluster-bootstrap SE (1,000 reps); MDE = 2.8 x CR1 SE (80% power, two-sided
0.05); significance by the CR1 SE; counts of pairs significant naively but not clustered. No multiplicity correction.
Theory prediction, recorded before results: with m = 43.9 captions per video and the paired-difference ICC seen on
COCO (0.18), clustered SEs should be about sqrt(1 + 42.9 x 0.18) = 2.9x naive. Reported whatever the outcome.

Experiments
  M1  zero-shot: the 16 open_clip models of step 3 (120 pairs).
  P   pilot, validation split ONLY: ViT-B-16 laion2b_s34b_b88k, seed 0, recipe V0 with 5, 10 or 20 epochs; the epoch
      count with the best val text-to-video R@1 is fixed for every later run (ties within 0.5 point: fewer epochs).
      Gate: the chosen run must beat the zero-shot model on val, else stop and report (no tuning on test).
  M2  fine-tuned families: the 5 ViT-B/16 families of step 5A, V0, seed 0 (10 pairs).
  M3  seeds: ViT-B-16 laion2b_s34b_b88k, V0 and V1, seeds 0-9 each (V0 seed 0 shared with M2). As step 4: seed SD,
      seed vs test SE, single-seed wrong-winner rate (ties excluded) and naive vs clustered significance for the
      10 x 10 pairings, and how often two seeds of the SAME recipe look significantly different (45 pairs each).
  H1  frame jitter: ViT-B-16 laion2b_s34b_b88k and ViT-B-32 openai zero-shot re-encoded from frames at segment
      starts instead of centres; R@1 change and whether their pair's verdicts change.
  Recipe V0: contrastive fine-tune of the whole model (symmetric InfoNCE, learnable logit scale clamped at 100), AdamW
  lr 1e-5, wd 0.1, betas (0.9, 0.98), batch 128 distinct videos (9 steps per epoch), 4 of the 12 cached frames and one
  caption drawn at random per video per step, warm-up 10% of steps then cosine, bf16 autocast, gradient checkpointing.
  V1 = V0 with lr 2e-5. Evaluation always uses all 12 frames.
Order (so the most important parts finish first): prepare, M1, H1, P, M2, M3, analyze. GPU budget cap: 12 hours.

Amendment 1 (2026-12-02, before any MSVD result): the source-id gate stopped the run because the OFFICIAL split puts one
of the 100 validation videos in a YouTube source that also appears in training. The test set shares no video or source
with train or val, so the gate stays strict for every pair involving test; train/val overlap is logged instead of
fatal, and the official split is kept. Validation only chooses the epoch count, so the effect is negligible.
Usage: msvd.py prepare|zeroshot|pilot|finetune|analyze|all --data DIR --out DIR [--smoke]
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'xmodal'))
from analyze import boot_se, cluster_se, icc1  # noqa: E402

REPO, REVISION = 'friedrichor/MSVD', '9aa95a3039c106ee9e0969d82d7ce5a9efab1196'
COUNTS = {'train': (1200, 48774), 'val': (100, 4290), 'test': (670, 27763)}
ZERO_SHOT = ['ViT-B-16-SigLIP2:webli', 'ViT-B-16-SigLIP:webli', 'ViT-B-16-quickgelu:metaclip_fullcc',
             'ViT-B-16:datacomp_xl_s13b_b90k', 'ViT-B-16:dfn2b', 'ViT-B-16:laion2b_s34b_b88k', 'ViT-B-16:laion400m_e31',
             'ViT-B-16:laion400m_e32', 'ViT-B-16:openai', 'ViT-B-32:laion2b_e16', 'ViT-B-32:laion2b_s34b_b79k',
             'ViT-B-32:laion400m_e31', 'ViT-B-32:laion400m_e32', 'ViT-B-32:openai', 'ViT-L-14:datacomp_xl_s13b_b90k',
             'ViT-L-14:openai']
FAMILIES = ['ViT-B-16:openai', 'ViT-B-16:laion2b_s34b_b88k', 'ViT-B-16:datacomp_xl_s13b_b90k', 'ViT-B-16:dfn2b',
            'ViT-B-16-quickgelu:metaclip_fullcc']
SEED_MODEL = 'ViT-B-16:laion2b_s34b_b88k'
JITTER = ['ViT-B-16:laion2b_s34b_b88k', 'ViT-B-32:openai']
RECIPES = {'V0': 1e-5, 'V1': 2e-5}
PILOT_EPOCHS = (5, 10, 20)
FRAMES, TRAIN_FRAMES, SIZE, BATCH, WD = 12, 4, 224, 128, 0.1


def norm_text(c):
    return ' '.join(c.lower().strip().rstrip('.').split())


def tag(spec):
    return spec.replace(':', '__')


# ---------------------------------------------------------------- data

def positions(n, start=False):
    """Frame indices: centres (or starts) of FRAMES equal segments of an n-frame video."""
    return [min(n - 1, int((i + (0 if start else 0.5)) * n / FRAMES)) for i in range(FRAMES)]


def crop(img):
    from PIL import Image
    img = img.convert('RGB'); w, h = img.size; s = SIZE / min(w, h)
    img = img.resize((max(SIZE, round(w * s)), max(SIZE, round(h * s))), Image.BICUBIC)
    w, h = img.size; l, t = (w - SIZE) // 2, (h - SIZE) // 2
    return np.asarray(img.crop((l, t, l + SIZE, t + SIZE)), dtype=np.uint8)


def decode(job):
    """(path, want_start) -> (centre frames, start frames or None). Two passes: count, then keep the chosen frames."""
    import av
    path, want_start = job
    with av.open(str(path)) as c:
        n = sum(1 for _ in c.decode(video=0))
    if n == 0:
        raise RuntimeError(f'no frames: {path}')
    sets = [positions(n)] + ([positions(n, start=True)] if want_start else [])
    need = set().union(*sets); kept = {}
    with av.open(str(path)) as c:
        for i, f in enumerate(c.decode(video=0)):
            if i in need:
                kept[i] = crop(f.to_image())
    out = [np.stack([kept[i] for i in s]) for s in sets]
    return out[0], (out[1] if want_start else None)


def prepare(data, smoke=False):
    from huggingface_hub import hf_hub_download
    import zipfile
    data.mkdir(parents=True, exist_ok=True)
    meta = {s: json.loads(Path(hf_hub_download(REPO, f'msvd_{s}.json', repo_type='dataset', revision=REVISION,
                                                local_dir=data / 'raw')).read_text()) for s in COUNTS}
    for s, (nv, nc) in COUNTS.items():
        got = (len(meta[s]), sum(len(x['caption']) for x in meta[s]))
        assert smoke or got == (nv, nc), f'{s}: expected {(nv, nc)}, got {got}'
    source = lambda v: v.rsplit('_', 2)[0]
    for a, b in itertools.combinations(COUNTS, 2):
        assert not {x['video_id'] for x in meta[a]} & {x['video_id'] for x in meta[b]}, f'video overlap {a}/{b}'
        shared = {source(x['video_id']) for x in meta[a]} & {source(x['video_id']) for x in meta[b]}
        if 'test' in (a, b):
            assert not shared, f'source overlap {a}/{b}'
        else:   # amendment 1: train/val may share a source in the official split; logged, not fatal
            print(json.dumps({'amendment': 1, 'shared_sources_train_val': sorted(shared)}), flush=True)
    videos = data / 'raw' / 'videos'
    if not (videos / '.done').exists():
        z = hf_hub_download(REPO, 'MSVD_Videos.zip', repo_type='dataset', revision=REVISION, local_dir=data / 'raw')
        zipfile.ZipFile(z).extractall(videos); (videos / '.done').touch()
    files = {p.name: p for p in videos.rglob('*.avi')}
    for s in COUNTS:
        out = data / f'msvd-{s}'
        if (out / 'frames.npy').exists():
            continue
        out.mkdir(parents=True, exist_ok=True); rows = meta[s]; t = time.time()
        with Pool() as pool:
            got = pool.map(decode, [(files[x['video']], s == 'test') for x in rows], chunksize=4)
        np.save(out / 'frames.tmp.npy', np.stack([g[0] for g in got]))
        if s == 'test':
            np.save(out / 'frames_start.npy', np.stack([g[1] for g in got]))
        captions, owner, repeat = [], [], []
        for i, x in enumerate(rows):
            seen = set()
            for c in x['caption']:
                captions.append(c); owner.append(i); repeat.append(norm_text(c) in seen); seen.add(norm_text(c))
        sources = {v: j for j, v in enumerate(sorted({source(x['video_id']) for x in rows}))}
        np.save(out / 'owner.npy', np.asarray(owner)); np.save(out / 'repeat.npy', np.asarray(repeat))
        np.save(out / 'source.npy', np.asarray([sources[source(x['video_id'])] for x in rows]))
        (out / 'captions.json').write_text(json.dumps(captions))
        (out / 'frames.tmp.npy').rename(out / 'frames.npy')
        print(json.dumps({'prepared': s, 'videos': len(rows), 'captions': len(captions), 'repeats': int(sum(repeat)),
                          'sources': len(sources), 'seconds': round(time.time() - t)}), flush=True)


def load(data, split, start=False):
    d = data / f'msvd-{split}'
    return {'frames': np.load(d / ('frames_start.npy' if start else 'frames.npy'), mmap_mode='r'),
            'captions': json.loads((d / 'captions.json').read_text()), 'owner': np.load(d / 'owner.npy'),
            'repeat': np.load(d / 'repeat.npy'), 'source': np.load(d / 'source.npy')}


# ---------------------------------------------------------------- models

def build(spec, device, smoke=False):
    import open_clip
    name, pre = spec.split(':')
    model, _, _ = open_clip.create_model_and_transforms(name, pretrained=None if smoke else pre)
    cfg = model.visual.preprocess_cfg; assert tuple(cfg['size']) == (SIZE, SIZE), (spec, cfg['size'])
    model.norm = (np.asarray(cfg['mean'], np.float32), np.asarray(cfg['std'], np.float32))
    return model.to(device), open_clip.get_tokenizer(name)


def to_input(frames, model, device):
    import torch
    mean, std = (torch.as_tensor(v, device=device).view(1, 3, 1, 1) for v in model.norm)
    x = torch.from_numpy(np.ascontiguousarray(frames)).to(device).permute(0, 3, 1, 2).float() / 255
    return (x - mean) / std


def encode_videos(model, frames, device):
    """frames (V, F, H, W, 3) uint8 -> (V, D): mean of normalised frame embeddings, renormalised."""
    import torch.nn.functional as F
    v, f = frames.shape[:2]
    x = F.normalize(model.encode_image(to_input(frames.reshape(v * f, *frames.shape[2:]), model, device)).float(), dim=-1)
    return F.normalize(x.view(v, f, -1).mean(1), dim=-1)


def evaluate(model, tok, split, device):
    import torch
    import torch.nn.functional as F
    model.eval(); vid, txt = [], []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=device == 'cuda'):
        for s in range(0, len(split['frames']), 32):
            vid.append(encode_videos(model, split['frames'][s:s + 32], device))
        for s in range(0, len(split['captions']), 1000):
            txt.append(F.normalize(model.encode_text(tok(split['captions'][s:s + 1000]).to(device)).float(), dim=-1))
    vid, txt = torch.cat(vid), torch.cat(txt); own = torch.as_tensor(split['owner'], device=device)
    sim = txt @ vid.T; t2v = (sim > sim[torch.arange(len(txt), device=device), own][:, None]).sum(1)
    v2t = torch.stack([(sim[:, i] > sim[own == i, i].max()).sum() for i in range(len(vid))])
    t2v, v2t = t2v.cpu().numpy(), v2t.cpu().numpy()
    return t2v, v2t, {**{f't2v_R@{k}': float((t2v < k).mean() * 100) for k in (1, 5, 10)},
                      **{f'v2t_R@{k}': float((v2t < k).mean() * 100) for k in (1, 5, 10)}}


def save(out, name, t2v, v2t, metrics, extra=None):
    np.savez(out / f'{name}.npz', t2v=t2v, v2t=v2t)
    (out / f'{name}.json').write_text(json.dumps({'run': name, **(extra or {}), 'metrics': metrics}, indent=2))
    print(json.dumps({'run': name, **metrics}), flush=True)


def zeroshot(data, out, device, smoke=False):
    test = load(data, 'test'); start = load(data, 'test', start=True)
    for spec in (JITTER + ['ViT-L-14:openai'] if smoke else ZERO_SHOT) + [f'{s}@start' for s in JITTER]:
        base = spec.split('@')[0]; name = f"zs__{tag(base)}{'__start' if '@' in spec else ''}"
        if (out / f'{name}.json').exists():
            continue
        try:
            model, tok = build(base, device, smoke)
        except Exception as e:  # keep going if one checkpoint is unavailable
            print(json.dumps({'model': spec, 'error': repr(e)[:300]}), flush=True); continue
        save(out, name, *evaluate(model, tok, start if '@' in spec else test, device), {'model': base}); del model


def finetune(data, out, spec, recipe, seed, epochs, device, tests=('val', 'test'), smoke=False):
    import torch
    import torch.nn.functional as F
    name = f'ft__{tag(spec)}__{recipe}-e{epochs}-s{seed}'
    if all((out / f'{name}__{t}.json').exists() for t in tests):
        return name
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    train = load(data, 'train'); by_video = {}
    for j, i in enumerate(train['owner']):
        by_video.setdefault(int(i), []).append(j)
    model, tok = build(spec, device, smoke); model.set_grad_checkpointing(True); model.train()
    tokens = tok(train['captions']); n = len(train['frames'])
    per_epoch = max(1, n // BATCH); total = 3 if smoke else epochs * per_epoch; warm = max(1, total // 10)
    decay = [p for k, p in model.named_parameters() if p.ndim >= 2 and 'logit_scale' not in k]
    rest = [p for k, p in model.named_parameters() if not (p.ndim >= 2 and 'logit_scale' not in k)]
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': WD}, {'params': rest, 'weight_decay': 0.0}],
                            lr=RECIPES[recipe], betas=(0.9, 0.98), eps=1e-6)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    step, t0, losses = 0, time.time(), []
    while step < total:
        order = rng.permutation(n)
        for b in range(per_epoch):
            if step >= total:
                break
            idx = np.sort(order[b * BATCH:(b + 1) * BATCH])
            pick = np.sort(np.stack([rng.choice(FRAMES, TRAIN_FRAMES, replace=False) for _ in idx]), 1)
            frames = np.stack([train['frames'][i][p] for i, p in zip(idx, pick)])
            cap = [by_video[int(i)][rng.integers(len(by_video[int(i)]))] for i in idx]
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device == 'cuda'):
                fv = encode_videos(model, frames, device); ft = F.normalize(model.encode_text(tokens[cap].to(device)), dim=-1)
                logits = model.logit_scale.exp() * fv @ ft.float().T; labels = torch.arange(len(idx), device=device)
                loss = (F.cross_entropy(logits.float(), labels) + F.cross_entropy(logits.T.float(), labels)) / 2
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            with torch.no_grad():
                model.logit_scale.clamp_(0, math.log(100))
            losses.append(float(loss)); step += 1
    extra = {'model': spec, 'recipe': recipe, 'seed': seed, 'epochs': epochs, 'steps': step,
             'train_seconds': round(time.time() - t0), 'final_loss': float(np.mean(losses[-9:]))}
    for t in tests:
        save(out, f'{name}__{t}', *evaluate(model, tok, load(data, t), device), extra)
    del model; torch.cuda.empty_cache()
    return name


def pilot(data, out, device, smoke=False):
    """Choose the epoch count on the validation split only, then check the gate."""
    if (out / 'pilot.json').exists():
        return json.loads((out / 'pilot.json').read_text())
    model, tok = build(SEED_MODEL, device, smoke)
    zs = evaluate(model, tok, load(data, 'val'), device)[2]['t2v_R@1']; del model
    val = {}
    for e in ((1,) if smoke else PILOT_EPOCHS):
        name = finetune(data, out, SEED_MODEL, 'V0', 0, e, device, tests=('val',), smoke=smoke)
        val[e] = json.loads((out / f'{name}__val.json').read_text())['metrics']['t2v_R@1']
    best = max(val.values()); chosen = min(e for e, v in val.items() if v >= best - 0.5)
    result = {'val_t2v_R@1_zero_shot': zs, 'val_t2v_R@1_by_epochs': val, 'chosen_epochs': chosen,
              'gate_beats_zero_shot': bool(val[chosen] > zs)}
    (out / 'pilot.json').write_text(json.dumps(result, indent=2)); print(json.dumps(result), flush=True)
    return result


# ---------------------------------------------------------------- analysis

def pair_stats(d, g, rng, reps):
    naive = float(d.std(ddof=1) / np.sqrt(len(d))); cl = cluster_se(d, g); bs = boot_se(d, g, reps, rng)
    return {'diff': float(d.mean()), 'icc_diff': icc1(d, g), 'se_naive': naive, 'se_cluster': cl, 'se_boot': bs,
            'se_ratio': cl / naive, 'mde_naive': 2.8 * naive, 'mde_cluster': 2.8 * cl,
            'sig_naive': bool(abs(d.mean()) > 1.96 * naive), 'sig_cluster': bool(abs(d.mean()) > 1.96 * cl)}


def compare(hits, owner, source, keep, rng, reps):
    """All pairs of a {name: per-caption hit@1 x 100} dict, clustered by video and by YouTube source."""
    g = np.unique(owner[keep], return_inverse=True)[1]; gs = np.unique(source[owner[keep]], return_inverse=True)[1]
    m = float((np.bincount(g) ** 2).sum() / len(g))
    rep = {'captions': int(keep.sum()), 'videos': int(g.max() + 1), 'sources': int(gs.max() + 1), 'captions_per_video': m,
           'models': {k: {'t2v_R@1': float(v[keep].mean()), 'icc_hit1': icc1(v[keep] / 100, g)} for k, v in hits.items()},
           'pairs': {}}
    for a, b in itertools.combinations(sorted(hits), 2):
        d = hits[a][keep] - hits[b][keep]
        if not d.any():  # identical per-caption hits: nothing to test (only seen in smoke runs)
            rep.setdefault('identical_pairs', []).append(f'{a} vs {b}'); continue
        s = pair_stats(d, g, rng, reps)
        s['se_source'] = cluster_se(d, gs); s['sig_source'] = bool(abs(d.mean()) > 1.96 * s['se_source'])
        rep['pairs'][f'{a} vs {b}'] = s
    p = list(rep['pairs'].values())
    if not p:
        return rep
    rep['summary'] = {'pairs': len(p), 'se_ratio_median': float(np.median([x['se_ratio'] for x in p])),
                      'se_ratio_range': [float(min(x['se_ratio'] for x in p)), float(max(x['se_ratio'] for x in p))],
                      'source_over_video_se_median': float(np.median([x['se_source'] / x['se_cluster'] for x in p])),
                      'mde_cluster_median': float(np.median([x['mde_cluster'] for x in p])),
                      'mde_cluster_range': [float(min(x['mde_cluster'] for x in p)), float(max(x['mde_cluster'] for x in p))],
                      'icc_diff_median': float(np.median([x['icc_diff'] for x in p])),
                      'naive_only_significant': sum(x['sig_naive'] and not x['sig_cluster'] for x in p),
                      'video_only_significant': sum(x['sig_cluster'] and not x['sig_source'] for x in p)}
    return rep


def analyze(data, out, reps=1000):
    rng = np.random.default_rng(0); test = load(data, 'test'); owner, source = test['owner'], test['source']
    hit = lambda name: (np.load(out / f'{name}.npz')['t2v'] < 1).astype(float) * 100
    report = {'theory_se_ratio_at_coco_icc': math.sqrt(1 + (43.9 - 1) * 0.18)}
    everything, unique = np.ones(len(owner), bool), ~test['repeat']
    zs = {tag(s): hit(f'zs__{tag(s)}') for s in ZERO_SHOT if (out / f'zs__{tag(s)}.npz').exists()}
    report['M1_zero_shot'] = {'primary': compare(zs, owner, source, everything, rng, reps),
                              'S1_unique_captions': compare(zs, owner, source, unique, rng, reps)}
    report['H1_frame_jitter'] = {}
    for s in JITTER:
        if not all((out / f'zs__{tag(s)}{x}.npz').exists() for x in ('', '__start')):
            continue
        a, b = hit(f'zs__{tag(s)}'), hit(f'zs__{tag(s)}__start')
        report['H1_frame_jitter'][tag(s)] = {'R@1_centres': float(a.mean()), 'R@1_starts': float(b.mean()),
                                             'per_caption_agreement': float((a == b).mean())}
    j = [tag(s) for s in JITTER]
    if all(k in zs and (out / f'zs__{k}__start.npz').exists() for k in j):
        starts = {k: hit(f'zs__{k}__start') for k in j}
        report['H1_frame_jitter']['pair_verdicts'] = {
            'centres': compare({k: zs[k] for k in j}, owner, source, everything, rng, reps)['pairs'],
            'starts': compare(starts, owner, source, everything, rng, reps)['pairs']}
    pil = json.loads((out / 'pilot.json').read_text()); report['P_pilot'] = pil; e = pil['chosen_epochs']
    run = lambda spec, r, s: f'ft__{tag(spec)}__{r}-e{e}-s{s}__test'
    fam = {tag(s): hit(run(s, 'V0', 0)) for s in FAMILIES if (out / f'{run(s, "V0", 0)}.npz').exists()}
    report['M2_families'] = {'primary': compare(fam, owner, source, everything, rng, reps),
                             'S1_unique_captions': compare(fam, owner, source, unique, rng, reps)}
    g = owner; per = {r: [hit(run(SEED_MODEL, r, s)) for s in range(10) if (out / f'{run(SEED_MODEL, r, s)}.npz').exists()]
                      for r in RECIPES}
    m3 = {'seeds': {r: len(v) for r, v in per.items()}}
    if all(len(v) >= 2 for v in per.values()):
        means = {r: np.array([v.mean() for v in per[r]]) for r in per}
        m3['recipes'] = {r: {'mean': float(means[r].mean()), 'seed_sd': float(means[r].std(ddof=1)),
                             'values': [float(x) for x in means[r]]} for r in per}
        diff = float(means['V0'].mean() - means['V1'].mean())
        dq = np.mean(per['V0'], 0) - np.mean(per['V1'], 0)
        single = []
        for a, b in itertools.product(per['V0'], per['V1']):
            d = a - b; single.append((d.mean(), abs(d.mean()) > 1.96 * d.std(ddof=1) / np.sqrt(len(d)),
                                      abs(d.mean()) > 1.96 * cluster_se(d, g)))
        m3['V0 - V1'] = {'diff': diff,
                         'se_seed': float(np.sqrt(means['V0'].var(ddof=1) / len(means['V0']) + means['V1'].var(ddof=1) / len(means['V1']))),
                         'se_test_clustered': cluster_se(dq, g),
                         'single_seed_range': [float(min(s[0] for s in single)), float(max(s[0] for s in single))],
                         'wrong_winner_rate': float(np.mean([np.sign(s[0]) == -np.sign(diff) for s in single])),
                         'single_seed_ties': int(sum(s[0] == 0 for s in single)),
                         'naive_sig_rate': float(np.mean([s[1] for s in single])),
                         'clustered_sig_rate': float(np.mean([s[2] for s in single]))}
        m3['same_recipe_pairs'] = {}
        for r in per:
            flags = [(abs((a - b).mean()) > 1.96 * (a - b).std(ddof=1) / np.sqrt(len(g)), abs((a - b).mean()) > 1.96 * cluster_se(a - b, g))
                     for a, b in itertools.combinations(per[r], 2)]
            m3['same_recipe_pairs'][r] = {'pairs': len(flags), 'naive_sig_rate': float(np.mean([f[0] for f in flags])),
                                          'clustered_sig_rate': float(np.mean([f[1] for f in flags]))}
    report['M3_seeds'] = m3
    (out / 'report-msvd.json').write_text(json.dumps(report, indent=2))
    for k in ('M1_zero_shot', 'M2_families'):
        print(k, json.dumps(report[k]['primary'].get('summary')), flush=True)
    print('M3', json.dumps({k: v for k, v in m3.items() if k != 'recipes'}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('job', choices=['prepare', 'zeroshot', 'pilot', 'finetune', 'analyze', 'all'])
    p.add_argument('--data', type=Path, default=Path('data')); p.add_argument('--out', type=Path, default=Path('runs'))
    p.add_argument('--boot', type=int, default=1000); p.add_argument('--smoke', action='store_true')
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if a.job in ('prepare', 'all'):
        prepare(a.data, a.smoke)
    if a.job in ('zeroshot', 'all'):
        zeroshot(a.data, a.out, device, a.smoke)
    if a.job in ('pilot', 'finetune', 'all'):
        pil = pilot(a.data, a.out, device, a.smoke)
        if not pil['gate_beats_zero_shot'] and not a.smoke:
            sys.exit('pilot gate failed: fine-tuning does not beat zero-shot on val; stop and report')
    if a.job in ('finetune', 'all'):
        e = pil['chosen_epochs']
        for spec in FAMILIES:  # M2
            finetune(a.data, a.out, spec, 'V0', 0, e, device, smoke=a.smoke)
        for s in range(2 if a.smoke else 10):  # M3, seed-major so partial runs stay balanced
            for r in RECIPES:
                finetune(a.data, a.out, SEED_MODEL, r, s, e, device, smoke=a.smoke)
    if a.job in ('analyze', 'all'):
        analyze(a.data, a.out, a.boot)


if __name__ == '__main__':
    main()
