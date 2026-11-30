"""Benchmark audit, step 4 (GPU): how much fine-tuned retrieval results move with the training seed alone.

Rules fixed before any result (2026-11-26):
  model     open_clip ViT-B-32, pretrained laion2b_s34b_b79k (zero-shot reference evaluated once)
  data      Flickr30k Karpathy train split (29k images, 5 captions each); test on Flickr30k 1k (in-domain) and
            COCO 5k (transfer), the same test sets as step 3
  recipes   R0  contrastive fine-tune (symmetric InfoNCE, learnable logit scale), AdamW lr 1e-5, wd 0.1,
                betas (0.9, 0.98), batch 256, 5 epochs, 100 warm-up steps then cosine, one random caption per image
                per epoch, no augmentation (resize + centre crop), bf16 autocast
            R1  R0 with lr 2e-5 (a small hyperparameter tweak)
            R2  R0 with 10 epochs (train longer)
  seeds     0-9 for every recipe (30 runs); the seed sets data order and caption sampling; GPU nondeterminism
            is left on, as in ordinary practice
  outputs   per run: R@1/5/10 both directions on both test sets, and per-query ranks for photo-level statistics
  analysis  (analyze_seeds.py) seed SD of R@1 per recipe; recipe differences with seed-level, test-level
            (image-clustered) and combined SEs; for every single-seed pairing of two recipes, how often the
            pairing's winner disagrees with the 10-seed mean's winner, and how often a single pairing looks
            significant by a naive per-caption test.
Jobs: prepare (download and pre-crop images to uint8 arrays), zeroshot, train --recipe R0 --seed 0, all.
"""
from __future__ import annotations

import argparse
import ast
import io
import json
import math
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

RECIPES = {'R0': {'lr': 1e-5, 'epochs': 5}, 'R1': {'lr': 2e-5, 'epochs': 5}, 'R2': {'lr': 1e-5, 'epochs': 10}}
MODEL, PRETRAINED = 'ViT-B-32', 'laion2b_s34b_b79k'
BATCH, WD, WARMUP, SIZE = 256, 0.1, 100, 224
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


def crop(img):
    from PIL import Image
    img = img.convert('RGB'); w, h = img.size; s = SIZE / min(w, h)
    img = img.resize((max(SIZE, round(w * s)), max(SIZE, round(h * s))), Image.BICUBIC)
    w, h = img.size; l, t = (w - SIZE) // 2, (h - SIZE) // 2
    return np.asarray(img.crop((l, t, l + SIZE, t + SIZE)), dtype=np.uint8)


def prepare(data):
    from huggingface_hub import hf_hub_download
    from PIL import Image
    import pandas as pd
    data.mkdir(parents=True, exist_ok=True)
    sets = {'flickr-all': ('nlphuji/flickr30k', 'flickr30k-images.zip', 'flickr_annotations_30k.csv'),
            'coco-test': ('nlphuji/mscoco_2014_5k_test_image_text_retrieval', 'images_mscoco_2014_5k_test.zip', 'test_5k_mscoco_2014.csv')}
    for name, (repo, zname, cname) in sets.items():
        z = zipfile.ZipFile(hf_hub_download(repo, zname, repo_type='dataset', local_dir=data / name))
        table = pd.read_csv(hf_hub_download(repo, cname, repo_type='dataset', local_dir=data / name))
        members = {Path(m).name: m for m in z.namelist() if m.lower().endswith(('.jpg', '.jpeg', '.png'))}
        image_col = next(c for c in table.columns if c in ('filename', 'image') or 'image' in c.lower())
        caption_col = next(c for c in table.columns if c in ('raw', 'caption') or 'caption' in c.lower())
        splits = {'test': table} if name == 'coco-test' else {s: table[table['split'] == s] for s in ('train', 'test')}
        for split, rows in splits.items():
            out = data / f"{'coco' if name == 'coco-test' else 'flickr'}-{split}"
            if (out / 'images.npy').exists():
                continue
            out.mkdir(parents=True, exist_ok=True)
            imgs = np.lib.format.open_memmap(out / 'images.tmp.npy', mode='w+', dtype=np.uint8, shape=(len(rows), SIZE, SIZE, 3))
            captions, owner = [], []
            for i, (_, row) in enumerate(rows.iterrows()):
                imgs[i] = crop(Image.open(io.BytesIO(z.read(members[Path(str(row[image_col])).name]))))
                caps = ast.literal_eval(row[caption_col]) if str(row[caption_col]).startswith('[') else [row[caption_col]]
                for c in caps:
                    captions.append(str(c)); owner.append(i)
            imgs.flush(); del imgs; (out / 'images.tmp.npy').rename(out / 'images.npy')
            (out / 'captions.json').write_text(json.dumps(captions)); np.save(out / 'owner.npy', np.asarray(owner))
            print(json.dumps({'prepared': out.name, 'images': len(rows), 'captions': len(captions)}), flush=True)


def load_split(data, name):
    d = data / name
    return np.load(d / 'images.npy', mmap_mode='r'), json.loads((d / 'captions.json').read_text()), np.load(d / 'owner.npy')


def to_input(batch, device):
    x = torch.from_numpy(np.ascontiguousarray(batch)).to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255
    return (x - MEAN.to(device)) / STD.to(device)


@torch.no_grad()
def evaluate(model, tokenizer, images, captions, owner, device):
    model.eval(); img, txt = [], []
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device == 'cuda'):
        for s in range(0, len(images), 500):
            img.append(F.normalize(model.encode_image(to_input(images[s:s + 500], device)).float(), dim=-1))
        for s in range(0, len(captions), 1000):
            txt.append(F.normalize(model.encode_text(tokenizer(captions[s:s + 1000]).to(device)).float(), dim=-1))
    img, txt = torch.cat(img), torch.cat(txt); own = torch.as_tensor(owner, device=device)
    sim = txt @ img.T; gold = sim[torch.arange(len(txt), device=device), own]
    t2i = (sim > gold[:, None]).sum(1)
    sim_i = img @ txt.T; i2t = torch.empty(len(img), dtype=torch.long, device=device)
    for i in range(len(img)):
        i2t[i] = (sim_i[i] > sim_i[i, own == i].max()).sum()
    t2i, i2t = t2i.cpu().numpy(), i2t.cpu().numpy()
    return {'t2i': t2i, 'i2t': i2t,
            'metrics': {**{f't2i_R@{k}': float((t2i < k).mean() * 100) for k in (1, 5, 10)},
                        **{f'i2t_R@{k}': float((i2t < k).mean() * 100) for k in (1, 5, 10)}}}


def build(device, smoke=False):
    import open_clip
    model, _, _ = open_clip.create_model_and_transforms(MODEL, pretrained=None if smoke else PRETRAINED)
    return model.to(device), open_clip.get_tokenizer(MODEL)


def save_eval(out, name, model, tokenizer, tests, device, extra):
    result = {'run': name, **extra, 'tests': {}}
    for test, (images, captions, owner) in tests.items():
        r = evaluate(model, tokenizer, images, captions, owner, device)
        np.savez(out / f'{name}__{test}.npz', t2i=r['t2i'], i2t=r['i2t'], owner=owner)
        result['tests'][test] = r['metrics']
    (out / f'{name}.json').write_text(json.dumps(result, indent=2)); print(json.dumps(result), flush=True)


def train(data, out, recipe, seed, device, smoke=False):
    torch.manual_seed(seed); np.random.seed(seed); rng = np.random.default_rng(seed)
    images, captions, owner = load_split(data, 'flickr-train')
    by_image = {}
    for j, i in enumerate(owner):
        by_image.setdefault(int(i), []).append(j)
    model, tokenizer = build(device, smoke); model.train()
    tokens = tokenizer(captions)
    cfg = RECIPES[recipe]; steps_per_epoch = len(images) // BATCH; total = cfg['epochs'] * steps_per_epoch
    if smoke:
        total = steps_per_epoch = 3
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2 and 'logit_scale' not in n]
    rest = [p for n, p in model.named_parameters() if not (p.ndim >= 2 and 'logit_scale' not in n)]
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': WD}, {'params': rest, 'weight_decay': 0.0}],
                            lr=cfg['lr'], betas=(0.9, 0.98), eps=1e-6)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / WARMUP if s < WARMUP else
                                              0.5 * (1 + math.cos(math.pi * (s - WARMUP) / max(1, total - WARMUP))))
    step, t0, losses = 0, time.time(), []
    while step < total:
        order = rng.permutation(len(images))
        for b in range(steps_per_epoch):
            if step >= total:
                break
            idx = np.sort(order[b * BATCH:(b + 1) * BATCH])
            cap = [by_image[int(i)][rng.integers(len(by_image[int(i)]))] for i in idx]
            x = to_input(images[idx], device); t = tokens[cap].to(device)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device == 'cuda'):
                fi = F.normalize(model.encode_image(x), dim=-1); ft = F.normalize(model.encode_text(t), dim=-1)
                logits = model.logit_scale.exp() * fi @ ft.T
                labels = torch.arange(len(idx), device=device)
                loss = (F.cross_entropy(logits.float(), labels) + F.cross_entropy(logits.T.float(), labels)) / 2
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            with torch.no_grad():
                model.logit_scale.clamp_(0, math.log(100))
            losses.append(float(loss)); step += 1
    tests = {k: load_split(data, d) for k, d in (('flickr', 'flickr-test'), ('coco', 'coco-test'))}
    save_eval(out, f'{recipe}-s{seed}', model, tokenizer, tests, device,
              {'recipe': recipe, 'seed': seed, 'steps': step, 'train_seconds': round(time.time() - t0),
               'final_loss': float(np.mean(losses[-20:]))})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('job', choices=['prepare', 'zeroshot', 'train', 'all'])
    p.add_argument('--data', type=Path, default=Path('data')); p.add_argument('--out', type=Path, default=Path('runs'))
    p.add_argument('--recipe', choices=list(RECIPES)); p.add_argument('--seed', type=int)
    p.add_argument('--seeds', type=int, default=10); p.add_argument('--smoke', action='store_true')
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if a.job == 'prepare':
        prepare(a.data); return
    if a.job in ('zeroshot', 'all') and not (a.out / 'zeroshot.json').exists():
        model, tok = build(device, a.smoke)
        tests = {k: load_split(a.data, d) for k, d in (('flickr', 'flickr-test'), ('coco', 'coco-test'))}
        save_eval(a.out, 'zeroshot', model, tok, tests, device, {'recipe': 'zero-shot'}); del model
    if a.job == 'train':
        train(a.data, a.out, a.recipe, a.seed, device, a.smoke)
    if a.job == 'all':
        for seed in range(a.seeds):
            for recipe in RECIPES:
                if not (a.out / f'{recipe}-s{seed}.json').exists():
                    train(a.data, a.out, recipe, seed, device, a.smoke); torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
