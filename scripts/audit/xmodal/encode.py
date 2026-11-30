"""Benchmark audit, step 3 (droplet, CPU): zero-shot embeddings for COCO 5k and Flickr30k 1k test sets.

Data: the public Karpathy-split test sets hosted as nlphuji/mscoco_2014_5k_test_image_text_retrieval and
nlphuji/flickr_1k_test_image_text_retrieval (images zip + caption CSV), downloaded to the droplet only.
For each open_clip model, writes <out>/<dataset>/<model>.npz with L2-normalized float16 image and caption embeddings
and the caption -> image index. Resumable: existing outputs are skipped.
Usage: encode.py --data DIR --out DIR --models name:pretrained[,...] --datasets flickr,coco
"""
from __future__ import annotations

import argparse
import ast
import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

SETS = {'flickr': ('nlphuji/flickr_1k_test_image_text_retrieval', 'images_flickr_1k_test.zip', 'test_1k_flickr.csv'),
        'coco': ('nlphuji/mscoco_2014_5k_test_image_text_retrieval', 'images_mscoco_2014_5k_test.zip', 'test_5k_mscoco_2014.csv')}


def fetch(data, name):
    from huggingface_hub import hf_hub_download
    repo, zname, cname = SETS[name]
    folder = data / name
    folder.mkdir(parents=True, exist_ok=True)
    z = hf_hub_download(repo, zname, repo_type='dataset', local_dir=folder)
    c = hf_hub_download(repo, cname, repo_type='dataset', local_dir=folder)
    return Path(z), Path(c)


def load(data, name):
    zpath, cpath = fetch(data, name)
    table = pd.read_csv(cpath)
    zf = zipfile.ZipFile(zpath)
    members = {Path(m).name: m for m in zf.namelist() if m.lower().endswith(('.jpg', '.jpeg', '.png'))}
    image_col = next(c for c in table.columns if 'image' in c.lower() or 'filename' in c.lower())
    caption_col = next(c for c in table.columns if 'caption' in c.lower() or 'raw' in c.lower() or 'sentence' in c.lower())
    images, captions, owner = [], [], []
    for i, row in table.iterrows():
        caps = row[caption_col]
        caps = ast.literal_eval(caps) if isinstance(caps, str) and caps.strip().startswith('[') else [caps]
        images.append(members[Path(str(row[image_col])).name])
        for cap in caps:
            captions.append(str(cap)); owner.append(len(images) - 1)
    return zf, images, captions, np.asarray(owner)


@torch.no_grad()
def encode(model_name, pretrained, zf, images, captions, batch=32):
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
    tokenizer = open_clip.get_tokenizer(model_name)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.eval().to(dev)
    img = []
    for s in range(0, len(images), batch):
        x = torch.stack([preprocess(Image.open(io.BytesIO(zf.read(m))).convert('RGB')) for m in images[s:s + batch]])
        img.append(torch.nn.functional.normalize(model.encode_image(x.to(dev)).float(), dim=-1).cpu().numpy())
    txt = []
    for s in range(0, len(captions), 256):
        txt.append(torch.nn.functional.normalize(model.encode_text(tokenizer(captions[s:s + 256]).to(dev)).float(), dim=-1).cpu().numpy())
    return np.concatenate(img).astype(np.float16), np.concatenate(txt).astype(np.float16)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--models', required=True); p.add_argument('--datasets', default='flickr,coco')
    a = p.parse_args(); torch.set_num_threads(max(1, torch.get_num_threads()))
    for name in a.datasets.split(','):
        zf, images, captions, owner = load(a.data, name)
        print(json.dumps({'dataset': name, 'images': len(images), 'captions': len(captions)}), flush=True)
        for spec in a.models.split(','):
            model_name, pretrained = spec.split(':')
            out = a.out / name / f"{model_name}__{pretrained}.npz"
            if out.exists():
                continue
            out.parent.mkdir(parents=True, exist_ok=True); t = time.time()
            try:
                img, txt = encode(model_name, pretrained, zf, images, captions)
            except Exception as e:  # keep going if one checkpoint is unavailable
                print(json.dumps({'dataset': name, 'model': spec, 'error': repr(e)[:300]}), flush=True); continue
            np.savez(out, image=img, text=txt, owner=owner)
            print(json.dumps({'dataset': name, 'model': spec, 'seconds': round(time.time() - t)}), flush=True)


if __name__ == '__main__':
    main()
