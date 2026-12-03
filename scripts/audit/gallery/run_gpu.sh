#!/bin/bash
# Step 7 on one GPU machine (rules in gallery_audit.py). Expects ../xmodal next to this folder.
set -e
cd "$(dirname "$0")"
export DEBIAN_FRONTEND=noninteractive
while fuser /var/lib/dpkg/lock-frontend /var/lib/dpkg/lock >/dev/null 2>&1; do sleep 5; done
apt-get install -y -qq python3-venv python3-pip >/dev/null
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q torch torchvision open_clip_torch huggingface_hub transformers sentencepiece pandas pillow numpy
.venv/bin/pip install -q "retriewell>=0.5"   # results were produced with the same gallery_bootstrap algorithm (0.4.0)
.venv/bin/python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print(torch.cuda.get_device_name(0))"
MODELS='ViT-B-16-SigLIP2:webli,ViT-B-16-SigLIP:webli,ViT-B-16-quickgelu:metaclip_fullcc,ViT-B-16:datacomp_xl_s13b_b90k,ViT-B-16:dfn2b,ViT-B-16:laion2b_s34b_b88k,ViT-B-16:laion400m_e31,ViT-B-16:laion400m_e32,ViT-B-16:openai,ViT-B-32:laion2b_e16,ViT-B-32:laion2b_s34b_b79k,ViT-B-32:laion400m_e31,ViT-B-32:laion400m_e32,ViT-B-32:openai,ViT-L-14:datacomp_xl_s13b_b90k,ViT-L-14:openai'
.venv/bin/python ../xmodal/encode.py --data data --out emb --models "$MODELS" --datasets flickr,coco
.venv/bin/python gallery_audit.py --emb emb --out report-gallery.json
echo ALL_DONE
