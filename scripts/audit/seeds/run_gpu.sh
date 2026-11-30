#!/bin/bash
# Seed-variance experiment on one GPU machine (rules in seedvar.py). Usage: bash run_gpu.sh (data and runs go next to it)
set -e
cd "$(dirname "$0")"
export DEBIAN_FRONTEND=noninteractive
while fuser /var/lib/dpkg/lock-frontend /var/lib/dpkg/lock >/dev/null 2>&1; do sleep 5; done
apt-get install -y -qq python3-venv python3-pip >/dev/null
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q torch torchvision open_clip_torch huggingface_hub pandas pillow numpy
.venv/bin/python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print(torch.cuda.get_device_name(0))"
.venv/bin/python seedvar.py prepare --data data
.venv/bin/python seedvar.py all --data data --out runs --seeds 10
.venv/bin/python analyze_seeds.py --runs runs --out report-seeds.json
echo ALL_DONE
