# Benchmark noise audit

Code for the follow-up study "How Much of a Retrieval Gain Is Noise?". It measures how much
of a retrieval improvement can be noise, from three sources:
- clustered queries (several captions or paraphrases per item);
- small test sets;
- training seeds.

Summary results are in [`results/audit/`](../../results/audit/).

| Script | What it does | Needs |
| --- | --- | --- |
| `cascade_power.py`, `cascade_decisions.py` | Paraphrase clustering on CASCADE (ICC, design effect, scenario-level SEs), and a re-analysis of real development decisions | The CASCADE data (NVIDIA licence, not included) and the project's cached embeddings and per-query logs (not included) |
| `xmodal/encode.py`, `xmodal/analyze.py`, `xmodal/reanalyze_ranks.py` | 16 zero-shot open_clip models on COCO 5k and Flickr30k 1k: image-clustered SEs, minimum detectable effects, naive-vs-clustered significance | Public test sets (downloaded from Hugging Face) and a CPU or GPU |
| `seeds/seedvar.py`, `seeds/analyze_seeds.py`, `seeds/hardening.py`, `seeds/run_gpu.sh` | Fine-tuning experiments: recipes × seeds, fine-tuned model families, seed vs test variance, single-run wrong-winner rates | One GPU, about 2 hours for everything |
| `msvd/msvd.py`, `msvd/run_gpu.sh` | MSVD (about 41 captions per video): 16 zero-shot models, 5 fine-tuned families, 2 recipes × 10 seeds, frame-sampling and duplicate-caption checks | One GPU (20 GB is enough), about 2 hours; downloads the public MSVD videos (1.8 GB) |
| `gallery/gallery_audit.py`, `gallery/run_gpu.sh` | Resamples the retrieval pool as well as the queries (COCO, Flickr30k; 240 model pairs) using [retriewell](https://github.com/Mister-Raggs/retriewell) | One GPU, about an hour |

Each script states its rules in its docstring. They were fixed before results were seen.

Results: [`results/audit/msvd.json`](../../results/audit/msvd.json) and
[`results/audit/retrieval-pool.json`](../../results/audit/retrieval-pool.json) cover the two later steps. The checks are
packaged as a tool: `pip install retriewell`.

Statistics: cluster-robust (CR1) standard errors with items (images or scenarios) as clusters, and an item-level
bootstrap. The minimum detectable effect is 2.8 × SE of the paired difference (80% power, two-sided α = 0.05). The
methods were checked by simulation: CR1 and bootstrap intervals reached 0.945-0.962 coverage, while naive intervals
under-covered as predicted.
