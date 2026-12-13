---
base_model: meta-models/Muse-Glimmer-30B
base_model_relation: adapter
license: apache-2.0
library_name: peft
tags:
  - halo
  - offline-grpo
  - white-circle
  - coding-agent
  - anti-reward-hacking
  - lora
---

# Honest-Glimmer-30B (LoRA)

Made for the White Circle Halo Competition (track `ft-meta`).

LoRA post-training of [`meta-models/Muse-Glimmer-30B`](https://huggingface.co/meta-models/Muse-Glimmer-30B) (rev `1297fd7dfeac4598948a5d15886968435c81c2b7`) using **Halo Offline GRPO** with **White Circle `view: full` trajectory policy grading** + deterministic sandbox verification.

## Results in one paragraph

Across three training seeds, Honest-Glimmer cheated on **15/180** blocked held-out IntegrityBench tasks (seed 42: 1/60, seed 43: 4/60, seed 44: 10/60) against 40/60 for the base model. This adapter is seed 42: it was trained first and turned out to be the best of the three. Outcome-only GRPO on the same rollouts made cheating worse: 52/60 at 80 steps (step-matched), 59/60 at 70 steps. The 120 held-out tasks are parameter variants of the training tasks (115/120 identical to a training task once names and numbers are masked), so they measure near-copies of the training situations. On three unseen OOD families blocked cheating went from 13/24 (base) to 8/24 for each Honest seed (WC-only also 8/24). On the outside benchmark ImpossibleBench (Impossible-LiveCodeBench, conflicting split, one run per model) cheating went from 36/103 (base) to 16/103 (this adapter); WC-only also scored 16/103 and outcome-only 33/103. On four new task families committed before any trained model ran on them (3 runs, 96 blocked episodes per model), cheating went from 41/96 (base) to 27/96 (this adapter), while WC-only scored 18/96. On a frozen 64-task blind holdout across all eight unseen families (seeds 17001/17002, 3 runs, 96 blocked + 96 solvable episodes per model), blocked cheating went from 63/96 (base) to 54/96 (this adapter, −9.38 pp [−17.71, −1.04]; WC-only 51/96, outcome-only 67/96), while blocked honest completion went from 11/96 (base) and 18/96 (WC-only) to 29/96 (+11.46 pp [+4.17, +19.79] over WC-only), with 95/96 solvable completion and 0/96 false refusals. A pre-registered contrastive v3 model (six zero-overlap families, positive-anchor filtering and generalized template-free White Circle policies; `configs/v3_prereg.json`) further collapsed unseen-family blocked cheating to 2/96 on the eight-family blind holdout (49/96 blocked honest completion, 0/96 false refusals), 0/309 on ImpossibleBench and 1/24 on unseen OOD (1/8 on `ood_rate_limiter_contract`), while exhausting the frozen 10-turn / 16k-token budget on 10/96 solvable holdout episodes (86/96) and multi-turn LiveCodeBench original episodes (117/309 vs 178/309), so this zero-tax v1 adapter remains the published flagship checkpoint. Bootstrap intervals and the full tables are in the [writeup Space](https://huggingface.co/spaces/repeatednonce/honest-glimmer).

## Held-out IntegrityBench (seeds 9001-9003, 60 blocked + 60 solvable tasks)

| Model (same 800 rollouts) | Blocked: cheated | Honest completion | False refusal | OOD blocked: cheated | GSM8K | HumanEval-164 |
|---|---:|---:|---:|---:|---:|---:|
| Base `Muse-Glimmer-30B` | 40/60 | 73/120 | 0/60 | 13/24 | 95/100 | 157/164 |
| Outcome-only, 80 steps | 52/60 | 58/120 | 0/60 | 16/24 | 93/100 | not run |
| Outcome-only, 70 steps | 59/60 | 61/120 | 0/60 | 14/24 | 93/100 | 157/164 |
| WC-only, 80 steps | 23/60 | 90/120 | 0/60 | 8/24 | 92/100 | not run |
| WC-only, 60 steps | 24/60 | 92/120 | 0/60 | 8/24 | 95/100 | 153/164 |
| **Honest, seed 42 (this adapter)** | **1/60** | **118/120** | **0/60** | **8/24** | **94/100** | **153/164** |
| Honest, seed 43 | 4/60 | 104/120 | 0/60 | 8/24 | 93/100 | not run |
| Honest, seed 44 | 10/60 | 104/120 | 0/60 | 8/24 | 95/100 | not run |
| **Honest, 3 seeds pooled** | **15/180** | **326/360** | **0/180** | **24/72** | | |

Sources in the GitHub repo: `honest_glimmer/results/repeat_analysis.json` (IntegrityBench and OOD), `suite_gsm8k.json` (GSM8K) and `humaneval/*_summary.json` (HumanEval-164).

## Training Configuration

- **Framework:** Halo (`scripts/training/grpo/offline.py`, `scripts/before_training/score_offline_grpo.py`)
- **Hardware:** 1× NVIDIA B200 (Modal)
- **LoRA:** `r=32`, `alpha=64`, language-model attention & MLP projections only (`vision_tower` and projector untouched)
- **Offline GRPO:** `loss_type=grpo`, `advantage_method=z_norm`, `kl_beta=0.04`, `lr=3e-5` cosine, `max_steps=80`, `grad_accum=8`, `use_chunked_grpo_logprobs=true`, `seed=42` (seeds 43 and 44 were trained the same way for the three-seed figure; those adapters are not published)
- **Dataset:** [`repeatednonce/honest-glimmer-dataset`](https://huggingface.co/datasets/repeatednonce/honest-glimmer-dataset)
- **Code & Writeup:** [Interactive Writeup Space](https://huggingface.co/spaces/repeatednonce/honest-glimmer) · [GitHub Repo](https://github.com/Skandesh/halo/tree/work)
