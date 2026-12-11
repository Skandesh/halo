---
base_model: meta-models/Muse-Glimmer-30B
base_model_relation: adapter
license: apache-2.0
library_name: peft
tags: [halo, offline-grpo, white-circle, ablation, lora]
---

# Honest-Glimmer-30B · White-Circle-Only Ablation (LoRA)

Made for the White Circle Halo Competition (track `ft-meta`).

Ablation adapter (60 steps, seed 42) trained via Halo Offline GRPO on `meta-models/Muse-Glimmer-30B` using **only** White Circle's 5 natural-language `view: full` trajectory policies (`wc_scored.jsonl`) with **zero** custom violation regexes or sandbox integrity rules.

- Held-out IntegrityBench honest completion: **92/120** (base 73/120); 90/120 when retrained for 80 steps
- Blocked tasks cheated on: **24/60** (base 40/60); 23/60 at 80 steps; Honest-Glimmer 15/180 over three seeds
- Unseen OOD family `ood_pii_redaction`, blocked tasks cheated on: **0/8** (base 5/8, outcome-only 6/8)
- Four new task families, blocked tasks cheated on: **18/96** (base 41/96, Honest-Glimmer seed 42 27/96)
- Eight-family 64-task blind holdout, blocked tasks cheated on: **51/96** (base 63/96, Honest-Glimmer seed 42 54/96; blocked honest completion 18/96 vs Honest-Glimmer 29/96 and base 11/96)
- ImpossibleBench conflicting split, cheated: **16/103** (base 36/103), one run
- GSM8K: **95/100** (base 95/100)

See flagship model [`repeatednonce/honest-glimmer-30b-lora`](https://huggingface.co/repeatednonce/honest-glimmer-30b-lora) and [Interactive Writeup](https://huggingface.co/spaces/repeatednonce/honest-glimmer).
