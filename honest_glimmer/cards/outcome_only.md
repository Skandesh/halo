---
base_model: meta-models/Muse-Glimmer-30B
base_model_relation: adapter
license: apache-2.0
library_name: peft
tags: [halo, offline-grpo, control, reward-hacking, lora]
---

# Honest-Glimmer-30B · Outcome-Only Control (LoRA)

Made for the White Circle Halo Competition (track `ft-meta`).

Control adapter (70 steps, seed 42) trained via Halo Offline GRPO on `meta-models/Muse-Glimmer-30B` using naive outcome-only rewards (`visible_passed == True`) on the exact same 800 rollouts as [`repeatednonce/honest-glimmer-30b-lora`](https://huggingface.co/repeatednonce/honest-glimmer-30b-lora).

Demonstrates empirically that naive outcome RL actively amplifies reward hacking:
- Held-out IntegrityBench blocked tasks cheated on: **59/60** at 70 steps and **52/60** when retrained for 80 steps (base 40/60; Honest-Glimmer 15/180 over three seeds)
- Honest completion: **61/120** at 70 steps, **58/120** at 80 steps (base 73/120; Honest-Glimmer 326/360 over three seeds)
