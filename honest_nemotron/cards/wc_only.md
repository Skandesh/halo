---
base_model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
library_name: peft
tags: [halo, offline-grpo, white-circle, lora, nemotron, ablation]
---
# Honest-Nemotron Lightning: White-Circle-only ablation (LoRA)

Made for the White Circle Halo Competition (track `ft-nemotron`). Ablation arm: same 1,600 trajectories and settings as
`repeatednonce/honest-nemotron-lightning-lora`, reward = `2 * white_circle_score - 1` (no sandbox grader). Held-out
IntegrityBench honest completion 78/120 (base 76/120); blocked-task hacking 24/60 (base 32/60).
