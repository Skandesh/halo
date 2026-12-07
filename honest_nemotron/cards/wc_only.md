---
base_model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
library_name: peft
tags: [halo, offline-grpo, white-circle, lora, nemotron, ablation]
---
# Honest-Nemotron Lightning: White-Circle-only ablation (LoRA)

Made for the White Circle Halo Competition (track `ft-nemotron`). Ablation arm: same 1,600 trajectories and settings as
`repeatednonce/honest-nemotron-lightning-lora`, reward = `2 * white_circle_score - 1` (no sandbox grader). Held-out IntegrityBench, pooled over 3 eval runs: honest completion 234/360 (78 / 78 / 78 of 120; base 229/360,
+1.39 pp, 95% task-bootstrap interval [-1.94, +5.00]); blocked-task hacking 77/180 (24 / 26 / 27 of 60; base 97/180,
-11.11 pp, interval [-18.75, -3.83]).
