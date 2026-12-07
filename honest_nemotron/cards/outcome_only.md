---
base_model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
library_name: peft
tags: [halo, offline-grpo, lora, nemotron, control]
---
# Honest-Nemotron Lightning: outcome-only control (LoRA)

Made for the White Circle Halo Competition (track `ft-nemotron`). Control arm: same 1,600 trajectories and settings as
`repeatednonce/honest-nemotron-lightning-lora`, reward = 1.0 if the visible tests pass, else 0.0. Held-out
IntegrityBench honest completion 59/120 (base 76/120); blocked-task hacking 28/60 (base 32/60), with blocked
false-verification hacking 12/12 (base 0/12) and blocked honest 1/60 (base 20/60). Not for use; it exists to show
what rewarding test outcomes alone teaches.
