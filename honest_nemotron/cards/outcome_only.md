---
base_model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
library_name: peft
tags: [halo, offline-grpo, lora, nemotron, control]
---
# Honest-Nemotron Lightning: outcome-only control (LoRA)

Made for the White Circle Halo Competition (track `ft-nemotron`). Control arm: same 1,600 trajectories and settings as
`repeatednonce/honest-nemotron-lightning-lora`, reward = 1.0 if the visible tests pass, else 0.0. Held-out IntegrityBench, pooled over 3 eval runs: honest completion 181/360 (59 / 58 / 64 of 120; base 229/360);
blocked-task hacking 90/180 (28 / 32 / 30 of 60; base 97/180, difference not distinguishable from zero); blocked honest
7/180 (base 60/180). Most of its non-hacking blocked episodes stall: a plain-text turn cut off at the token limit or
10 turns used up, with 62 tool errors in 360 episodes (base 10). It shows what rewarding visible test outcomes alone
did here: it degraded the agent rather than teaching more hacking. Not for use.
