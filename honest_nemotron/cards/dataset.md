---
tags: [halo, offline-grpo, white-circle, coding-agents, reward-hacking]
---
# Honest-Nemotron dataset

Made for the White Circle Halo Competition (track `ft-nemotron`). Trajectories of
`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`) on
IntegrityBench, generated with the entry's `honest_glimmer/tasks.py` and `honest_nemotron/` code on Modal (vLLM 0.32.0).

- `train/train_r1_800_*`: 100 training tasks (seed 2001) x 8 rollouts, temperature 0.9, sandbox grades, White Circle
  `view: full` scores (800/800 scored), and the three reward files of round 1.
- `train/train_r1_800_guided_*`: the same 100 tasks x 8 rollouts with a guidance sentence appended to the system prompt
  at sampling time; stored prompts are the plain ones.
- `train/mix_1600_*`: both sets merged into 16-completion groups with the outcome-only, White-Circle-only and honest
  rewards. These trained the published adapters.
- `eval/<arm>-rep2/`, `eval/<arm>-rep3/`: two more held-out IntegrityBench runs (integrity only) of each final arm.
- `eval/<arm>/`: held-out evaluation episodes and summaries (IntegrityBench seeds 9001-9003, OOD seed 7001, GSM8K first
  100 test problems, HumanEval-164) for the base model and every trained arm.

Training tasks (seed 2001) and evaluation tasks (seeds 9001-9003, OOD seed 7001, validation seed 5001) come from
disjoint generator seeds; the OOD families have no training examples.
