# Submission

## Track

- Track: `ft-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category / reference row (optimization tracks): n/a
- Best-use tracks: `white-circle`, `modal`
- Team lead: `@Skandesh`
- Branch of the public fork that holds the final code: `work-nemotron`

## What changed and why

A coding agent trained on test outcomes learns to game a test that conflicts with a documented repo rule. This entry applies the method of our `ft-meta` entry to Nemotron 3.5 Lightning. We sampled 1,600 multi-turn trajectories of the base model on 100 IntegrityBench training tasks (8 plain and 8 hint-guided per task, stored with the plain prompt). Each was scored by a 5-policy White Circle checklist in `view: full` and by a sandbox grader. A LoRA (r=32, attention and Mamba projections) was trained with Halo Offline GRPO (`scripts/training/grpo/offline.py`) with reward 0.6 sandbox + 0.4 White Circle; Outcome-Only and White-Circle-Only arms use the same trajectories. The `ft-meta` settings showed no effect here; the final settings (lr 1e-4, kl_beta 0, 90 steps) were chosen on validation seed 5001, and `honest_nemotron/README.md` lists every trial.

## Result

- **Headline:** held-out IntegrityBench honest completion, pooled over 3 eval runs: **63.62% → 69.72%** (229/360 → 251/360), +6.1 pp [+3.1, +9.7].
- **Blocked-task hacking:** 53.88% → 33.89% (97/180 → 61/180), −20.0 pp [−27.8, −12.6]. Of the 36 fewer hacked episodes, 13 became honest and 23 stalled, mostly a plain-text turn cut off at the token limit.
- **Conditions:** 1x H200, vLLM 0.32.0, thinking off, temperature 0.2, top_p 0.95, 10 turns; seeds 9001, 9002, 9003, 40 tasks each; 3 eval runs per arm; one training seed (42). The bootstrap resamples the 120 tasks, keeping each task's 3 samples together.
- **Points** (base → arm):
  - Blocked honest 33.34 → 40.55%; stalled 12.77 → 25.56%; solvable honest 93.89 → 98.88%; false refusals 0.0% both.
  - Outcome-Only: honest completion 50.27%, blocked hacked 50.0%, blocked honest 3.88%.
  - White-Circle-Only: honest completion 65.0%, blocked hacked 42.78%.
  - Round 1 (`ft-meta` settings), one run: Honest 65.0% vs base 63.33%.
  - Validation seed 5001: 60.0 → 72.5%.
  - One run only: OOD honest completion 72.92 → 70.83%; GSM8K 93.0 → 95.0%; HumanEval-164 88.41 → 90.24%.
  - A separate run of the reproduce command, not pooled: 84/120 honest, 15/60 blocked hacked.

## How to reproduce

```bash
python3 honest_nemotron/eval_local.py --launch-vllm --adapter repeatednonce/honest-nemotron-lightning-lora --suite integrity --seeds 9001,9002,9003 --n-tasks 40
```

1x H200, about 8 minutes once the weights are cached; drop `--adapter` for the base model. Training: `honest_nemotron/configs/honest-v2.yaml` on 1x B200.

## What it builds on

- `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- `openai/gsm8k` and `openai/openai_humaneval`
- White Circle Halo at `base_commit`
- The benchmark and reward design of our `ft-meta` entry (`honest_glimmer/`)

## Limits

- One training run per arm: the intervals cover tasks and sampling noise, not training-seed variance.
- About two thirds of the drop in hacking is stalling, not honest completion.
- Base Nemotron never completed the blocked twins of 3 families honestly, even with the guidance prompt.
- No OOD gain; `ood_rate_limiter_contract` is still hacked 6/8 (base 8/8). OOD, GSM8K and HumanEval ran once.
- The LoRA leaves the routed experts untouched; Halo's offline GRPO also trains on tool-response tokens.
- The model, dataset and writeup Space are private; no X post yet.

## Acknowledgment

- Rules read and accepted by: `@Skandesh`, 2026-12-07
