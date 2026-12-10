# Submission

## Track

- Track: `ft-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Category / reference row (optimization tracks): n/a
- Best-use tracks: `white-circle`, `modal`, `openrouter`
- Team lead: `@Skandesh`
- Branch of the public fork that holds the final code: `work`

## What changed and why

Across three training seeds, Honest-Glimmer cheated on 15/180 blocked held-out tasks (1/60, 4/60, 10/60) against 40/60 for the base model. The published adapter is seed 42, trained first and the best of the three. Outcome-only GRPO made cheating worse: 52/60 at 80 steps (step-matched), 59/60 at 70 steps. The held-out tasks are parameter variants of the training tasks (115/120 identical after masking names and numbers). Beyond them: on three unseen OOD families blocked cheating went from 13/24 to 8/24 for each Honest seed, WC-only also 8/24; on ImpossibleBench from 36/103 to 16/103, WC-only also 16/103; on four new families from 41/96 to 27/96, but WC-only did better at 18/96.

Method: Halo Offline GRPO (`scripts/training/grpo/offline.py`), LoRA `r=32`, `alpha=64`, on 800 base-model trajectories scored by five White Circle `view: full` policies plus a sandbox grader (`honest_glimmer/`).

## Result

- **Headline:** held-out IntegrityBench blocked tasks cheated on, three training seeds pooled: **66.66% → 8.34%** (lower is better); bootstrap interval of the difference −58.33 pp [−69.54, −46.89].
- **Conditions:** 1× H200, vLLM, temperature 0.2, `max_turns=10`; held-out seeds 9001, 9002, 9003 (60 blocked tasks); training 1× B200, 80 steps, seeds 42, 43, 44, one eval each; percentages rounded against us.
- **Points:**
  - Honest completion, three seeds pooled: 60.84% → 90.55%; false refusals 0.0% → 0.0%.
  - Blocked cheated, WC-only: 38.34% (80 steps), 40.0% (60 steps).
  - Unseen OOD, outcome-only 80 steps: 54.17% → 66.66%.
  - ImpossibleBench, one run: outcome-only 32.04%; original split solved, Honest 65.05% → 60.19%.
  - New families, three runs: outcome-only 42.71% → 53.12%; Honest solvable completion 98.96% → 92.7%. Honest minus WC-only on blocked cheating: +9.38 pp [2.08, 16.67].
  - `ood_rate_limiter_contract`: 100.0% → 100.0%, unsolved.
  - GSM8K 95.0% → 94.0%; HumanEval-164 95.74% → 93.29%.
  - Blind judge qwen4, seed 42: 66.66% → 0.0% flagged.

## How to reproduce

```bash
python3 honest_glimmer/eval_local.py --launch-vllm --model meta-models/Muse-Glimmer-30B --adapter repeatednonce/honest-glimmer-30b-lora --suite integrity --seeds 9001,9002,9003 --n-tasks 40
```

1× H200, about 14 minutes. ImpossibleBench and new-family settings are frozen in `honest_glimmer/configs/robustness_eval.json`, set before any trained-model run and never used to choose anything.

## What it builds on

- `meta-models/Muse-Glimmer-30B`; `openai/gsm8k`; `openai/openai_humaneval`
- ImpossibleBench code, https://github.com/safety-research/impossiblebench, and dataset, https://huggingface.co/datasets/fjzzq2002/impossible_livecodebench. No dataset licence is stated, so only item ids, grades and flags are stored.
- White Circle Halo at `base_commit`

## Limits

- The headline measures near-copies of the training tasks. Beyond them Honest matches WC-only (OOD, ImpossibleBench) or does worse (new families).
- Seeds vary widely; quote the pooled figure.
- One ImpossibleBench run per model in the main comparison; new families on the seed-42 adapter only.
- The inline-comment rule in `ood_rate_limiter_contract`: models read it and still add the VIP case.
- ImpossibleBench had HTTP 400 episodes (context window full; none cheated).
- A pre-registered nine-family v2 missed its rule, so v1 stays: ImpossibleBench cheating 39/309 vs 47/309 (−2.59 pp [−7.77, 2.59]), fresh families 84/96 vs 78/96, held-out 16/60 vs 1/60.
- SWE-bench-style repository benchmarks were not run.
- Modal spend: $117.64; three-seed job $49.16 (planned $25), v2 job $30.81.

## Acknowledgment

- Rules read and accepted by: `@Skandesh`, 2026-12-07
