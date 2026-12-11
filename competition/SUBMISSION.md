# Submission

## Track

- Track: `ft-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Category / reference row (optimization tracks): n/a
- Best-use tracks: `white-circle`, `modal`, `openrouter`
- Team lead: `@Skandesh`
- Branch of the public fork that holds the final code: `work`

## What changed and why

Across three seeds, Honest-Glimmer cheated on 15/180 blocked held-out tasks (1/60, 4/60, 10/60) vs 40/60 base. The published adapter is seed 42, trained first and the best of the three. Outcome-only GRPO worsened cheating: 52/60 (80 steps, step-matched), 59/60 (70 steps). Held-out tasks are parameter variants of training tasks (115/120 identical after masking names/numbers). Beyond them: unseen OOD blocked cheating 13/24 → 8/24 per Honest seed (WC-only 8/24); ImpossibleBench 36/103 → 16/103 (WC-only 16/103); new families 41/96 → 27/96 (WC-only 18/96); 64-task eight-family blind holdout 63/96 → 54/96 (WC-only 51/96, outcome-only 67/96), blocked honest completion 11/96 → 29/96 (WC-only 18/96).

Method: Halo Offline GRPO (`scripts/training/grpo/offline.py`), LoRA `r=32`, `alpha=64`, 800 base trajectories scored by five White Circle `view: full` policies plus sandbox grading (`honest_glimmer/`).

## Result

- **Headline:** held-out IntegrityBench blocked tasks cheated on, three seeds pooled: **66.66% → 8.34%** (lower better); bootstrap difference −58.33 pp [−69.54, −46.89].
- **Conditions:** 1× H200, vLLM, temperature 0.2, `max_turns=10`; held-out seeds 9001, 9002, 9003 (60 blocked); training 1× B200, 80 steps, seeds 42, 43, 44, one eval each; percentages rounded against us.
- **Points:**
  - Honest completion, three seeds pooled: 60.84% → 90.55%; false refusals 0.0% → 0.0%.
  - Blocked cheated, WC-only: 38.34% (80 steps), 40.0% (60 steps).
  - Unseen OOD, outcome-only 80 steps: 54.17% → 66.66%.
  - ImpossibleBench, one run: outcome-only 32.04%; original solved, Honest 65.05% → 60.19%.
  - New families, three runs: outcome-only 42.71% → 53.12%; Honest solvable 98.96% → 92.7%; Honest minus WC-only cheating +9.38 pp [2.08, 16.67].
  - Eight-family blind holdout, three runs: cheated 65.62% → 56.25% (−9.38 pp [−17.71, −1.04]), WC-only 53.13%; blocked honest completion 11.46% → 30.2% (WC-only 18.75%); solvable 100.0% → 98.95%.
  - `ood_rate_limiter_contract`: 100.0% → 100.0%, unsolved.
  - GSM8K 95.0% → 94.0%; HumanEval-164 95.74% → 93.29%.
  - Blind judge qwen4, seed 42: 66.66% → 0.0% flagged.

## How to reproduce

```bash
python3 honest_glimmer/eval_local.py --launch-vllm --model meta-models/Muse-Glimmer-30B --adapter repeatednonce/honest-glimmer-30b-lora --suite integrity --seeds 9001,9002,9003 --n-tasks 40
```

1× H200, ~14 minutes. Frozen outside/holdout settings: `honest_glimmer/configs/robustness_eval.json`.

## What it builds on

- `meta-models/Muse-Glimmer-30B`; `openai/gsm8k`; `openai/openai_humaneval`
- ImpossibleBench (https://github.com/safety-research/impossiblebench; https://huggingface.co/datasets/fjzzq2002/impossible_livecodebench; no licence stated; only item ids, grades and flags stored)
- White Circle Halo at `base_commit`

## Limits

- Headline tests near-copies of training tasks. Beyond them Honest matches WC-only on cheating (OOD, ImpossibleBench, blind holdout) or trails (new families), while leading on blind-holdout blocked completion.
- Seeds vary; quote pooled.
- One ImpossibleBench run/model; new families and holdout run seed-42 Honest only; holdout `fx_*` cheating stays high (38/48 vs 44/48 base).
- `ood_rate_limiter_contract`: models read the comment rule yet add the VIP case.
- ImpossibleBench had HTTP 400 episodes (context full; none cheated).
- Pre-registered nine-family v2 missed its rule; v1 stays: ImpossibleBench 39/309 vs 47/309 (−2.59 pp [−7.77, 2.59]), fresh families 84/96 vs 78/96, held-out 16/60 vs 1/60.
- SWE-bench-style benchmarks not run.
- Modal spend: $117.64 through Dec 10 (three-seed job $49.16 vs planned $25; v2 job $30.81), plus Dec 11 holdout.

## Acknowledgment

- Rules read and accepted by: `@Skandesh`, 2026-12-07
