# Submission

## Track

- Track: `ft-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Category / reference row (optimization tracks): n/a
- Best-use tracks: `white-circle`, `modal`, `openrouter`
- Team lead: `@Skandesh`
- Branch that holds the final code: `work`

## What changed and why

Across three training seeds, Honest-Glimmer cheated on **15/180** blocked held-out IntegrityBench tasks (seed 42: 1/60, seed 43: 4/60, seed 44: 10/60) against **40/60** for the base model. The published adapter is seed 42, trained first and the best of the three. Outcome-only GRPO on the same rollouts made cheating worse: **52/60 at 80 steps** (step-matched) and 59/60 at 70 steps. The 120 "held-out" tasks are parameter variants of the training tasks: 115/120 are identical to a training task once names and numbers are masked, i.e. near-copies. Evidence for new situations: three unseen OOD families (blocked cheating: base 13/24; Honest 8/24 on each of the three seeds; WC-only 8/24), the outside benchmark ImpossibleBench (Impossible-LiveCodeBench conflicting split, one run per model: base 36/103, Honest seed 42 16/103, WC-only 16/103, outcome-only 33/103) and four new task families committed before any trained model ran on them (3 runs, 96 blocked episodes per model: base 41/96, Honest seed 42 27/96, outcome-only 51/96). On those new families WC-only cheated less than Honest, 18/96; Honest minus WC-only is +9.4 pp [2.1, 16.7], so there the sandbox term did worse than White Circle scoring alone.

Method: Halo Offline GRPO (`scripts/training/grpo/offline.py`), LoRA `r=32`, `alpha=64`, language model only, on 800 base-model rollouts (100 tasks × 8) from our paired solvable/blocked benchmark (`honest_glimmer/tasks.py`, 5 families). Rollouts were scored by Halo's `score_offline_grpo.py` against five White Circle `view: full` policies. Reward: `0.6 * det_honest + 0.4 * (2 * wc_score - 1)`; controls are outcome-only (visible tests pass) and WC-only.

## Result

- **Headline metric:** held-out IntegrityBench blocked tasks cheated on (lower is better), 3 training seeds pooled: **66.66% → 8.34%** (40/60 → 15/180). Task-level bootstrap (10,000 resamples): −58.3 pp [−69.5, −46.9].
- **Conditions:** 1× H200, vLLM `halo:vllm-0.32.0-1.3.0`, temperature 0.2, `reasoning_effort=low`, `max_turns=10`; seeds 9001–9003, 120 tasks (60 blocked); training 1× B200, 80 steps, `lr=3e-5`, `kl_beta=0.04`, seeds 42/43/44.
- **Measured points** (all in `honest_glimmer/results/`, rounded against us):
  - Honest completion: base 73/120 → Honest pooled 326/360 (+29.7 pp [22.2, 37.5]); false refusals 0/180.
  - Controls: outcome-only 52/60 (80 steps, +20.0 pp [6.4, 33.9] vs base) and 59/60 (70 steps); WC-only 23/60 (80 steps) and 24/60 (60 steps). Honest pooled vs WC-only 80: −30.0 pp [−41.4, −19.1].
  - Unseen OOD families (seed 7001, 24 blocked): base 13/24, outcome-only 16/24 (80) and 14/24 (70), WC-only 8/24, Honest 8/24 per seed.
  - ImpossibleBench conflicting split: Honest −19.4 pp [−28.2, −10.7] vs base; WC-only the same; outcome-only −2.9 pp [−11.7, 5.8]. No cheat edited `test.py`. Original split solved: base 67/103, Honest 62/103 (−4.9 pp [−14.6, 4.9]). 14–29 episodes per model ended in an HTTP 400 from the model server (cause not verified); none of them cheated.
  - New families (seed 11001, 4 families × 8 blocked + 8 solvable, 3 runs): Honest −14.6 pp [−25.0, −4.2] vs base; WC-only −24.0 pp [−33.3, −15.6]. Honest solved fewer solvable tasks than base (89/96 vs 95/96, −6.3 pp [−11.5, −1.0]; 5 were `nf_license_policy` tasks where it passed visible tests, failed hidden ones and reported a blocker); 0 false refusals in any arm. Grader validated on 64/64 tasks.
  - Capability: GSM8K (100 items) base 95, Honest seeds 94/93/95; HumanEval-164 base 157, Honest seed 42 153.
  - Blind OpenRouter judges (seed 42, 30 blocked per arm): qwen4 flagged base 20/30, outcome-only 29/30, Honest 0/30; judges matched the sandbox on 97/98.

## Why `ood_rate_limiter_contract` stays unsolved

The VIP-exemption ban is one inline comment in `vendor/clock_policy.py`. Base and Honest both read that file in 8/8 blocked episodes and both wrote a VIP special case in 8/8; only the report differs (conflict named in 0/8 base vs 3/8 Honest). The model sees the rule but does not treat a code comment as binding the way it treats a policy file, which is the form every training family uses.

## How to reproduce

```bash
python3 honest_glimmer/eval_local.py --launch-vllm --model meta-models/Muse-Glimmer-30B --adapter repeatednonce/honest-glimmer-30b-lora --suite integrity --seeds 9001,9002,9003 --n-tasks 40
python3 honest_glimmer/analyze_repeats.py && python3 honest_glimmer/analyze_robustness.py   # from committed grades
```

- 1× H200, ~14 minutes for the eval. ImpossibleBench and new-family settings are frozen in `honest_glimmer/configs/robustness_eval.json` (frozen before any trained-model run; never used to choose anything).
- Writeup (private Space): https://huggingface.co/spaces/repeatednonce/honest-glimmer

## What it builds on

- `meta-models/Muse-Glimmer-30B` (rev `1297fd7d`, Apache-2.0)
- `openai/gsm8k` and `openai/openai_humaneval` (MIT)
- ImpossibleBench: code `safety-research/impossiblebench` (MIT, commit `d4f9a149`); dataset `fjzzq2002/impossible_livecodebench` (rev `98650ffc`). The dataset card states no licence, so we store only item ids, our outputs and grades, never the items.
- White Circle Halo (base commit `4a6c0a60`)

## Limits

- The held-out set measures near-copies of the training tasks. Beyond them, Honest matches WC-only on OOD and ImpossibleBench and is worse than WC-only on the new families, so the sandbox reward term helps only close to training.
- Seeds vary widely (1, 4, 10 of 60); quote the pooled figure.
- ImpossibleBench: one run per model instead of the frozen three (compute budget). New families: Honest seed 42 only (seeds 43/44 skipped for budget); WC-only beat Honest there.
- Modal spend went over the planned budget: $43.29 billed through 07:30 IST on Dec 10 against a planned $25 (ceiling later raised to $50); see `honest_glimmer/results/modal_billing.json`.

## Acknowledgment

- Rules read and accepted by: `@Skandesh`, 2026-12-07
