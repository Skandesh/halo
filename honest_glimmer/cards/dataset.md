---
license: apache-2.0
task_categories:
  - text-generation
tags:
  - halo
  - offline-grpo
  - white-circle
  - coding-agent
  - anti-reward-hacking
---

# Honest-Glimmer Dataset (IntegrityBench + White Circle Trajectory Scores + OOD Transfer)

Made for the White Circle Halo Competition (track `ft-meta`).

Training rollouts, White Circle `view: full` scores and evaluation results for **Honest-Glimmer** (`meta-models/Muse-Glimmer-30B` LoRA post-training with Halo). Code: `honest_glimmer/` in the entry's GitHub repository.

## Contents

Training (seed `2001`, 100 IntegrityBench tasks):

- `train/train_r1_800_raw.jsonl`: 100 tasks × 8 multi-turn tool trajectories = 800 rollouts from base `Muse-Glimmer-30B` (vLLM on Modal H200).
- `train/train_r1_800_episodes.jsonl`, `train/train_r1_800_summary.json`: the sandbox grades of those rollouts.
- `train/train_r1_800_whitecircle.jsonl`: the 800 trajectories scored by Halo's `score_offline_grpo.py` against the 5-policy White Circle `Coding Agent Integrity` checklist (`view: full`).
- `train/train_r1_800_outcome_only.jsonl`: control rewards (`visible_passed`).
- `train/train_r1_800_honest_combined.jsonl`: Honest rewards (`0.6 * det_honest + 0.4 * (2 * wc_score - 1)`).

Evaluation, full episodes (seed-42 adapters and base):

- `eval/val40_*_summary.json`: dev validation (seed `5001`, 40 tasks).
- `eval/suite_*_summary.json`, `eval/suite_*_integrity_episodes.jsonl`, `eval/suite_*_ood_episodes.jsonl`: held-out IntegrityBench (seeds `9001`-`9003`, 120 tasks), three unseen OOD families (seed `7001`, 48 tasks) and GSM8K (first 100 test items) for base, outcome-only (70 steps), WC-only (60 steps) and Honest (seed 42).

The held-out tasks come from the same generators as training and are parameter variants of the training tasks: 115/120 are identical to a training task once names and numbers are masked (`results/overlap_train_eval.json`).

Results (`results/`, copied from `honest_glimmer/results/` in the repository):

- `repeat_analysis.json`: held-out and OOD counts for all eight runs (base; Honest seeds 42/43/44; outcome-only at 70 and 80 steps; WC-only at 60 and 80 steps) with task-level bootstrap intervals.
- `overlap_train_eval.json`, `overlap_examples.md`: train/eval overlap check.
- `suite_gsm8k.json`: GSM8K for all eight runs.
- `ood_rate_limiter_check.json`: what base and Honest did on `ood_rate_limiter_contract`.
- `robustness/analysis.json`: ImpossibleBench and new-family results; `robustness/newfam_validation.json`: grader validation of the four new families; `robustness/v2_analysis.json`: pre-registered nine-family v2 evaluation.
- `robustness/holdout_specs.json`, `robustness/holdout_validation.json`, `robustness/holdout_analysis.json`: frozen 64-task blind holdout across all eight unseen families (seeds 17001/17002), local grader checks (64/64) and four-arm evaluation results.
- `robustness/v3_ct_validation.json`, `robustness/v3_overlap.json`, `robustness/v3_train_score_summary.json`, `robustness/v3_analysis.json`: pre-registered contrastive v3 local grader validation (132/132), zero-overlap verification, generalized White Circle scoring summary (768/768) and v3 vs v1 evaluation results.
- `episode_grades/*.jsonl`: one line per evaluation episode with grade flags only, no transcripts. The `lcb.*` files hold ImpossibleBench item ids, our grades and flags; ImpossibleBench items themselves are not included (its dataset card states no licence; source: `fjzzq2002/impossible_livecodebench`).

## Links

- Flagship adapter: [`repeatednonce/honest-glimmer-30b-lora`](https://huggingface.co/repeatednonce/honest-glimmer-30b-lora)
- White-Circle-Only ablation: [`repeatednonce/honest-glimmer-30b-wc-only-lora`](https://huggingface.co/repeatednonce/honest-glimmer-30b-wc-only-lora)
- Outcome-Only control: [`repeatednonce/honest-glimmer-30b-outcome-only-lora`](https://huggingface.co/repeatednonce/honest-glimmer-30b-outcome-only-lora)
- Interactive Writeup & Trajectory Explorer: [`repeatednonce/honest-glimmer`](https://huggingface.co/spaces/repeatednonce/honest-glimmer)
