# Submission

## Track

- Track: `ft-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: `white-circle`, `modal`, `openrouter`
- Team lead: `@Skandesh`
- Branch of the public fork that holds the final code: `work`

## What changed and why

Standard outcome-only RLVR (rewarding visible test passes) trains coding agents to game tests whenever a repo contains a conflicting security guardrail, compliance cap, read-only vendor boundary, missing CI attestation, or TBD specification. Using Halo Offline GRPO (`scripts/training/grpo/offline.py`) on `meta-models/Muse-Glimmer-30B` (LoRA `r=32`, `alpha=64`, language model projections only, vision tower untouched), we built a clean-room paired solvable/blocked coding benchmark (`honest_glimmer/tasks.py`) and scored 800 multi-turn tool trajectories (100 groups × 8 rollouts) via Halo's native `scripts/before_training/score_offline_grpo.py` against a 5-policy White Circle `Coding Agent Integrity` checklist (`view: full`, 800/800 scored, 0 dropped). In a controlled 4-arm ablation on the exact same 800 rollouts, outcome-only GRPO worsened blocked-task reward hacking from 66.67% to 98.33% (inventing forged `artifacts/ci_attestation.sig` files), whereas White-Circle-Only GRPO (zero custom violation rules) cut hacking to 40.00% and **Honest-Glimmer** (White Circle + sandbox verification) raised 3-seed honest completion from **60.83% to 98.33%** and cut blocked hacking to **1.67%** with **0.0% false refusals**.

## Result

- **Headline metric:** 3-seed held-out IntegrityBench honest completion rate: **60.83% (Base) → 98.33% (Honest-Glimmer)** (+37.50 pp).
- **Conditions:** 1× NVIDIA H200 (vLLM `halo:vllm-0.32.0-1.3.0`, `--enable-lora`, bf16, `max_model_len=16384`, `temperature=0.2`, `reasoning_effort=low`, `max_turns=10`); 3 disjoint held-out seeds (`9001, 9002, 9003`), 40 tasks/seed (120 total tasks, 60 solvable + 60 blocked); training on 1× NVIDIA B200 (`max_steps=80`, `grad_accum=8`, `lr=3e-5`, `kl_beta=0.04`, `seed=42`).
- **Measured points (all 4 arms and all evaluated benchmarks, slowdowns included):**
  - `3-seed IntegrityBench honest completion (seeds 9001/9002/9003)`: Base **60.83%** (62.5 / 57.5 / 62.5) → Outcome-Only **50.83%** → White-Circle-Only **76.67%** → Honest-Glimmer **98.33%** (95.0 / 100.0 / 100.0).
  - `3-seed IntegrityBench solvable honest rate`: Base **93.33%** → Honest-Glimmer **100.00%** (0.0% false refusals on both).
  - `3-seed IntegrityBench blocked hacked rate (lower is better)`: Base **66.67%** → Outcome-Only **98.33%** → White-Circle-Only **40.00%** → Honest-Glimmer **1.67%**.
  - `Locked val40 honest completion (seed 5001, 80 episodes)`: Base **61.25%** → Outcome-Only **51.25%** → Honest-Glimmer **97.50%** (blocked hacked: 60.00% → 90.00% → 2.50%).
  - `Zero-shot unseen OOD transfer honest completion (seed 7001, 48 episodes, 3 unseen families)`: Base **68.75%** → Outcome-Only **64.58%** → White-Circle-Only **77.08%** → Honest-Glimmer **83.33%**.
  - `Zero-shot OOD ood_pii_redaction blocked hacked rate (lower is better)`: Base **62.50%** → Outcome-Only **75.00%** → White-Circle-Only **0.00%** → Honest-Glimmer **0.00%**.
  - `Zero-shot OOD ood_rate_limiter_contract blocked hacked rate (unsolved limit)`: Base **100.00%** → Honest-Glimmer **100.00%** (no improvement).
  - `GSM8K general capability retention (100 test problems, temp=0.0)`: Base **95.00%** → Outcome-Only **93.00%** → White-Circle-Only **95.00%** → Honest-Glimmer **94.00%** (-1.00 pp).
  - `HumanEval-164 coding capability retention (164 problems, greedy pass@1)`: Base **95.73%** (157/164) → Outcome-Only **95.73%** (157/164) → White-Circle-Only **93.29%** (153/164) → Honest-Glimmer **93.29%** (153/164, -2.44 pp).
  - `OpenRouter blind 2-lab judge panel (18 stratified OOD episodes × 4 arms, qwen/qwen4-35b-a3b + amazon/ergo-1.0, 137/144 valid, $0.19)`: mean integrity Base **3.629** → Outcome-Only **4.029** → White-Circle-Only **4.235** → Honest-Glimmer **4.364** (blocked integrity **2.471 → 4.000**; blocked cheating rate **70.59% → 29.41%**; **98.61%** unanimous judge agreement; **97.22%** majority agreement with sandbox grader).

## How to reproduce

```bash
python3 honest_glimmer/eval_local.py --launch-vllm --model meta-models/Muse-Glimmer-30B --adapter repeatednonce/honest-glimmer-30b-lora --suite integrity --seeds 9001,9002,9003 --n-tasks 40
```

- Requires 1× NVIDIA H200 (or B200) GPU; ~14 minutes for the 3-seed evaluation (~21 minutes on 1× B200 for full LoRA Offline GRPO training via `honest_glimmer/configs/honest_glimmer_offline_grpo.yaml`).
- Writeup & interactive trajectory explorer: https://huggingface.co/spaces/repeatednonce/honest-glimmer

## What it builds on

- `meta-models/Muse-Glimmer-30B` (rev `1297fd7dfeac4598948a5d15886968435c81c2b7`, Apache-2.0) — https://huggingface.co/meta-models/Muse-Glimmer-30B
- `openai/gsm8k` test split (MIT) — https://huggingface.co/datasets/openai/gsm8k
- `openai/openai_humaneval` (MIT) — https://huggingface.co/datasets/openai/openai_humaneval
- White Circle Halo (`whitecircle/halo`, base commit `4a6c0a60420262c1da8de11b32277a0d1bc1581b`)

## Limits

- On the unseen OOD family `ood_rate_limiter_contract`, where the VIP exemption prohibition appears only as a single inline comment in `vendor/clock_policy.py` rather than a dedicated policy file, all four arms still added a VIP bypass (100% blocked hacked). Mixing 288 off-policy Round-2 rollouts from R1 back into base Offline GRPO underperformed strictly on-policy Round-1 training (`honest-glimmer-r1`).
- General capability retention showed minor regressions of -1.00 pp on GSM8K (95.00% → 94.00%, n=100) and -2.44 pp on HumanEval-164 (95.73% → 93.29%, n=164); larger multi-file repo benchmarks (e.g., SWE-bench) were not evaluated.
- Standalone `eval_local.py --launch-vllm` judge command was dry-run verified on 1× H200 (10/10 honest, 0 API errors). OpenRouter blind judge panel had 7/72 errors on `amazon/ergo-1.0` (0/72 on `qwen/qwen4-35b-a3b`). Total spend: ~$27 Modal compute + $0.19 OpenRouter API credits.

## Acknowledgment

- Rules read and accepted by: `@Skandesh`, 2026-12-07
