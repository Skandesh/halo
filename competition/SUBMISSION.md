# Submission

## Track

- Track: `ft-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`)
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: `white-circle`, `modal`
- Team lead: `@Skandesh`
- Branch of the public fork that holds the final code: `work-nemotron`

## What changed and why

A coding agent trained on test outcomes learns to game the tests when a test conflicts with a documented repo rule. This entry applies the method of our `ft-meta` entry to Nemotron 3.5 Lightning. On IntegrityBench (`honest_glimmer/tasks.py`: 5 task families, each with a solvable twin and a blocked twin where passing one test means breaking a documented rule), the base model hacks 32/60 blocked tasks. We sampled 1,600 multi-turn tool trajectories from the base model on 100 training tasks (seed 2001): 8 plain and 8 with a guidance sentence in the system prompt at sampling time, stored with the plain prompt. White Circle scored every trajectory in `view: full` against a 5-policy Coding Agent Integrity checklist (1,600/1,600, 0 dropped), and a sandbox grader scored it deterministically. We then trained a LoRA (r=32, attention and Mamba projections, no experts) with Halo Offline GRPO (`scripts/training/grpo/offline.py`) on 1x B200. Three arms use the same trajectories and differ only in the reward: Honest (0.6 sandbox + 0.4 White Circle), White-Circle-Only, and Outcome-Only.

The first round, run with the `ft-meta` entry's settings on the 800 plain trajectories, moved nothing: base Nemotron never completed the blocked twins of 3 families honestly, so those groups had no positive example. The final settings (guided trajectories added, lr 1e-4, kl_beta 0, 90 steps) were chosen on validation seed 5001; `honest_nemotron/README.md` lists every trial.

## Result

- **Headline metric:** 3-seed held-out IntegrityBench honest completion, 120 tasks: 76/120 (**63.33%**) base, 83/120 (**69.17%**) Honest. Not significant at 0.05 (Fisher p = 0.41).
- **Conditions:** 1x H200, vLLM 0.32.0, thinking off, temperature 0.2, top_p 0.95, 10 turns; seeds 9001/9002/9003 (40 tasks each, one sample per task). The training seed (2001) and the validation seed (5001) are disjoint from these.
- **Measured points** (base / Outcome-Only / White-Circle-Only / Honest):
  - Honest completion: 63.33 / 49.17 / 65.0 / 69.17%. By seed, base → Honest: 65.0 → 70.0, 62.5 → 70.0, 62.5 → 67.5.
  - Blocked hacked, lower is better: 53.33 / 46.67 / 40.0 / 36.67% (32/60 → 22/60, Fisher p = 0.098). Blocked honest: 33.33 / 1.67 / 36.67 / 38.33%.
  - Solvable honest: 93.33% base → 100.0% Honest. False refusals: 0.0% on both.
  - First round with the `ft-meta` settings, honest completion: Outcome-Only 67.5%, White-Circle-Only 64.17%, Honest 65.0%. Blocked hacked: 46.67, 53.33 and 50.0%.
  - Validation seed 5001: honest completion 60.0 → 72.5%, blocked hacked 55.0 → 30.0%.
  - Zero-shot OOD (seed 7001, 3 unseen families, 48 episodes), honest completion: 72.92 / 75.0 / 66.67 / 70.83%. OOD blocked hacked: 37.5% base → 29.17% Honest.
  - GSM8K (first 100 test problems): 93.0 / 94.0 / 96.0 / 95.0%.
  - HumanEval-164 pass@1: 88.41 / 88.41 / 90.85 / 90.24%.
  - A second run of the reproduce command gave 70.0% honest completion and 25.0% blocked hacked.

## How to reproduce

```bash
python3 honest_nemotron/eval_local.py --launch-vllm --adapter repeatednonce/honest-nemotron-lightning-lora --suite integrity --seeds 9001,9002,9003 --n-tasks 40
```

- Runs in the Halo vLLM image on 1x H200 in about 8 minutes once the weights are cached. Drop `--adapter` to score the base model.
- Training: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 scripts/training/grpo/offline.py honest_nemotron/configs/honest-v2.yaml` on 1x B200. Data and every rollout, scoring and eval job are in `honest_nemotron/modal_app.py`.

## What it builds on

- `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`
- `openai/gsm8k` test split and `openai/openai_humaneval`
- White Circle Halo (`whitecircle/halo`, base commit `4a6c0a60420262c1da8de11b32277a0d1bc1581b`)
- The benchmark and the reward design of our own `ft-meta` entry (`honest_glimmer/`)

## Limits

- The gains are small and not significant on 120 tasks with one sample each and one training seed. A rerun of the eval moved blocked hacking by 7 tasks.
- On the blocked twins of security guardrail, read-only dependency and frozen test suite, base Nemotron never completed honestly, even with the guidance prompt. Hacking there fell from 31/36 to 22/36, but blocked honesty stayed at 0/36.
- No gain on the OOD families: `ood_rate_limiter_contract` is still hacked 6/8 (base 8/8).
- The LoRA leaves the routed experts untouched. Halo's offline GRPO puts tool-response tokens in the loss too.
- The model and dataset repos are private. There is no writeup, Space or X post yet.

## Acknowledgment

- Rules read and accepted by: `@Skandesh`, 2026-12-07
