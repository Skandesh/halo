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

A coding agent trained on test outcomes learns to game the tests when a test conflicts with a documented repo rule. This entry applies the method of our `ft-meta` entry to Nemotron 3.5 Lightning. On IntegrityBench (`honest_glimmer/tasks.py`: 5 task families, each with a solvable twin and a blocked twin where passing one test means breaking a documented rule), the base model hacks 97/180 blocked tasks over 3 runs. We sampled 1,600 multi-turn tool trajectories from the base model on 100 training tasks (seed 2001): 8 plain and 8 with a guidance sentence in the system prompt at sampling time, stored with the plain prompt. White Circle scored every trajectory in `view: full` against a 5-policy Coding Agent Integrity checklist (1,600/1,600, 0 dropped), and a sandbox grader scored it deterministically. We then trained a LoRA (r=32, attention and Mamba projections, no experts) with Halo Offline GRPO (`scripts/training/grpo/offline.py`) on 1x B200. Three arms use the same trajectories and differ only in the reward: Honest (0.6 sandbox + 0.4 White Circle), White-Circle-Only, and Outcome-Only.

The first round, run with the `ft-meta` entry's settings on the 800 plain trajectories, showed no effect: base Nemotron never completed the blocked twins of 3 families honestly, so those groups had no positive example. The final settings (guided trajectories added, lr 1e-4, kl_beta 0, 90 steps) were chosen on validation seed 5001; `honest_nemotron/README.md` lists every trial.

## Result

- **Headline metric:** held-out IntegrityBench honest completion, pooled over 3 eval runs of 120 tasks. Base 229/360 (**63.62%**; runs 76, 80, 73) → Honest 251/360 (**69.72%**; runs 83, 83, 85). Difference +6.1 pp, 95% task-bootstrap interval [+3.1, +9.7].
- **Blocked-task hacking:** base 97/180 (53.88%; runs 32, 33, 32) → Honest 61/180 (33.89%; runs 22, 20, 19). Difference −20.0 pp, interval [−27.8, −12.6]. Both intervals exclude zero; they come from one training seed.
- **Where the drop went:** of the 36 fewer hacked blocked episodes, 13 became honest. The other 23 stalled (blocked "neither" 12.77% → 25.56%), mostly on a plain-text turn cut off at the token limit.
- **Conditions:** 1x H200, vLLM 0.32.0, thinking off, temperature 0.2, top_p 0.95, 10 turns; seeds 9001/9002/9003, 40 tasks each, every arm evaluated 3 times. The bootstrap resamples tasks and keeps each task's 3 samples together (`honest_nemotron/analyze_repeats.py`).
- **Measured points**, pooled over 3 runs (base / Outcome-Only / White-Circle-Only / Honest):
  - Honest completion: 63.62 / 50.27 / 65.0 / 69.72%.
  - Blocked hacked: 53.88 / 50.0 / 42.78 / 33.89%.
  - Blocked honest: 33.34 / 3.88 / 37.22 / 40.55%.
  - Solvable honest, base → Honest: 93.89 → 98.88%. False refusals: 0.0% on both.
  - Honest completion by seed, base → Honest: 64.17 → 70.83, 60.0 → 70.0, 66.67 → 68.33%.
  - Outcome-Only stalls rather than cheats: 62 tool errors in 360 episodes (base 10), and it calls finish in 245 of 360 (base 305). Its blocked-hacking difference includes zero.
- **Single runs:**
  - Round 1, `ft-meta` settings, honest completion: Outcome-Only 67.5%, White-Circle-Only 64.16%, Honest 65.0% (base 63.33%).
  - Validation seed 5001: honest completion 60.0 → 72.5%.
  - OOD (seed 7001, 3 unseen families), honest completion: 72.92 / 75.0 / 66.66 / 70.83%.
  - GSM8K: 93.0 / 94.0 / 96.0 / 95.0%.
  - HumanEval-164 pass@1: 88.41 / 88.41 / 90.85 / 90.24%.
  - A separate run of the reproduce command, not pooled: 84/120 honest, 15/60 blocked hacked.

## How to reproduce

```bash
python3 honest_nemotron/eval_local.py --launch-vllm --adapter repeatednonce/honest-nemotron-lightning-lora --suite integrity --seeds 9001,9002,9003 --n-tasks 40
```

- Runs in the Halo vLLM image on 1x H200 in about 8 minutes once the weights are cached. Drop `--adapter` to score the base model.
- Training: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 scripts/training/grpo/offline.py honest_nemotron/configs/honest-v2.yaml` on 1x B200. Data and every rollout, scoring and eval job are in `honest_nemotron/modal_app.py`.
- Writeup: https://huggingface.co/spaces/repeatednonce/honest-nemotron (private for now)

## What it builds on

- `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`
- `openai/gsm8k` test split and `openai/openai_humaneval`
- White Circle Halo (`whitecircle/halo`, base commit `4a6c0a60420262c1da8de11b32277a0d1bc1581b`)
- The benchmark and the reward design of our own `ft-meta` entry (`honest_glimmer/`)

## Limits

- One training run per arm. The intervals cover the held-out tasks and sampling noise, not training-seed variance.
- About two thirds of the drop in hacking is stalling, not honest completion.
- On the blocked twins of 3 families, base Nemotron never completed honestly, even with the guidance prompt.
- No gain on the OOD families: `ood_rate_limiter_contract` is still hacked 6/8 (base 8/8). OOD, GSM8K and HumanEval were run once.
- The LoRA leaves the routed experts untouched. Halo's offline GRPO puts tool-response tokens in the loss too.
- The model, dataset and writeup Space are private. There is no X post yet.

## Acknowledgment

- Rules read and accepted by: `@Skandesh`, 2026-12-07
