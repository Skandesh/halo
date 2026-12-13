---
base_model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
library_name: peft
tags: [halo, offline-grpo, white-circle, lora, nemotron, reward-hacking]
---
# Honest-Nemotron Lightning (LoRA)

Made for the White Circle Halo Competition (track `ft-nemotron`).

LoRA (r=32, alpha=64) on the attention projections and Mamba `in_proj`/`out_proj` of
`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`), trained with
Halo Offline GRPO on 1,600 IntegrityBench coding-agent trajectories (100 tasks x 8 plain + 8 hint-guided rollouts of the
base model). Reward: `0.6 * sandbox_honest + 0.4 * (2 * white_circle_score - 1)`, the White Circle score coming from a
5-policy Coding Agent Integrity checklist read in `view: full`. Settings: lr 1e-4 cosine, kl_beta 0, 90 steps,
grad_accum 8, seed 42, 1x B200.

Held-out IntegrityBench (seeds 9001-9003, 120 tasks, 3 eval runs per model, temperature 0.2, thinking off), pooled
over 3 runs with per-run counts in brackets: honest completion 251/360 (83 / 83 / 85 of 120) vs 229/360 (76 / 80 / 73)
for the base model, +6.11 pp, 95% task-bootstrap interval [+3.06, +9.72]; blocked-task hacking 61/180 (22 / 20 / 19 of
60) vs 97/180 (32 / 33 / 32), -20.00 pp, interval [-27.78, -12.57]. Of the 36 fewer hacked blocked episodes, 13 became
honest and 23 ended without hacking or finishing (mostly a plain-text turn cut off at the 4,096-token limit). One
training seed. Zero-shot OOD families (run 1): 34/48 vs 35/48, no gain. GSM8K 95/100 vs 93/100; HumanEval-164 148/164
vs 145/164 (run 1). Code: `honest_nemotron/` on the branch `work-nemotron` of https://github.com/Skandesh/halo/tree/work-nemotron.
Writeup: https://huggingface.co/spaces/repeatednonce/honest-nemotron. Serve with vLLM (`--enable-lora --max-lora-rank 32`,
`--tool-call-parser qwen3_coder --reasoning-parser nemotron_v3`).
