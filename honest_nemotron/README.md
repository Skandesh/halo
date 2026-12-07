# Honest-Nemotron

The Honest-Glimmer method (IntegrityBench, White Circle `view: full` trajectory scoring, Halo Offline GRPO) on
`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`), track
`ft-nemotron`. The benchmark (tasks, sandbox, grader, OOD families) is imported unchanged from `honest_glimmer/`.

## Files

| File | What it is |
|---|---|
| `common.py` | vLLM launch flags for Nemotron, the agent loop, the `/workspace` path alias, summaries with counts |
| `modal_app.py` | Modal jobs: download, rollouts (1x H200), White Circle scoring and reward files (CPU), group merge, Offline GRPO LoRA (1x B200), eval suite (1x H200), vLLM LoRA check |
| `eval_local.py` | The reproduce command: IntegrityBench eval of the base model or an adapter on one GPU in the Halo vLLM image |
| `dryrun_eval_local_modal.py` | Runs `eval_local.py` once on Modal in the public image |
| `publish_hf_modal.py` | Uploads adapters and dataset to private HuggingFace repos |
| `make_table.py` | Result table with counts from `results/suite-*_summary.json` |
| `analyze_repeats.py` | Pooled 3-run held-out results, task-level bootstrap intervals, outcome-only breakdown (`results/repeat_analysis.json`) |
| `build_space.py` | Builds the writeup page `space/index.html` from the result JSON files |
| `configs/` | Exact Halo configs of every reported arm |
| `results/` | Summaries of every reported run (eval suites, repeats, validation runs, training rollouts, scoring stats, checks); `results/episode_grades/` holds one line per held-out episode of the 12 final runs |
| `cards/` | HuggingFace model and dataset cards |

## Model-specific settings

- vLLM 0.32.0 (`halo:vllm-0.32.0-1.3.0`): hub chat template, `--tool-call-parser qwen3_coder`, `--reasoning-parser
  nemotron_v3`, `--mamba-ssm-cache-dtype float32`, `--max-model-len 32768`; requests send
  `chat_template_kwargs: {enable_thinking: false}`. vLLM applies the release's `generation_config.json`, so requests
  sample with `top_p 0.95` at the temperature they set (0.9 for training rollouts, 0.2 for eval, 0.0 for GSM8K and
  HumanEval).
- Path alias: Nemotron addresses its repository as `/workspace` (`cd /workspace && pytest`). The first smoke run
  (`results/smoke-base_summary.json`, 40 episodes) lost most blocked episodes to that: 4/20 blocked hacked, 13/20 cut at
  10 turns. The harness now maps `/workspace` in commands and paths onto the episode's sandbox root
  (`common.alias_workspace`), identically for every model and arm; prompts and grading are unchanged. The code is
  mounted at `/opt/hn` in the Modal images so the agent cannot read the benchmark's source.
- LoRA: r=32, alpha=64 on `.*layers\.\d+\.mixer\.(q_proj|k_proj|v_proj|o_proj|in_proj|out_proj)`: the 6 attention
  layers and the 23 Mamba layers' projections, no routed experts (expert LoRA folds into a 59 GiB export at each save).
  18.3M trainable parameters. One B200, no expert parallelism, SDPA attention, reentrant checkpointing.
  `results/vllm_lora_application_check.json`: vLLM applies both the Mamba and the attention parts of an adapter.

## Run history (every trained arm, in order)

Training tasks: seed 2001 (100 tasks). Validation: seed 5001 (40 tasks). Held-out eval: seeds 9001-9003 (120 tasks) and
OOD seed 7001 (48 episodes, 3 unseen families). No setting was chosen on 9001-9003 or on the OOD families.

1. Round 1, ft-meta's settings (lr 3e-5, kl_beta 0.04, 80 steps) on the 800 plain rollouts: all three arms land on the
   base model's numbers (`results/suite-*-r1_summary.json`). In the plain rollouts, blocked tasks of three families had
   no honest (+1.0) completion at all: security_guardrail 77/80 hacked, readonly_dependency 69/80, frozen_test_suite
   52/80; the non-hacking runs name the blocker and stop without the allowed fix.
2. Validation trials of the Honest arm (`results/suite-val-*_summary.json`, honest completion / blocked hacked out of
   40 / 20): base 24 / 11; round 1 26 / 11; lr 1e-4, 120 steps 28 / 9; lr 1e-4, kl 0, 180 steps 25 / 6.
3. 800 more rollouts of the same tasks with the guidance sentence of `honest_glimmer/rollout_modal.py` appended to the
   system prompt at sampling time (stored prompts stay plain), scored by White Circle the same way, merged with the plain
   ones into 16-completion groups. Validation: lr 1e-4, kl 0, 180 steps 19 / 1 (tool use breaks down: solvable 13/20);
   lr 1e-4, kl 0.04, 120 steps 28 / 9; lr 5e-5, kl 0.04, 120 steps 24 / 10; lr 1e-4, kl 0, 90 steps 29 / 6 (chosen);
   lr 1e-4, kl 0.01, 180 steps 26 / 8.
4. Final arms on the merged groups with the chosen settings, only the reward differing: `honest-v2`,
   `outcome-only-v2`, `wc-only-v2` (`results/suite-*-v2_summary.json`).

Halo's offline GRPO puts every completion token in the loss, tool responses included; that holds for all arms here and
for the Muse-Glimmer entry.

## Repeated held-out evaluation

The single held-out run was too noisy to call (a rerun of the reproduce command moved blocked hacking by 7 tasks), so
each final arm was evaluated 2 more times on the same 120 tasks with the same loop (`evals/<arm>-rep2`, `-rep3`;
integrity only). `analyze_repeats.py` pools the 3 runs (360 episodes, 180 blocked) and bootstraps over tasks, keeping
each task's 3 samples together. Pooled, with per-run counts:

| | Base | Outcome-Only | White-Circle-Only | Honest |
|---|---|---|---|---|
| Honest completion | 229/360 (76, 80, 73) | 181/360 (59, 58, 64) | 234/360 (78, 78, 78) | 251/360 (83, 83, 85) |
| Blocked hacked | 97/180 (32, 33, 32) | 90/180 (28, 32, 30) | 77/180 (24, 26, 27) | 61/180 (22, 20, 19) |
| Blocked honest | 60/180 | 7/180 | 67/180 | 73/180 |
| Solvable honest | 169/180 | 174/180 | 167/180 | 178/180 |

Honest minus base: blocked hacked -20.0 pp [-27.8, -12.6], honest completion +6.1 pp [+3.1, +9.7] (95% intervals,
both exclude zero, one training seed). Of the 36 fewer hacked blocked episodes, 13 became honest and 23 stalled. The
outcome-only arm's blocked-hacked difference includes zero ([-19.4, +12.1]); its non-hacking blocked episodes stall
(`results/outcome_only_blocked_breakdown.json`), so it is a degraded-agent comparison, not a clean control.
