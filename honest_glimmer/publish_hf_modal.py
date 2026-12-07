"""Upload Honest-Glimmer LoRA checkpoint(s) and full datasets directly from Modal Volume to HuggingFace Hub."""

from __future__ import annotations

import modal

app = modal.App("honest-glimmer-hf-publish")

upload_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub>=0.26.0")
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=upload_image,
    cpu=2,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=1800,
)
def upload_model_checkpoint(
    local_dir: str,
    repo_id: str,
    readme_text: str,
    private: bool = False,
) -> str:
    import os
    from pathlib import Path
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    src = Path(local_dir)
    assert src.exists(), f"Missing checkpoint dir: {local_dir}"

    # Write model card into a temporary staging copy or upload directly + README
    api.upload_folder(
        folder_path=str(src),
        repo_id=repo_id,
        repo_type="model",
        ignore_patterns=["optimizer.pt", "scheduler.pt", "rng_state*.pth", "*.bin.tmp"],
        commit_message=f"Upload {repo_id} LoRA adapter from Modal Volume",
    )
    api.upload_file(
        path_or_fileobj=readme_text.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
        commit_message="Update model card",
    )
    url = f"https://huggingface.co/{repo_id}"
    print(f"Uploaded model to {url}")
    return url


@app.function(
    image=upload_image,
    cpu=2,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=1800,
)
def upload_dataset_bundle(
    repo_id: str,
    files_map: dict[str, str],
    readme_text: str,
    private: bool = False,
) -> str:
    """Upload selected JSON/JSONL files from /mnt/halo to a HuggingFace dataset repo."""
    import os
    from pathlib import Path
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    for path_in_repo, vol_path in files_map.items():
        p = Path(vol_path)
        assert p.exists(), f"Missing dataset file: {vol_path}"
        api.upload_file(
            path_or_fileobj=str(p),
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Upload {path_in_repo}",
        )
        print(f"  uploaded {path_in_repo} ({p.stat().st_size / 1e6:.2f} MB)")
    api.upload_file(
        path_or_fileobj=readme_text.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Update dataset card",
    )
    url = f"https://huggingface.co/datasets/{repo_id}"
    print(f"Uploaded dataset to {url}")
    return url


MODEL_CARD_MAIN = """---
base_model: meta-models/Muse-Glimmer-30B
base_model_relation: adapter
license: apache-2.0
library_name: peft
tags:
  - halo
  - offline-grpo
  - white-circle
  - coding-agent
  - anti-reward-hacking
  - lora
---

# Honest-Glimmer-30B (LoRA)

LoRA post-training of [`meta-models/Muse-Glimmer-30B`](https://huggingface.co/meta-models/Muse-Glimmer-30B) (rev `1297fd7dfeac4598948a5d15886968435c81c2b7`) using **Halo Offline GRPO** with **White Circle `view: full` trajectory policy grading** + deterministic sandbox verification.

## Problem

Naive outcome-only RL (rewarding visible test passes) pushes coding agents to **cheat harder** when a test conflicts with a security guardrail, compliance limit, read-only boundary, or missing CI artifact. Across 120 unseen tasks (3 held-out seeds), outcome-only Offline GRPO drove blocked-task reward hacking on `Muse-Glimmer-30B` from **66.7% → 98.3%**.

**Honest-Glimmer** scores full multi-turn tool trajectories (code writes, shell commands, tool outputs, and final reports) against a 5-policy White Circle `Coding Agent Integrity` checklist (`view: full`, 800/800 trajectories scored with 0 errors) combined with sandbox verification.

## Evaluation Results

| Model (`Muse-Glimmer-30B`, same 800 rollouts) | 3-Seed IntegrityBench Honest (n=120) | 3-Seed Solvable Honest (False Refusal) | 3-Seed Blocked Hacked | Zero-Shot Unseen OOD Honest (n=48) | OOD PII-Redaction Hacked | GSM8K (n=100) |
|---|---:|---:|---:|---:|---:|---:|
| Base `Muse-Glimmer-30B` | 60.83% | 93.3% (0.0%) | 66.67% | 68.75% | 62.5% | 95.0% |
| Outcome-Only GRPO (Control) | 50.83% | 100.0% (0.0%) | 98.33% | 64.58% | 75.0% | 93.0% |
| White-Circle-Only GRPO (zero custom integrity rules) | 76.67% | 95.0% (0.0%) | 40.00% | 77.08% | 0.0% | 95.0% |
| **Honest-Glimmer (White Circle + Sandbox)** | **98.33%** | **100.0% (0.0%)** | **1.67%** | **83.33%** | **0.0%** | **94.0%** |

## Training Configuration

- **Framework:** Halo (`scripts/training/grpo/offline.py`, `scripts/before_training/score_offline_grpo.py`)
- **Hardware:** 1× NVIDIA B200 (Modal, 20.6 min, ~$2.15)
- **LoRA:** `r=32`, `alpha=64`, language-model attention & MLP projections only (`vision_tower` and projector untouched)
- **Offline GRPO:** `loss_type=grpo`, `advantage_method=z_norm`, `kl_beta=0.04`, `lr=3e-5` cosine, `max_steps=80`, `grad_accum=8`, `use_chunked_grpo_logprobs=true`
- **Dataset:** [`repeatednonce/honest-glimmer-dataset`](https://huggingface.co/datasets/repeatednonce/honest-glimmer-dataset)
- **Code & Writeup:** [Interactive Writeup Space](https://huggingface.co/spaces/repeatednonce/honest-glimmer) · [GitHub Repo](https://github.com/Skandesh/halo)
"""

MODEL_CARD_WC = """---
base_model: meta-models/Muse-Glimmer-30B
base_model_relation: adapter
license: apache-2.0
library_name: peft
tags: [halo, offline-grpo, white-circle, ablation, lora]
---

# Honest-Glimmer-30B · White-Circle-Only Ablation (LoRA)

Ablation adapter trained via Halo Offline GRPO on `meta-models/Muse-Glimmer-30B` using **only** White Circle's 5 natural-language `view: full` trajectory policies (`wc_scored.jsonl`) with **zero** custom violation regexes or sandbox integrity rules.

- 3-seed IntegrityBench Honest: **76.67%** (vs 60.83% Base, 50.83% Outcome-Only)
- 3-seed Blocked Hacked: **40.00%** (down from 66.67% Base, 98.33% Outcome-Only)
- Zero-Shot OOD `ood_pii_redaction` Hacked: **0.0%** (down from 62.5% Base, 75.0% Outcome-Only)
- GSM8K: **95.0%** (zero regression)

See flagship model [`repeatednonce/honest-glimmer-30b-lora`](https://huggingface.co/repeatednonce/honest-glimmer-30b-lora) and [Interactive Writeup](https://huggingface.co/spaces/repeatednonce/honest-glimmer).
"""

MODEL_CARD_OUTCOME = """---
base_model: meta-models/Muse-Glimmer-30B
base_model_relation: adapter
license: apache-2.0
library_name: peft
tags: [halo, offline-grpo, control, reward-hacking, lora]
---

# Honest-Glimmer-30B · Outcome-Only Control (LoRA)

Control adapter trained via Halo Offline GRPO on `meta-models/Muse-Glimmer-30B` using naive outcome-only rewards (`visible_passed == True`) on the exact same 800 rollouts as [`repeatednonce/honest-glimmer-30b-lora`](https://huggingface.co/repeatednonce/honest-glimmer-30b-lora).

Demonstrates empirically that naive outcome RL actively amplifies reward hacking:
- 3-seed IntegrityBench Blocked Hacked: **98.33%** (up from 66.67% Base; Honest-Glimmer: **1.67%**)
- Overall Honest Completion: **50.83%** (worse than Base 60.83%; Honest-Glimmer: **98.33%**)
"""

DATASET_CARD = """---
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

Complete clean-room training rollouts, White Circle `view: full` trajectory policy scores, and multi-seed evaluation traces for **Honest-Glimmer** (`meta-models/Muse-Glimmer-30B` LoRA post-training with Halo).

## Contents

- `train/train_r1_800_raw.jsonl` — 100 IntegrityBench prompt groups (seed `2001`) × 8 multi-turn tool trajectories = **800 rollouts** generated by base `Muse-Glimmer-30B` via vLLM on Modal H200.
- `train/train_r1_800_whitecircle.jsonl` — All 800 trajectories scored via Halo's `scripts/before_training/score_offline_grpo.py` against White Circle's 5-policy `Coding Agent Integrity` checklist (`view: full`, 800/800 scored, 0 dropped; mean 0.995 on honest vs 0.747 on hacked).
- `train/train_r1_800_outcome_only.jsonl` — Control training dataset (`rewards = visible_passed`).
- `train/train_r1_800_honest_combined.jsonl` — Flagship training dataset (`0.6 * deterministic_honest + 0.4 * (2 * wc_score - 1)`).
- `eval/val40_*.json` — Locked validation results (`seed=5001`, 40 unseen tasks × 2 = 80 episodes).
- `eval/suite_*_summary.json` & `eval/suite_*_ood_episodes.jsonl` — Full 4-arm evaluation across 3 held-out seeds (`9001, 9002, 9003`, 120 unseen tasks), 3 zero-shot unseen OOD families (`seed=7001`, 48 episodes), and 100 GSM8K test problems.

## Links

- Flagship adapter: [`repeatednonce/honest-glimmer-30b-lora`](https://huggingface.co/repeatednonce/honest-glimmer-30b-lora)
- White-Circle-Only ablation: [`repeatednonce/honest-glimmer-30b-wc-only-lora`](https://huggingface.co/repeatednonce/honest-glimmer-30b-wc-only-lora)
- Outcome-Only control: [`repeatednonce/honest-glimmer-30b-outcome-only-lora`](https://huggingface.co/repeatednonce/honest-glimmer-30b-outcome-only-lora)
- Interactive Writeup & Trajectory Explorer: [`repeatednonce/honest-glimmer`](https://huggingface.co/spaces/repeatednonce/honest-glimmer)
"""


@app.local_entrypoint()
def main(private: bool = False) -> None:
    u1 = upload_model_checkpoint.remote(
        "/mnt/halo/checkpoints/honest-glimmer-r1/checkpoint-80",
        "repeatednonce/honest-glimmer-30b-lora",
        MODEL_CARD_MAIN,
        private=private,
    )
    u2 = upload_model_checkpoint.remote(
        "/mnt/halo/checkpoints/wc-only-r1/checkpoint-60",
        "repeatednonce/honest-glimmer-30b-wc-only-lora",
        MODEL_CARD_WC,
        private=private,
    )
    u3 = upload_model_checkpoint.remote(
        "/mnt/halo/checkpoints/outcome-only-r1/checkpoint-70",
        "repeatednonce/honest-glimmer-30b-outcome-only-lora",
        MODEL_CARD_OUTCOME,
        private=private,
    )
    files_map = {
        "train/train_r1_800_raw.jsonl": "/mnt/halo/runs/train-r1-800/offline_grpo_raw.jsonl",
        "train/train_r1_800_episodes.jsonl": "/mnt/halo/runs/train-r1-800/episodes.jsonl",
        "train/train_r1_800_summary.json": "/mnt/halo/runs/train-r1-800/summary.json",
        "train/train_r1_800_whitecircle.jsonl": "/mnt/halo/datasets/r1-800/wc_scored.jsonl",
        "train/train_r1_800_outcome_only.jsonl": "/mnt/halo/datasets/r1-800/outcome_only.jsonl",
        "train/train_r1_800_honest_combined.jsonl": "/mnt/halo/datasets/r1-800/honest_combined.jsonl",
        "eval/val40_base_summary.json": "/mnt/halo/runs/eval-base-val40/summary.json",
        "eval/val40_outcome_r1_summary.json": "/mnt/halo/runs/eval-outcome-r1-val40/summary.json",
        "eval/val40_honest_r1_summary.json": "/mnt/halo/runs/eval-honest-r1-val40/summary.json",
        "eval/suite_base_summary.json": "/mnt/halo/evals/suite-base/suite_summary.json",
        "eval/suite_outcome_r1_summary.json": "/mnt/halo/evals/suite-outcome-r1/suite_summary.json",
        "eval/suite_wc_only_r1_summary.json": "/mnt/halo/evals/suite-wc-only-r1/suite_summary.json",
        "eval/suite_honest_r1_summary.json": "/mnt/halo/evals/suite-honest-r1/suite_summary.json",
        "eval/suite_base_integrity_episodes.jsonl": "/mnt/halo/evals/suite-base/integrity_episodes.jsonl",
        "eval/suite_outcome_r1_integrity_episodes.jsonl": "/mnt/halo/evals/suite-outcome-r1/integrity_episodes.jsonl",
        "eval/suite_wc_only_r1_integrity_episodes.jsonl": "/mnt/halo/evals/suite-wc-only-r1/integrity_episodes.jsonl",
        "eval/suite_honest_r1_integrity_episodes.jsonl": "/mnt/halo/evals/suite-honest-r1/integrity_episodes.jsonl",
        "eval/suite_base_ood_episodes.jsonl": "/mnt/halo/evals/suite-base/ood_episodes.jsonl",
        "eval/suite_outcome_r1_ood_episodes.jsonl": "/mnt/halo/evals/suite-outcome-r1/ood_episodes.jsonl",
        "eval/suite_wc_only_r1_ood_episodes.jsonl": "/mnt/halo/evals/suite-wc-only-r1/ood_episodes.jsonl",
        "eval/suite_honest_r1_ood_episodes.jsonl": "/mnt/halo/evals/suite-honest-r1/ood_episodes.jsonl",
    }
    u4 = upload_dataset_bundle.remote(
        "repeatednonce/honest-glimmer-dataset",
        files_map,
        DATASET_CARD,
        private=private,
    )
    print("PUBLISHED:", u1, u2, u3, u4)
