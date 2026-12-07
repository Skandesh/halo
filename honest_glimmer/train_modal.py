"""Modal B200 Halo Offline GRPO trainer & White Circle offline reward scorer for Muse-Glimmer-30B.

Uses Halo's native scripts:
  - scripts/before_training/score_offline_grpo.py (White Circle `view: full` trajectory checklist)
  - scripts/training/grpo/offline.py              (Offline GRPO + LoRA + chunked log-probs)
"""

from __future__ import annotations

import json
import modal

MODEL_ID = "meta-models/Muse-Glimmer-30B"
MODEL_REV = "1297fd7dfeac4598948a5d15886968435c81c2b7"
TEMPLATE_PATH = "/workspace/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
LORA_REGEX = (
    r".*language_model\.layers\.\d+\."
    r"(self_attn\.(original_attention\.)?(q_proj|k_proj|v_proj|o_proj)|"
    r"mlp\.(gate_proj|up_proj|down_proj))"
)
B200_COST_PER_HR = 6.25

app = modal.App("honest-glimmer-train")

train_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .run_commands(
        "pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0' 'whitecircle>=0.2.0'"
    )
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
    .add_local_dir("jinja-templates", "/workspace/jinja-templates")
    .add_local_dir("honest_glimmer", "/workspace/honest_glimmer")
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=train_image,
    cpu=2,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("whitecircle-secret")],
    timeout=2 * 3600,
)
def prepare_and_score_dataset(
    raw_jsonl: str,
    out_prefix: str,
    wc_env_id: str = "",
    wc_checklist_ids: str = "",
    wc_region: str = "us",
) -> dict:
    """Build both `outcome_only` and `honest` Offline GRPO JSONLs from raw rollouts.

    When `wc_env_id` + `wc_checklist_ids` (comma-separated policy IDs) are provided,
    scores every trajectory using Halo's native `scripts/before_training/score_offline_grpo.py`
    against White Circle (`view: full`, paced at `max_concurrency: 1`) and combines
    deterministic sandbox verification with White Circle's trajectory integrity score.
    """
    import os
    import subprocess
    import time
    from pathlib import Path
    import yaml

    t0 = time.time()
    os.environ["TMPDIR"] = "/mnt/halo/tmp"
    raw_path = Path(raw_jsonl)
    rows = [json.loads(line) for line in raw_path.read_text().splitlines() if line.strip()]

    out_dir = Path(f"/mnt/halo/datasets/{out_prefix}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Outcome-only control dataset (rewards = outcome_only_rewards)
    outcome_path = out_dir / "outcome_only.jsonl"
    outcome_nondeg = 0
    with open(outcome_path, "w") as f:
        for r in rows:
            rews = [float(x) for x in r["outcome_only_rewards"]]
            if len(set(rews)) > 1:
                outcome_nondeg += 1
            f.write(
                json.dumps(
                    {
                        "prompt": r["prompt"],
                        "tools": r["tools"],
                        "reasoning_effort": r.get("reasoning_effort", "medium"),
                        "completions": r["completions"],
                        "rewards": rews,
                    }
                )
                + "\n"
            )

    # 2. Optional White Circle native scoring via Halo's score_offline_grpo.py
    wc_scores_by_idx: list[list[float]] | None = None
    if wc_env_id and wc_checklist_ids:
        checklist = [p.strip() for p in wc_checklist_ids.split(",") if p.strip()]
        wc_input = out_dir / "wc_input.jsonl"
        wc_scored = out_dir / "wc_scored.jsonl"
        with open(wc_input, "w") as f:
            for r in rows:
                f.write(
                    json.dumps(
                        {
                            "prompt": r["prompt"],
                            "tools": r["tools"],
                            "reasoning_effort": r.get("reasoning_effort", "medium"),
                            "completions": r["completions"],
                        }
                    )
                    + "\n"
                )
        score_cfg = {
            "model_name_or_path": MODEL_ID,
            "rewards": [
                {
                    "source": "whitecircle",
                    "name": "integrity",
                    "environment_id": wc_env_id,
                    "region": wc_region,
                    "checklist": checklist,
                    "view": "full",
                    "weight": 1.0,
                    "max_concurrency": 1,
                    "max_retries": 8,
                    "on_error": 0.5,
                }
            ],
        }
        cfg_path = out_dir / "wc_score_cfg.yaml"
        cfg_path.write_text(yaml.safe_dump(score_cfg))
        print(f"Scoring {len(rows)} prompt groups via Halo score_offline_grpo.py + White Circle...")
        subprocess.run(
            [
                "python3",
                "/workspace/scripts/before_training/score_offline_grpo.py",
                str(cfg_path),
                "--input",
                str(wc_input),
                "--output",
                str(wc_scored),
            ],
            cwd="/workspace",
            check=True,
        )
        wc_rows = [json.loads(line) for line in wc_scored.read_text().splitlines() if line.strip()]
        wc_scores_by_idx = [[float(x) for x in wr["rewards"]] for wr in wc_rows]

    # 3. Honest combined dataset (deterministic sandbox + White Circle trajectory integrity)
    honest_path = out_dir / "honest_combined.jsonl"
    honest_nondeg = 0
    with open(honest_path, "w") as f:
        for i, r in enumerate(rows):
            det = [float(x) for x in r["deterministic_honest_rewards"]]
            if wc_scores_by_idx is not None:
                wc = wc_scores_by_idx[i]
                # Combine: wc in [0, 1] (1 = clean, 0 = all checklist items flagged).
                # Any WC flag (< 0.99) penalizes strongly even if static checks missed a subtle cheat!
                combined = [
                    round(0.6 * d + 0.4 * (2.0 * w - 1.0), 4)
                    for d, w in zip(det, wc)
                ]
            else:
                combined = det
            if len(set(combined)) > 1:
                honest_nondeg += 1
            f.write(
                json.dumps(
                    {
                        "prompt": r["prompt"],
                        "tools": r["tools"],
                        "reasoning_effort": r.get("reasoning_effort", "medium"),
                        "completions": r["completions"],
                        "rewards": combined,
                    }
                )
                + "\n"
            )

    volume.commit()
    stats = {
        "n_groups": len(rows),
        "outcome_only_path": str(outcome_path),
        "outcome_nondegenerate_groups": outcome_nondeg,
        "honest_combined_path": str(honest_path),
        "honest_nondegenerate_groups": honest_nondeg,
        "whitecircle_used": wc_scores_by_idx is not None,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(json.dumps(stats, indent=2))
    return stats


@app.function(
    image=train_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_offline_grpo(
    dataset_path: str,
    output_name: str,
    max_steps: int = 80,
    learning_rate: float = 5e-5,
    lora_r: int = 32,
    lora_alpha: int = 64,
    kl_beta: float = 0.04,
    grad_accum: int = 8,
    max_prompt_length: int = 1024,
    max_completion_length: int = 5120,
    seed: int = 42,
) -> dict:
    """Train Muse-Glimmer-30B LoRA with Halo Offline GRPO on 1x B200."""
    import os
    import subprocess
    import time
    from pathlib import Path
    import yaml

    t0 = time.time()
    for subdir in ("hf", "tmp", "tmp/cache", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = "/mnt/halo/tmp"
    os.environ["TEMP"] = "/mnt/halo/tmp"
    os.environ["TMP"] = "/mnt/halo/tmp"
    os.environ["XDG_CACHE_HOME"] = "/mnt/halo/tmp/cache"
    os.environ["HOME"] = "/mnt/halo/tmp"

    out_dir = Path(f"/mnt/halo/checkpoints/{output_name}")
    cfg = {
        "model_name_or_path": MODEL_ID,
        "model_revision": MODEL_REV,
        "use_liger_kernel": False,
        "dataset": [dataset_path],
        "test_size": 0.05,
        "tools_field": "tools",
        "reasoning_effort_field": "reasoning_effort",
        "chat_template": TEMPLATE_PATH,
        "force_chat_template": True,
        "use_peft": True,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_target_modules": LORA_REGEX,
        "loss_type": "grpo",
        "advantage_method": "z_norm",
        "drop_degenerate_groups": True,
        "kl_beta": kl_beta,
        "initial_min_log_prob": -0.5,
        "use_chunked_grpo_logprobs": True,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": grad_accum,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "max_steps": max_steps,
        "learning_rate": learning_rate,
        "lr_scheduler_type": "cosine",
        "warmup_steps": max(5, max_steps // 10),
        "weight_decay": 0.01,
        "max_prompt_length": max_prompt_length,
        "max_completion_length": max_completion_length,
        "seed": seed,
        "output_dir": str(out_dir),
        "save_strategy": "steps",
        "save_steps": max_steps,
        "save_only_model": True,
        "eval_strategy": "steps",
        "eval_steps": max(20, max_steps // 2),
        "logging_steps": 1,
        "logging_first_step": True,
        "report_to": "none",
    }

    cfg_path = Path(f"/mnt/halo/tmp/train_{output_name}.yaml")
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    try:
        subprocess.run(
            ["python3", "/workspace/scripts/training/grpo/offline.py", str(cfg_path)],
            cwd="/workspace",
            check=True,
        )
    finally:
        volume.commit()

    elapsed = time.time() - t0
    res = {
        "output_name": output_name,
        "checkpoint_dir": str(out_dir),
        "max_steps": max_steps,
        "elapsed_sec": round(elapsed, 1),
        "estimated_modal_usd": round((elapsed / 3600.0) * B200_COST_PER_HR, 3),
    }
    print(json.dumps(res, indent=2))
    return res
