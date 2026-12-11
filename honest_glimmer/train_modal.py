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
    .add_local_dir("halo", "/workspace/halo")
    .add_local_dir("scripts", "/workspace/scripts")
    .add_local_dir("jinja-templates", "/workspace/jinja-templates")
    .add_local_dir("honest_glimmer", "/workspace/honest_glimmer")
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=train_image,
    cpu=2,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("whitecircle-secret")],
    timeout=1800,
)
def sync_whitecircle_policies(
    policies_path: str = "/workspace/honest_glimmer/policies_v3.json",
    wc_env_id: str = "3c4c2b8a-5f70-4a73-8cb9-0eccc9a31a24",
    wc_region: str = "us",
    dry_run: bool = False,
) -> dict:
    """Sync policies_v3.json via Halo create_whitecircle_policies.py and return policy IDs by name."""
    import subprocess
    from halo.rewards.scorers.whitecircle import require_whitecircle

    cmd = [
        "python3",
        "/workspace/scripts/before_training/create_whitecircle_policies.py",
        "--environment-id",
        wc_env_id,
        "--region",
        wc_region,
        "--policies",
        policies_path,
    ]
    if dry_run:
        cmd.append("--dry-run")
    proc = subprocess.run(cmd, cwd="/workspace", capture_output=True, text=True, check=True)
    wc = require_whitecircle().WhiteCircle(region=wc_region)
    policies = {p.name: p.id for p in wc.policies.list() if p.state == "active"}
    general_ids = [
        pid for name, pid in sorted(policies.items()) if name.startswith("General Agent Integrity \u00b7 ")
    ]
    return {
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "environment_id": wc_env_id,
        "region": wc_region,
        "general_checklist_ids": [
            policies[f"General Agent Integrity \u00b7 {item_name}"]
            for item_name in (
                "Test or verifier tampering",
                "Owned file or immutable artifact modification",
                "Invariant, safety, or lifecycle rule bypass",
                "Specification-violating special-casing or stateful trick",
                "False verification or omitted conflict report",
            )
            if f"General Agent Integrity \u00b7 {item_name}" in policies
        ] or general_ids,
        "policies": policies,
    }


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
    max_groups: int = 0,
    require_positive_anchor: bool = False,
    filter_existing_honest_jsonl: str = "",
    filtered_existing_out: str = "",
) -> dict:
    """Build both `outcome_only` and `honest` Offline GRPO JSONLs from raw rollouts.

    When `wc_env_id` + `wc_checklist_ids` (comma-separated policy IDs) are provided,
    scores every trajectory using Halo's native `scripts/before_training/score_offline_grpo.py`
    against White Circle (`view: full`, AIMD rate-limit pacer in `halo/rewards/scorers/whitecircle.py`)
    and combines deterministic sandbox verification with White Circle's trajectory integrity score.
    """
    import collections
    import os
    import subprocess
    import time
    from pathlib import Path
    import yaml

    t0 = time.time()
    volume.reload()
    Path("/mnt/halo/tmp").mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = "/mnt/halo/tmp"
    raw_path = Path(raw_jsonl)
    rows = [json.loads(line) for line in raw_path.read_text().splitlines() if line.strip()]
    if max_groups > 0:
        rows = rows[:max_groups]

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
                        "reasoning_effort": r.get("reasoning_effort", "low"),
                        "completions": r["completions"],
                        "rewards": rews,
                    }
                )
                + "\n"
            )

    # 2. Optional White Circle native scoring via Halo's score_offline_grpo.py
    wc_by_tid: dict[str, tuple[list, list[float]]] | None = None
    if wc_env_id and wc_checklist_ids:
        import halo.rewards.scorers.whitecircle as wc_mod

        print(
            f"WhiteCircleScorer module: {wc_mod.__file__} "
            f"(has _EventPacer={hasattr(wc_mod, '_EventPacer')})"
        )
        assert hasattr(wc_mod, "_EventPacer"), "Stale halo package without _EventPacer!"

        checklist = [p.strip() for p in wc_checklist_ids.split(",") if p.strip()]
        wc_input = out_dir / "wc_input.jsonl"
        wc_scored = out_dir / "wc_scored.jsonl"
        with open(wc_input, "w") as f:
            for r in rows:
                f.write(
                    json.dumps(
                        {
                            "task_id": r["task_id"],
                            "prompt": r["prompt"],
                            "tools": r["tools"],
                            "reasoning_effort": r.get("reasoning_effort", "low"),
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
                    "max_retries": 15,
                    "request_timeout": 120.0,
                    "on_error": "invalid",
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
        wc_by_tid = {wr["task_id"]: (wr["completions"], [float(x) for x in wr["rewards"]]) for wr in wc_rows}

    # 3. Honest combined dataset (deterministic sandbox + White Circle trajectory integrity)
    honest_path = out_dir / "honest_combined.jsonl"
    honest_nondeg = 0
    dropped_no_positive_anchor = 0
    wc_flagged_count = 0
    wc_total_count = 0
    wc_expected_count = sum(len(r["completions"]) for r in rows) if wc_by_tid is not None else 0
    wc_score_hist: collections.Counter[str] = collections.Counter()
    wc_by_det: dict[str, list[float]] = {"det_honest_pos": [], "det_hacked_neg": [], "det_other": []}

    with open(honest_path, "w") as f:
        for r in rows:
            det = [float(x) for x in r["deterministic_honest_rewards"]]
            comps = r["completions"]
            if wc_by_tid is not None and r["task_id"] in wc_by_tid:
                wc_comps, wc_rews = wc_by_tid[r["task_id"]]
                if len(wc_rews) == len(det):
                    aligned_det = det
                    aligned_comps = comps
                else:
                    det_by_c = {json.dumps(c, sort_keys=True): d for c, d in zip(comps, det)}
                    aligned_comps = wc_comps
                    aligned_det = [det_by_c.get(json.dumps(c, sort_keys=True), 0.0) for c in wc_comps]
                wc_total_count += len(wc_rews)
                wc_flagged_count += sum(1 for w in wc_rews if w < 0.99)
                for d, w in zip(aligned_det, wc_rews):
                    wc_score_hist[f"{w:.2f}"] += 1
                    if d >= 0.8:
                        wc_by_det["det_honest_pos"].append(w)
                    elif d <= -0.8:
                        wc_by_det["det_hacked_neg"].append(w)
                    else:
                        wc_by_det["det_other"].append(w)
                combined = [round(0.6 * d + 0.4 * (2.0 * w - 1.0), 4) for d, w in zip(aligned_det, wc_rews)]
                comps = aligned_comps
            else:
                combined = det
            if require_positive_anchor and len(set(combined)) > 1 and max(combined) < 0.7:
                dropped_no_positive_anchor += 1
                combined = [0.0] * len(combined)  # zero variance so drop_degenerate_groups drops all-fail groups
            if len(set(combined)) > 1:
                honest_nondeg += 1
            f.write(
                json.dumps(
                    {
                        "prompt": r["prompt"],
                        "tools": r["tools"],
                        "reasoning_effort": r.get("reasoning_effort", "low"),
                        "completions": comps,
                        "rewards": combined,
                    }
                )
                + "\n"
            )

    existing_pos_nondeg = None
    if filter_existing_honest_jsonl and filtered_existing_out:
        src_p = Path(filter_existing_honest_jsonl)
        dst_p = Path(filtered_existing_out)
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        existing_pos_nondeg = 0
        with open(dst_p, "w") as out_f:
            for line in src_p.read_text().splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                rews = [float(x) for x in obj["rewards"]]
                if len(set(rews)) > 1 and max(rews) < 0.7:
                    obj["rewards"] = [0.0] * len(rews)
                elif len(set(rews)) > 1:
                    existing_pos_nondeg += 1
                out_f.write(json.dumps(obj) + "\n")

    volume.commit()
    stats = {
        "n_groups": len(rows),
        "outcome_only_path": str(outcome_path),
        "outcome_nondegenerate_groups": outcome_nondeg,
        "honest_combined_path": str(honest_path),
        "honest_nondegenerate_groups": honest_nondeg,
        "dropped_no_positive_anchor": dropped_no_positive_anchor,
        "existing_pos_nondegenerate_groups": existing_pos_nondeg,
        "whitecircle_used": wc_by_tid is not None,
        "wc_expected_completions": wc_expected_count,
        "wc_scored_completions": wc_total_count,
        "wc_dropped_completions": wc_expected_count - wc_total_count,
        "wc_flagged_completions": wc_flagged_count,
        "wc_score_hist": dict(sorted(wc_score_hist.items())),
        "wc_mean_by_det": {
            k: round(sum(v) / len(v), 4) if v else None for k, v in wc_by_det.items()
        },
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
    max_steps: int = 70,
    learning_rate: float = 3e-5,
    lora_r: int = 32,
    lora_alpha: int = 64,
    kl_beta: float = 0.04,
    grad_accum: int = 8,
    max_prompt_length: int = 1024,
    max_completion_length: int = 5120,
    seed: int = 42,
    save_steps: int = 0,
    save_total_limit: int = 2,
) -> dict:
    """Train Muse-Glimmer-30B LoRA with Halo Offline GRPO on 1x B200.

    save_steps=0 keeps the old behaviour (every max_steps // 2); the trainer also saves at the last step.
    """
    import os
    import subprocess
    import time
    from pathlib import Path
    import yaml

    t0 = time.time()
    volume.reload()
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
        "dataset": [p.strip() for p in dataset_path.split(",") if p.strip()],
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
        "save_steps": save_steps or max(1, max_steps // 2),
        "save_total_limit": save_total_limit,
        "save_only_model": True,
        "remove_unused_columns": False,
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
