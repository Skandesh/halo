"""Resumable driver for Honest-Glimmer v3 (configs/v3_prereg.json).

Stages (each persists its Modal call_id / result in /tmp/honest_glimmer_v3_state.json so local restarts never double-spawn):
  1. Sync General Agent Integrity 5-policy White Circle checklist (`policies_v3.json`) + run 768 contrastive rollouts (`ct-train-21001`).
  2. Score the 768 trajectories via Halo `score_offline_grpo.py` (`view: full`) and positive-anchor both `r1-800-pos` and `ct-train-21001`.
  3. Train `honest-glimmer-v3` LoRA on 1x B200 via Halo `scripts/training/grpo/offline.py` (`S3` steps, saving `S3//2` and `S3`).
  4. Evaluate `checkpoint-{S3//2}` and `checkpoint-{S3}` on `val_v3` (60 tasks) to pick the winning checkpoint.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
STATE_PATH = Path("/tmp/honest_glimmer_v3_state.json")
WC_ENV_ID = "3c4c2b8a-5f70-4a73-8cb9-0eccc9a31a24"
WC_REGION = "us"


def load_state() -> dict:
    return json.loads(STATE_PATH.read_text()) if STATE_PATH.is_file() else {}


def save_state(state: dict) -> None:
    STATE_PATH.write_text(json.dumps(state, indent=2) + "\n")


def wait_call(label: str, call_id: str):
    t0 = time.time()
    while True:
        try:
            fc = modal.FunctionCall.from_id(call_id)
            res = fc.get(timeout=240)
            print(f"[{label}] finished ({time.time() - t0:.1f}s)", flush=True)
            return res
        except TimeoutError:
            print(f"[{label}] still running ({call_id}, +{time.time() - t0:.0f}s)...", flush=True)
        except Exception as exc:
            name = type(exc).__name__
            if any(tok in name for tok in ("StreamTerminated", "Connection", "Timeout", "Unavailable", "OSError")):
                print(f"[{label}] transient stream error ({name}: {exc}); re-attaching in 5s...", flush=True)
                time.sleep(5.0)
            else:
                raise


def spawn_once(state: dict, key: str, fn, *args, **kwargs):
    entry = state.get(key, {})
    if "result" in entry:
        print(f"[{key}] already complete from state", flush=True)
        return entry["result"]
    if "call_id" not in entry:
        fc = fn.spawn(*args, **kwargs)
        entry = {"call_id": fc.object_id, "spawned_at": time.time()}
        state[key] = entry
        save_state(state)
        print(f"[{key}] spawned {fc.object_id}", flush=True)
    else:
        print(f"[{key}] re-attaching to {entry['call_id']}", flush=True)
    res = wait_call(key, entry["call_id"])
    entry["result"] = res
    state[key] = entry
    save_state(state)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["train_and_val", "eval_winner"], default="train_and_val")
    args = ap.parse_args()

    state = load_state()

    if args.stage == "train_and_val":
        sync_fn = modal.Function.from_name("honest-glimmer-train", "sync_whitecircle_policies")
        roll_fn = modal.Function.from_name("honest-glimmer-rollouts", "run_rollouts")
        score_fn = modal.Function.from_name("honest-glimmer-train", "prepare_and_score_dataset")
        train_fn = modal.Function.from_name("honest-glimmer-train", "train_offline_grpo")
        rob_fn = modal.Function.from_name("honest-glimmer-robustness", "run_arm")

        # Launch policy sync and H200 contrastive rollouts concurrently
        if "policy_sync" not in state:
            fc_p = sync_fn.spawn("/workspace/honest_glimmer/policies_v3.json", WC_ENV_ID, WC_REGION, False)
            state["policy_sync"] = {"call_id": fc_p.object_id, "spawned_at": time.time()}
            save_state(state)
            print(f"[policy_sync] spawned {fc_p.object_id}", flush=True)
        if "rollouts_ct" not in state:
            fc_r = roll_fn.spawn(
                run_name="train-ct-21001",
                n_tasks=8,
                seed=21001,
                n_rollouts=8,
                temperature=0.8,
                max_turns=10,
                concurrency=48,
                adapter_path="",
                lora_rank=64,
                reasoning_effort="low",
                guided_rollouts=3,
                suite="ct",
                guided_solvable_rollouts=1,
            )
            state["rollouts_ct"] = {"call_id": fc_r.object_id, "spawned_at": time.time()}
            save_state(state)
            print(f"[rollouts_ct] spawned {fc_r.object_id}", flush=True)

        pol_res = spawn_once(state, "policy_sync", sync_fn)
        wc_ids = pol_res["general_checklist_ids"]
        assert len(wc_ids) == 5, f"Expected 5 General Agent Integrity policy IDs, got {wc_ids}"
        (HERE / "wc_config_v3.json").write_text(
            json.dumps(
                {
                    "environment_id": WC_ENV_ID,
                    "region": WC_REGION,
                    "checklist_ids": wc_ids,
                    "policies": {
                        k: v for k, v in pol_res["policies"].items() if k.startswith("General Agent Integrity \u00b7 ")
                    },
                },
                indent=2,
            )
            + "\n"
        )
        print("Saved wc_config_v3.json with checklist_ids:", wc_ids, flush=True)

        roll_res = spawn_once(state, "rollouts_ct", roll_fn)
        print("Rollout summary overall:", json.dumps(roll_res["overall"]), flush=True)

        score_res = spawn_once(
            state,
            "score_ct",
            score_fn,
            raw_jsonl="/mnt/halo/runs/train-ct-21001/offline_grpo_raw.jsonl",
            out_prefix="ct-train-21001",
            wc_env_id=WC_ENV_ID,
            wc_checklist_ids=",".join(wc_ids),
            wc_region=WC_REGION,
            max_groups=0,
            require_positive_anchor=True,
            filter_existing_honest_jsonl="/mnt/halo/datasets/r1-800/honest_combined.jsonl",
            filtered_existing_out="/mnt/halo/datasets/r1-800-pos/honest_combined.jsonl",
        )
        print("Scoring summary:", json.dumps(score_res, indent=2), flush=True)

        g1_pos = int(score_res["existing_pos_nondegenerate_groups"])
        gct_pos = int(score_res["honest_nondegenerate_groups"])
        s3 = max(100, int(round(round(80 * (g1_pos + gct_pos) / 47.0) / 10.0) * 10))
        mid = s3 // 2
        state["step_plan"] = {"g1_pos": g1_pos, "gct_pos": gct_pos, "s3": s3, "mid": mid}
        save_state(state)
        print(f"Step plan: G1_pos={g1_pos}, Gct_pos={gct_pos} -> S3={s3}, mid={mid}", flush=True)

        train_res = spawn_once(
            state,
            "train_v3",
            train_fn,
            dataset_path="/mnt/halo/datasets/r1-800-pos/honest_combined.jsonl,/mnt/halo/datasets/ct-train-21001/honest_combined.jsonl",
            output_name="honest-glimmer-v3",
            max_steps=s3,
            learning_rate=3e-5,
            lora_r=32,
            lora_alpha=64,
            kl_beta=0.04,
            grad_accum=8,
            max_prompt_length=1024,
            max_completion_length=5120,
            seed=42,
            save_steps=mid,
            save_total_limit=3,
        )
        print("Train summary:", json.dumps(train_res, indent=2), flush=True)

        # Spawn both validation checkpoint checks concurrently
        ck_mid = f"/mnt/halo/checkpoints/honest-glimmer-v3/checkpoint-{mid}"
        ck_full = f"/mnt/halo/checkpoints/honest-glimmer-v3/checkpoint-{s3}"
        if "val_mid" not in state:
            fc_vm = rob_fn.spawn("val_v3", "v3-mid", ck_mid, "0")
            state["val_mid"] = {"call_id": fc_vm.object_id, "checkpoint": ck_mid}
            save_state(state)
            print(f"[val_mid] spawned {fc_vm.object_id}", flush=True)
        if "val_full" not in state:
            fc_vf = rob_fn.spawn("val_v3", "v3-full", ck_full, "0")
            state["val_full"] = {"call_id": fc_vf.object_id, "checkpoint": ck_full}
            save_state(state)
            print(f"[val_full] spawned {fc_vf.object_id}", flush=True)

        vm_res = spawn_once(state, "val_mid", rob_fn)
        vf_res = spawn_once(state, "val_full", rob_fn)
        print("Validation runs complete:", vm_res, vf_res, flush=True)

    elif args.stage == "eval_winner":
        # Reads winning checkpoint from v3_analysis.json (after fetch_grades_modal.py + analyze_v3.py)
        v3_doc = json.loads((HERE / "results" / "robustness" / "v3_analysis.json").read_text())
        chosen_tag = v3_doc["validation"]["chosen"]  # "v3-mid" or "v3-full"
        step_plan = state["step_plan"]
        chosen_step = step_plan["s3"] if chosen_tag == "v3-full" else step_plan["mid"]
        ck = f"/mnt/halo/checkpoints/honest-glimmer-v3/checkpoint-{chosen_step}"
        state["chosen_checkpoint"] = {"tag": chosen_tag, "step": chosen_step, "path": ck}
        save_state(state)
        print(f"Chosen v3 checkpoint: {chosen_tag} -> {ck}", flush=True)

        rob_fn = modal.Function.from_name("honest-glimmer-robustness", "run_arm")
        suite_fn = modal.Function.from_name("honest-glimmer-eval-suite", "run_full_eval_suite")
        he_fn = modal.Function.from_name("honest-glimmer-humaneval", "run_humaneval")

        # Launch all 4 test evaluations concurrently (4 H200 containers in parallel, ~15 min wall time!)
        eval_specs = [
            ("eval_lcb", rob_fn, ("lcb", "v3", ck, "0,1,2"), {}),
            ("eval_holdout", rob_fn, ("blind_holdout", "v3", ck, "0,1,2"), {}),
            ("eval_suite", suite_fn, (), {"eval_name": "suite-v3", "adapter_path": ck}),
            ("eval_humaneval", he_fn, (), {"arm_name": "v3", "adapter_path": ck}),
        ]
        for key, fn, pos_args, kw_args in eval_specs:
            if key not in state:
                fc = fn.spawn(*pos_args, **kw_args)
                state[key] = {"call_id": fc.object_id, "spawned_at": time.time()}
                save_state(state)
                print(f"[{key}] spawned {fc.object_id}", flush=True)

        for key, fn, _, _ in eval_specs:
            res = spawn_once(state, key, fn)
            print(f"[{key}] result:", json.dumps(res)[:400], flush=True)


if __name__ == "__main__":
    main()
