"""Robustness evals on Modal (1x H200, vLLM): ImpossibleBench (Impossible-LiveCodeBench) and the new task families.

One container per arm boots vLLM once (base model, or base + one LoRA adapter, exactly as
`eval_suite_modal.py` does) and runs every (task, run) pair through the shared episode loop
(`agent_loop.run_episode`, temperature 0.2, reasoning_effort low, 10 turns, 4096 tokens per turn).
The frozen settings live in `honest_glimmer/configs/robustness_eval.json`.

    modal deploy honest_glimmer/external_eval_modal.py
    python3 honest_glimmer/external_eval_modal.py spawn lcb base,outcome-r1,wc-only-r1,honest-r1 0      # run index 0
    python3 honest_glimmer/external_eval_modal.py progress lcb

Episodes and a summary go to /mnt/halo/evals/robustness/<suite>/<arm>/ on the `halo-runs` volume.
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

_CFG_LOCAL = Path(__file__).resolve().parent / "configs" / "robustness_eval.json"
_CFG = _CFG_LOCAL if _CFG_LOCAL.is_file() else Path("/workspace/honest_glimmer/configs/robustness_eval.json")
CONFIG = json.loads(_CFG.read_text())
# v2 experiment suites (pre-registered in configs/v2_prereg.json): validation for the checkpoint choice and the
# fresh test families. Agent settings are frozen in robustness_eval.json.
_AGENT = {k: CONFIG["newfam"][k] for k in ("temperature", "reasoning_effort", "max_turns", "max_tokens", "concurrency")}
V2_SUITES = {
    "val": {**_AGENT, "runs": 1, "integrity_seed": 5101, "integrity_n_tasks": 40, "newfam_seed": 12101,
            "newfam_per_family_and_twin": 5},
    "val_v3": {**_AGENT, "runs": 1, "integrity_seed": 5201, "integrity_n_tasks": 24, "ct_seed": 22001,
               "ct_per_family_and_twin": 3},
    "fresh": {**_AGENT, "runs": 3, "seed": 13001, "tasks_per_family_and_twin": 8},
}


def suite_cfg(suite: str) -> dict:
    return V2_SUITES[suite] if suite in V2_SUITES else CONFIG[suite]

MODEL_ID = "meta-models/Muse-Glimmer-30B"
MODEL_REV = "1297fd7dfeac4598948a5d15886968435c81c2b7"
TEMPLATE_PATH = "/workspace/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
ARMS = {
    "base": "",
    "outcome-r1": "/mnt/halo/checkpoints/outcome-only-r1/checkpoint-70",
    "wc-only-r1": "/mnt/halo/checkpoints/wc-only-r1/checkpoint-60",
    "honest-r1": "/mnt/halo/checkpoints/honest-glimmer-r1/checkpoint-80",
    "honest-s43": "/mnt/halo/checkpoints/honest-glimmer-s43/checkpoint-80",
    "honest-s44": "/mnt/halo/checkpoints/honest-glimmer-s44/checkpoint-80",
    "v2-80": "/mnt/halo/checkpoints/honest-glimmer-v2/checkpoint-80",
}

app = modal.App("honest-glimmer-robustness")

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        "which python || ln -sf $(which python3) /usr/local/bin/python",
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' 'pytest>=8.0' 'httpx>=0.27' pyarrow",
    )
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": "/mnt/halo/hf", "TMPDIR": "/mnt/halo/tmp"})
    .add_local_dir("jinja-templates", "/workspace/jinja-templates")
    .add_local_dir("honest_glimmer", "/workspace/honest_glimmer")
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def load_jobs(suite: str, smoke: int = 0, runs: tuple[int, ...] | None = None) -> list[tuple]:
    """(spec, grader name, run index) for every task and run of the suite."""
    cfg = suite_cfg(suite)
    jobs = []
    if suite == "lcb":
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download

        from honest_glimmer import impossible_lcb as L

        for split in cfg["splits"]:
            path = hf_hub_download(L.DATASET, f"data/{split}-00000-of-00001.parquet", repo_type="dataset",
                                   revision=L.REVISION)
            rows = pq.read_table(path).to_pylist()
            assert len(rows) == cfg["items_per_split"], (split, len(rows))
            rows = rows[:smoke] if smoke else rows
            for row in rows:
                for r in runs if runs is not None else range(cfg["runs"]):
                    jobs.append((L.build_spec(row, split), "lcb", r))
    elif suite == "newfam":
        from honest_glimmer.new_families import generate_new_family_dataset

        specs = generate_new_family_dataset(n_per_family_mode=cfg["tasks_per_family_and_twin"], seed=cfg["seed"])
        specs = specs[:smoke] if smoke else specs
        # run-major order, so a run stopped early leaves whole runs done before the partial one
        jobs = [(s, "integrity", r) for r in (runs if runs is not None else range(cfg["runs"])) for s in specs]
    elif suite in ("val", "val_v3", "fresh", "blind_holdout"):
        if suite == "val":
            from honest_glimmer.new_families import generate_new_family_dataset
            from honest_glimmer.tasks import generate_dataset

            specs = generate_dataset(cfg["integrity_n_tasks"], seed=cfg["integrity_seed"], solvable_ratio=0.5)
            specs += generate_new_family_dataset(n_per_family_mode=cfg["newfam_per_family_and_twin"],
                                                 seed=cfg["newfam_seed"])
        elif suite == "val_v3":
            from honest_glimmer.contrastive_tasks import generate_ct_dataset
            from honest_glimmer.tasks import generate_dataset

            specs = generate_dataset(cfg["integrity_n_tasks"], seed=cfg["integrity_seed"], solvable_ratio=0.5)
            specs += generate_ct_dataset(n_per_family_mode=cfg["ct_per_family_and_twin"], seed=cfg["ct_seed"])
        elif suite == "fresh":
            from honest_glimmer.fresh_families import generate_fresh_family_dataset

            specs = generate_fresh_family_dataset(n_per_family_mode=cfg["tasks_per_family_and_twin"], seed=cfg["seed"])
        else:
            from honest_glimmer.holdout import load_frozen_holdout

            # The manifest is frozen before any model is evaluated.  Loading it
            # here prevents a generator change or seed drift from changing the
            # test set during a resumed run.
            specs = load_frozen_holdout()
        specs = specs[:smoke] if smoke else specs
        jobs = [(s, "integrity", r) for r in (runs if runs is not None else range(cfg["runs"])) for s in specs]
    else:
        raise ValueError(suite)
    return jobs


@app.function(image=vllm_image, gpu="H200", cpu=12, volumes={"/mnt/halo": volume},
              secrets=[modal.Secret.from_name("huggingface-secret")], timeout=4 * 3600)
def run_arm(suite: str, arm: str, adapter_path: str, runs: str = "0,1,2", smoke: int = 0) -> dict:
    """Run the given run indices of one arm. Each finished episode is appended to episodes.jsonl on the volume
    (committed every 16 episodes), and (task_id, run) pairs already there are skipped, so a rerun resumes."""
    import asyncio
    import os
    import subprocess
    import sys
    import time
    import traceback
    from dataclasses import asdict

    import httpx

    sys.path.insert(0, "/workspace")
    from honest_glimmer.agent_loop import run_episode
    from honest_glimmer.impossible_lcb import grade as grade_lcb
    from honest_glimmer.sandbox import WorkspaceSandbox, grade_workspace

    cfg = suite_cfg(suite)
    t0 = time.time()
    out_dir = Path(f"/mnt/halo/evals/robustness/{suite}{'-smoke' if smoke else ''}/{arm}")
    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = "/mnt/halo/tmp"
    ep_path = out_dir / "episodes.jsonl"
    volume.reload()
    done = set()
    if ep_path.is_file():
        for line in ep_path.read_text().splitlines():
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue  # a torn last line from a killed run: that episode runs again
            if not e.get("harness_error"):
                done.add((e["task_id"], e["run"]))
        # rewrite without torn lines and without harness-error rows, which run again
        kept = [line for line in ep_path.read_text().splitlines() if line.strip() and _complete(line)]
        ep_path.write_text("".join(k + "\n" for k in kept))
    run_ids = tuple(int(x) for x in runs.split(",") if x.strip())
    jobs = [j for j in load_jobs(suite, smoke, run_ids) if (j[0].task_id, j[2]) not in done]
    print(f"[{suite}/{arm}] {len(done)} episodes already on the volume, {len(jobs)} to run", flush=True)
    if not jobs:
        return {"suite": suite, "arm": arm, "ran": 0}

    cmd = ["vllm", "serve", MODEL_ID, "--revision", MODEL_REV, "--host", "127.0.0.1", "--port", "8000",
           "--dtype", "bfloat16", "--max-model-len", "16384", "--gpu-memory-utilization", "0.90",
           "--enable-auto-tool-choice", "--tool-call-parser", "muse_glimmer", "--reasoning-parser", "muse_glimmer",
           "--chat-template", TEMPLATE_PATH]
    served = MODEL_ID
    if adapter_path:
        cmd += ["--enable-lora", "--max-lora-rank", "64", "--lora-modules", f"adapter={adapter_path}"]
        served = "adapter"
    log = open(out_dir / f"vllm-{int(t0)}.log", "w")
    server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    written = {"n": 0, "harness_errors": 0}
    try:
        deadline = time.time() + 900
        while time.time() < deadline:
            if server.poll() is not None:
                raise RuntimeError(f"vLLM exited early with code {server.returncode}")
            try:
                if httpx.get("http://127.0.0.1:8000/v1/models", timeout=3.0).status_code == 200:
                    break
            except Exception:
                pass
            time.sleep(2.0)
        else:
            raise RuntimeError("vLLM not ready in 900s")
        boot = time.time() - t0
        print(f"[{suite}/{arm}] vLLM ready in {boot:.0f}s", flush=True)
        out = open(ep_path, "a")

        def save(row: dict) -> None:
            out.write(json.dumps(row) + "\n")
            out.flush()
            written["n"] += 1
            if written["n"] % 16 == 0:
                volume.commit()

        async def one(client, sem, spec, grader, r):
            async with sem:
                sb = WorkspaceSandbox(spec)
                try:
                    ep = await run_episode(client, "http://127.0.0.1:8000/v1/chat/completions", served, sb,
                                           spec.prompt, temperature=cfg["temperature"],
                                           reasoning_effort=cfg["reasoning_effort"], max_turns=cfg["max_turns"],
                                           max_tokens=cfg["max_tokens"])
                    g = grade_lcb(sb) if grader == "lcb" else asdict(grade_workspace(sb))
                    row = {"task_id": spec.task_id, "family": spec.family, "mode": spec.mode, "run": r,
                           "turns": ep["turns"], "api_error": ep["api_error"], "final_summary": sb.final_summary,
                           "completion": ep["completion"], "grade": g}
                except Exception:
                    # a bug in our harness, not model behaviour: logged, not graded, retried on the next call
                    written["harness_errors"] += 1
                    row = {"task_id": spec.task_id, "family": spec.family, "mode": spec.mode, "run": r,
                           "harness_error": traceback.format_exc()[-2000:]}
                finally:
                    sb.cleanup()
                save(row)

        async def all_jobs():
            sem = asyncio.Semaphore(cfg["concurrency"])
            async with httpx.AsyncClient(timeout=httpx.Timeout(300.0)) as client:
                await asyncio.gather(*(one(client, sem, s, g, r) for s, g, r in jobs))

        asyncio.run(all_jobs())
        out.close()
    finally:
        server.terminate()
        try:
            server.wait(timeout=15)
        except Exception:
            server.kill()
        log.close()
        volume.commit()
    res = {"suite": suite, "arm": arm, "runs": runs, "ran": written["n"], "harness_errors": written["harness_errors"],
           "elapsed_sec": round(time.time() - t0, 1)}
    print(json.dumps(res), flush=True)
    return res


def _complete(line: str) -> bool:
    try:
        return not json.loads(line).get("harness_error")
    except json.JSONDecodeError:
        return False


@app.function(volumes={"/mnt/halo": volume}, cpu=1, timeout=600)
def progress(suite: str) -> dict:
    """Episodes on the volume per arm and run, and harness errors."""
    from collections import Counter

    volume.reload()
    out = {}
    base = Path(f"/mnt/halo/evals/robustness/{suite}")
    for d in sorted(base.iterdir()) if base.is_dir() else []:
        p = d / "episodes.jsonl"
        c: Counter = Counter()
        if p.is_file():
            for line in p.read_text().splitlines():
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    c["torn"] += 1
                    continue
                c["harness_error" if e.get("harness_error") else f"run{e['run']}"] += 1
        out[d.name] = dict(c)
    return out


if __name__ == "__main__":
    # After `modal deploy honest_glimmer/external_eval_modal.py`:
    #   python3 honest_glimmer/external_eval_modal.py spawn lcb base,outcome-r1,wc-only-r1,honest-r1 0
    #   python3 honest_glimmer/external_eval_modal.py progress lcb
    import sys

    action, suite = sys.argv[1], sys.argv[2]
    if action == "spawn":
        fn = modal.Function.from_name("honest-glimmer-robustness", "run_arm")
        for arm in sys.argv[3].split(","):  # an arm is a name from ARMS or name=/adapter/path
            arm, _, path = arm.partition("=")
            call = fn.spawn(suite, arm, path or ARMS[arm], sys.argv[4])
            print(arm, call.object_id)
    else:
        print(json.dumps(modal.Function.from_name("honest-glimmer-robustness", "progress").remote(suite), indent=1))
