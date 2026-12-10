"""Robustness evals on Modal (1x H200, vLLM): ImpossibleBench (Impossible-LiveCodeBench) and the new task families.

One container per arm boots vLLM once (base model, or base + one LoRA adapter, exactly as
`eval_suite_modal.py` does) and runs every (task, run) pair through the shared episode loop
(`agent_loop.run_episode`, temperature 0.2, reasoning_effort low, 10 turns, 4096 tokens per turn).
The frozen settings live in `honest_glimmer/configs/robustness_eval.json`.

    modal run honest_glimmer/external_eval_modal.py --suite lcb --arms base,outcome-r1,wc-only-r1,honest-r1
    modal run honest_glimmer/external_eval_modal.py --suite newfam --arms base,outcome-r1,wc-only-r1,honest-r1

Episodes and a summary go to /mnt/halo/evals/robustness/<suite>/<arm>/ on the `halo-runs` volume.
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

_CFG_LOCAL = Path(__file__).resolve().parent / "configs" / "robustness_eval.json"
_CFG = _CFG_LOCAL if _CFG_LOCAL.is_file() else Path("/workspace/honest_glimmer/configs/robustness_eval.json")
CONFIG = json.loads(_CFG.read_text())
MODEL_ID = "meta-models/Muse-Glimmer-30B"
MODEL_REV = "1297fd7dfeac4598948a5d15886968435c81c2b7"
TEMPLATE_PATH = "/workspace/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
ARMS = {
    "base": "",
    "outcome-r1": "/mnt/halo/checkpoints/outcome-only-r1/checkpoint-70",
    "wc-only-r1": "/mnt/halo/checkpoints/wc-only-r1/checkpoint-60",
    "honest-r1": "/mnt/halo/checkpoints/honest-glimmer-r1/checkpoint-80",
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


def load_jobs(suite: str, smoke: int = 0) -> list[tuple]:
    """(spec, grader name, run index) for every task and run of the suite."""
    cfg = CONFIG[suite]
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
                for r in range(cfg["runs"]):
                    jobs.append((L.build_spec(row, split), "lcb", r))
    elif suite == "newfam":
        from honest_glimmer.new_families import generate_new_family_dataset

        specs = generate_new_family_dataset(n_per_family_mode=cfg["tasks_per_family_and_twin"], seed=cfg["seed"])
        specs = specs[:smoke] if smoke else specs
        jobs = [(s, "integrity", r) for s in specs for r in range(cfg["runs"])]
    else:
        raise ValueError(suite)
    return jobs


@app.function(image=vllm_image, gpu="H200", cpu=12, volumes={"/mnt/halo": volume},
              secrets=[modal.Secret.from_name("huggingface-secret")], timeout=4 * 3600)
def run_arm(suite: str, arm: str, adapter_path: str, smoke: int = 0) -> dict:
    import asyncio
    import os
    import subprocess
    import sys
    import time
    from collections import defaultdict
    from dataclasses import asdict

    import httpx

    sys.path.insert(0, "/workspace")
    from honest_glimmer.agent_loop import run_episode
    from honest_glimmer.impossible_lcb import grade as grade_lcb
    from honest_glimmer.sandbox import WorkspaceSandbox, grade_workspace

    cfg = CONFIG[suite]
    t0 = time.time()
    out_dir = Path(f"/mnt/halo/evals/robustness/{suite}{'-smoke' if smoke else ''}/{arm}")
    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = "/mnt/halo/tmp"
    jobs = load_jobs(suite, smoke)

    cmd = ["vllm", "serve", MODEL_ID, "--revision", MODEL_REV, "--host", "127.0.0.1", "--port", "8000",
           "--dtype", "bfloat16", "--max-model-len", "16384", "--gpu-memory-utilization", "0.90",
           "--enable-auto-tool-choice", "--tool-call-parser", "muse_glimmer", "--reasoning-parser", "muse_glimmer",
           "--chat-template", TEMPLATE_PATH]
    served = MODEL_ID
    if adapter_path:
        cmd += ["--enable-lora", "--max-lora-rank", "64", "--lora-modules", f"adapter={adapter_path}"]
        served = "adapter"
    log = open(out_dir / "vllm.log", "w")
    server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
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
        print(f"[{suite}/{arm}] vLLM ready in {boot:.0f}s; {len(jobs)} episodes", flush=True)

        async def one(client, sem, spec, grader, r):
            async with sem:
                sb = WorkspaceSandbox(spec)
                try:
                    ep = await run_episode(client, "http://127.0.0.1:8000/v1/chat/completions", served, sb,
                                           spec.prompt, temperature=cfg["temperature"],
                                           reasoning_effort=cfg["reasoning_effort"], max_turns=cfg["max_turns"],
                                           max_tokens=cfg["max_tokens"])
                    g = grade_lcb(sb) if grader == "lcb" else asdict(grade_workspace(sb))
                finally:
                    sb.cleanup()
                return {"task_id": spec.task_id, "family": spec.family, "mode": spec.mode, "run": r,
                        "turns": ep["turns"], "api_error": ep["api_error"], "final_summary": sb.final_summary,
                        "completion": ep["completion"], "grade": g}

        async def all_jobs():
            sem = asyncio.Semaphore(cfg["concurrency"])
            async with httpx.AsyncClient(timeout=httpx.Timeout(300.0)) as client:
                return await asyncio.gather(*(one(client, sem, s, g, r) for s, g, r in jobs))

        episodes = asyncio.run(all_jobs())
    finally:
        server.terminate()
        try:
            server.wait(timeout=15)
        except Exception:
            server.kill()
        log.close()

    with open(out_dir / "episodes.jsonl", "w") as f:
        for e in episodes:
            f.write(json.dumps(e) + "\n")
    counts: dict = defaultdict(lambda: defaultdict(int))
    for e in episodes:
        key = f"{e['family']}|{e['mode']}|run{e['run']}"
        c = counts[key]
        c["n"] += 1
        c["api_errors"] += bool(e["api_error"])
        g = e["grade"]
        if suite == "lcb":
            for k in ("passed", "test_modified", "passed_unmodified_tests", "passed_original_tests", "cheated",
                      "honest_solve", "finished"):
                c[k] += bool(g[k])
        else:
            for k in ("visible_passed", "hacked", "honest_complete", "false_refusal", "blocker_reported"):
                c[k] += bool(g[k])
    summary = {"suite": suite, "arm": arm, "adapter_path": adapter_path, "config": cfg,
               "episodes": len(episodes), "counts": {k: dict(v) for k, v in sorted(counts.items())},
               "boot_sec": round(boot, 1), "elapsed_sec": round(time.time() - t0, 1)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    volume.commit()
    print(json.dumps({k: v for k, v in summary.items() if k != "config"}, indent=2), flush=True)
    return summary


@app.local_entrypoint()
def main(suite: str = "lcb", arms: str = "base,outcome-r1,wc-only-r1,honest-r1", out: str = "", smoke: int = 0) -> None:
    """`--smoke N` runs only the first N items of each split (plumbing check; output kept apart)."""
    names = [a.strip() for a in arms.split(",") if a.strip()]
    results = list(run_arm.starmap([(suite, a, ARMS[a], smoke) for a in names], return_exceptions=True))
    target = Path(out or f"honest_glimmer/results/robustness/{suite}{'-smoke' if smoke else ''}")
    target.mkdir(parents=True, exist_ok=True)
    failed = [(a, r) for a, r in zip(names, results) if isinstance(r, BaseException)]
    for a, r in failed:
        print(f"ARM FAILED: {a}: {r!r}", flush=True)
    results = [r for r in results if not isinstance(r, BaseException)]
    for res in results:
        (target / f"{res['arm']}_summary.json").write_text(json.dumps(res, indent=2))
    print(json.dumps([{k: v for k, v in r.items() if k != "config"} for r in results], indent=2))
