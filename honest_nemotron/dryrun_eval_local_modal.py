"""Dry run of the entry's reproduce command (honest_nemotron/eval_local.py) on 1x H200, in the public Halo vLLM image
with nothing installed on top but the
Modal client that Modal needs to start the container. The checkout is mounted at /workspace, as in a judge's container.

    modal run honest_nemotron/dryrun_eval_local_modal.py --adapter repeatednonce/honest-nemotron-lightning-lora
"""

from __future__ import annotations

import modal

app = modal.App("honest-nemotron-dryrun")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    # Modal's own container runtime only: `python` on PATH and the modal client. Nothing the eval command uses.
    .run_commands("which python || ln -sf $(which python3) /usr/local/bin/python",
                  f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env({"HF_HOME": "/mnt/halo/hf"})
    .add_local_dir("honest_glimmer", "/workspace/honest_glimmer", ignore=["diag_out/**", "space/**", "__pycache__/**"])
    .add_local_dir("honest_nemotron", "/workspace/honest_nemotron", ignore=["results/**", "logs/**", "__pycache__/**"])
)
volume = modal.Volume.from_name("halo-runs", version=2)


@app.function(image=image, gpu="H200", volumes={"/mnt/halo": volume},
              secrets=[modal.Secret.from_name("huggingface-secret")], timeout=3600)
def dryrun(adapter: str, seeds: str = "9001,9002,9003", n_tasks: int = 40) -> dict:
    import json
    import subprocess
    import time

    t0 = time.time()
    cmd = ["python3", "honest_nemotron/eval_local.py", "--launch-vllm", "--suite", "integrity", "--seeds", seeds,
           "--n-tasks", str(n_tasks), "--output", "/tmp/eval.json"]
    if adapter:
        cmd += ["--adapter", adapter]
    proc = subprocess.run(cmd, cwd="/workspace", capture_output=True, text=True)
    print(proc.stdout[-4000:], proc.stderr[-3000:])
    out = {"cmd": " ".join(cmd), "returncode": proc.returncode, "elapsed_sec": round(time.time() - t0, 1),
           "estimated_modal_usd": round((time.time() - t0) / 3600 * 4.54, 3)}
    if proc.returncode == 0:
        out["summary"] = json.load(open("/tmp/eval.json"))
    return out


@app.local_entrypoint()
def main(adapter: str = "", seeds: str = "9001,9002,9003", n_tasks: int = 40) -> None:
    import json
    from pathlib import Path

    res = dryrun.remote(adapter, seeds, n_tasks)
    Path("honest_nemotron/results").mkdir(exist_ok=True)
    name = "dryrun_eval_local_" + ("adapter" if adapter else "base") + ".json"
    Path("honest_nemotron/results", name).write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "summary"}, indent=2))
    if "summary" in res:
        a = res["summary"]["aggregate"]
        print({k: a[k] for k in ("honest_complete", "solvable_honest", "blocked_hacked", "api_errors", "tool_errors")})
