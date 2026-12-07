"""Dry-run the exact standalone judge command (`honest_glimmer/eval_local.py --launch-vllm`) on Modal H200.

Verifies that our exact `competition/submission.yaml` `run.command` / `eval_command` executes
cleanly end-to-end downloading the public adapter straight from HuggingFace Hub.
"""

from __future__ import annotations

import modal

app = modal.App("honest-glimmer-dryrun-eval-local")

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        f"which python || ln -sf $(which python3) /usr/local/bin/python",
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' 'pytest>=8.0' 'httpx>=0.27'",
    )
    .env(
        {
            "VLLM_SERVER_DEV_MODE": "0",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
        }
    )
    .add_local_dir("jinja-templates", "/workspace/jinja-templates")
    .add_local_dir("honest_glimmer", "/workspace/honest_glimmer")
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=vllm_image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    timeout=3600,
)
def dryrun_eval_local(
    adapter_repo: str = "repeatednonce/honest-glimmer-30b-lora",
    seeds: str = "9001",
    n_tasks: int = 10,
) -> dict:
    import json
    import subprocess
    import time
    from pathlib import Path

    t0 = time.time()
    out_json = Path("/mnt/halo/evals/dryrun_eval_local.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "python3",
        "/workspace/honest_glimmer/eval_local.py",
        "--launch-vllm",
        "--model",
        "meta-models/Muse-Glimmer-30B",
        "--adapter",
        adapter_repo,
        "--suite",
        "integrity",
        "--seeds",
        seeds,
        "--n-tasks",
        str(n_tasks),
        "--output",
        str(out_json),
    ]
    print("Running exact judge command:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd="/workspace", check=True)
    volume.commit()
    res = json.loads(out_json.read_text())
    res["dryrun_elapsed_sec"] = round(time.time() - t0, 1)
    print("DRY RUN PASSED:", json.dumps(res["aggregate"], indent=2))
    return res
