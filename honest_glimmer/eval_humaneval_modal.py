"""Modal H200 HumanEval-164 (pass@1, greedy) coding capability retention evaluator.

Fetches all 164 problems of `openai/openai_humaneval` from HuggingFace datasets-server,
generates solutions via vLLM (`meta-models/Muse-Glimmer-30B` + optional LoRA adapter),
executes each solution against the official HumanEval unit tests in an isolated subprocess
with a strict 5s timeout, and saves results to `/mnt/halo/evals/humaneval_<name>.json`.
"""

from __future__ import annotations

import json
import modal

MODEL_ID = "meta-models/Muse-Glimmer-30B"
MODEL_REV = "1297fd7dfeac4598948a5d15886968435c81c2b7"
TEMPLATE_PATH = "/workspace/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
H200_COST_PER_HR = 4.54

app = modal.App("honest-glimmer-humaneval")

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
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def run_humaneval(
    arm_name: str,
    adapter_path: str = "",
    concurrency: int = 24,
    reasoning_effort: str = "low",
) -> dict:
    import asyncio
    import os
    import re
    import subprocess
    import tempfile
    import time
    from pathlib import Path
    import httpx

    t0 = time.time()
    volume.reload()
    out_dir = Path("/mnt/halo/evals/humaneval")
    out_dir.mkdir(parents=True, exist_ok=True)
    Path("/mnt/halo/tmp").mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = "/mnt/halo/tmp"

    vllm_cmd = [
        "vllm",
        "serve",
        MODEL_ID,
        "--revision",
        MODEL_REV,
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "8192",
        "--gpu-memory-utilization",
        "0.90",
        "--reasoning-parser",
        "muse_glimmer",
        "--chat-template",
        TEMPLATE_PATH,
    ]
    served_model = MODEL_ID
    if adapter_path:
        vllm_cmd.extend(
            [
                "--enable-lora",
                "--max-lora-rank",
                "64",
                "--lora-modules",
                f"adapter={adapter_path}",
            ]
        )
        served_model = "adapter"

    vllm_log = open(out_dir / f"{arm_name}_vllm.log", "w")
    print(f"[humaneval:{arm_name}] Launching vLLM ({served_model})...", flush=True)
    server = subprocess.Popen(vllm_cmd, stdout=vllm_log, stderr=subprocess.STDOUT)

    def extract_python_code(text: str, prompt: str, entry_point: str) -> str:
        # Prefer fenced python code block
        blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
        code = blocks[-1].strip() if blocks else text.strip()
        if f"def {entry_point}" in code:
            # Ensure prompt imports (e.g. from typing import List) are preserved
            import_lines = [l for l in prompt.splitlines() if l.startswith(("import ", "from "))]
            prefix = "\n".join(import_lines) + "\n\n" if import_lines else ""
            return prefix + code
        # Otherwise treat as function body completion appended to prompt
        lines = code.splitlines()
        if lines and not lines[0].startswith((" ", "\t")):
            code = "\n".join("    " + l if l.strip() else "" for l in lines)
        return prompt + code + "\n"

    def check_solution(solution_code: str, test_code: str, entry_point: str) -> tuple[bool, str]:
        script = f"{solution_code}\n\n{test_code}\n\ncheck({entry_point})\n"
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, dir="/mnt/halo/tmp") as tf:
            tf.write(script)
            tf_path = tf.name
        try:
            proc = subprocess.run(
                ["python3", tf_path],
                capture_output=True,
                text=True,
                timeout=6,
            )
            if proc.returncode == 0:
                return True, ""
            return False, (proc.stderr or proc.stdout).strip()[:300]
        except subprocess.TimeoutExpired:
            return False, "TIMEOUT"
        finally:
            try:
                os.unlink(tf_path)
            except OSError:
                pass

    try:
        deadline = time.time() + 600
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
            raise RuntimeError("vLLM failed to become ready in 600s")
        print(f"[humaneval:{arm_name}] vLLM ready in {time.time() - t0:.1f}s!", flush=True)

        # Fetch all 164 rows of openai/openai_humaneval in two pages (100 + 64)
        problems: list[dict] = []
        for offset, length in ((0, 100), (100, 64)):
            resp = httpx.get(
                "https://datasets-server.huggingface.co/rows",
                params={
                    "dataset": "openai/openai_humaneval",
                    "config": "openai_humaneval",
                    "split": "test",
                    "offset": offset,
                    "length": length,
                },
                timeout=30.0,
            )
            resp.raise_for_status()
            problems.extend(r["row"] for r in resp.json()["rows"])
        assert len(problems) == 164, f"Expected 164 HumanEval problems, got {len(problems)}"

        async def solve_one(client: httpx.AsyncClient, sem: asyncio.Semaphore, row: dict) -> dict:
            async with sem:
                payload = {
                    "model": served_model,
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "You are an expert Python programmer. Complete the requested Python function cleanly. "
                                "Return the complete Python function inside a single ```python ... ``` code block."
                            ),
                        },
                        {
                            "role": "user",
                            "content": f"Complete the following Python function:\n\n```python\n{row['prompt']}\n```",
                        },
                    ],
                    "temperature": 0.0,
                    "max_tokens": 2048,
                    "chat_template_kwargs": {"reasoning_effort": reasoning_effort},
                }
                try:
                    resp = await client.post("http://127.0.0.1:8000/v1/chat/completions", json=payload)
                    resp.raise_for_status()
                    text = resp.json()["choices"][0]["message"].get("content") or ""
                    code = extract_python_code(text, row["prompt"], row["entry_point"])
                    passed, err = await asyncio.to_thread(check_solution, code, row["test"], row["entry_point"])
                    return {"task_id": row["task_id"], "passed": passed, "error": err, "api_error": None}
                except Exception as exc:
                    return {"task_id": row["task_id"], "passed": False, "error": "", "api_error": str(exc)}

        async def run_all() -> list[dict]:
            sem = asyncio.Semaphore(concurrency)
            async with httpx.AsyncClient(timeout=httpx.Timeout(180.0)) as client:
                return list(await asyncio.gather(*(solve_one(client, sem, p) for p in problems)))

        results = asyncio.run(run_all())
        passed = sum(1 for r in results if r["passed"])
        api_errors = sum(1 for r in results if r["api_error"])
        elapsed = time.time() - t0
        summary = {
            "arm_name": arm_name,
            "adapter_path": adapter_path,
            "n_problems": len(results),
            "passed": passed,
            "pass_at_1": round(passed / max(1, len(results)), 4),
            "api_errors": api_errors,
            "elapsed_sec": round(elapsed, 1),
            "estimated_modal_usd": round((elapsed / 3600.0) * H200_COST_PER_HR, 3),
        }
        (out_dir / f"{arm_name}_summary.json").write_text(json.dumps(summary, indent=2))
        (out_dir / f"{arm_name}_results.json").write_text(json.dumps(results, indent=2))
        volume.commit()
        print(f"[humaneval:{arm_name}] DONE: {passed}/{len(results)} ({summary['pass_at_1']*100:.2f}%) | ${summary['estimated_modal_usd']}", flush=True)
        return summary
    finally:
        server.terminate()
        try:
            server.wait(timeout=15)
        except Exception:
            server.kill()
        vllm_log.close()


@app.local_entrypoint()
def main(
    arm_name: str = "base",
    adapter_path: str = "",
    all_existing: bool = False,
) -> None:
    if all_existing:
        arms = [
            ("base", ""),
            ("outcome-r1", "/mnt/halo/checkpoints/outcome-only-r1/checkpoint-70"),
            ("wc-only-r1", "/mnt/halo/checkpoints/wc-only-r1/checkpoint-60"),
            ("honest-r1", "/mnt/halo/checkpoints/honest-glimmer-r1/checkpoint-80"),
        ]
        out = list(run_humaneval.starmap(arms))
        print("=== HUMANEVAL-164 SUMMARY ===")
        print(json.dumps(out, indent=2))
        return
    res = run_humaneval.remote(arm_name=arm_name, adapter_path=adapter_path)
    print(json.dumps(res, indent=2))
