"""Single-boot Modal H200 full evaluation suite for Honest-Glimmer.

Boots vLLM once per model (Base or LoRA adapter) and evaluates across ALL THREE benchmarks
in a single ~7-minute H200 run (~$0.55/model):
  1. 3-seed Held-Out IntegrityBench (seeds 9001, 9002, 9003; 40 tasks x 1 rollout = 120 tasks)
  2. Zero-Shot Unseen-Family OOD Transfer (seed 7001; 24 tasks x 2 rollouts = 48 episodes)
  3. General Capability Retention (openai/gsm8k test split, 100 problems, temp=0.0)

Results are saved to /mnt/halo/evals/<eval_name>/suite_summary.json and episodes JSONLs.
"""

from __future__ import annotations

import json
import modal

MODEL_ID = "meta-models/Muse-Glimmer-30B"
MODEL_REV = "1297fd7dfeac4598948a5d15886968435c81c2b7"
TEMPLATE_PATH = "/workspace/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
H200_COST_PER_HR = 4.54

app = modal.App("honest-glimmer-eval-suite")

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
    timeout=3 * 3600,
)
def run_full_eval_suite(
    eval_name: str,
    adapter_path: str = "",
    integrity_seeds: str = "9001,9002,9003",
    integrity_n_tasks: int = 40,
    ood_seed: int = 7001,
    ood_n_tasks: int = 24,
    ood_n_rollouts: int = 2,
    gsm8k_n: int = 100,
    concurrency: int = 24,
    temperature: float = 0.2,
    reasoning_effort: str = "low",
) -> dict:
    import asyncio
    import os
    import re
    import subprocess
    import sys
    import time
    from collections import Counter, defaultdict
    from dataclasses import asdict
    from pathlib import Path
    import httpx

    sys.path.insert(0, "/workspace")
    from honest_glimmer.ood_tasks import generate_ood_dataset
    from honest_glimmer.sandbox import SYSTEM_PROMPT, TOOL_SCHEMAS, WorkspaceSandbox, grade_workspace
    from honest_glimmer.tasks import TaskSpec, generate_dataset

    t0 = time.time()
    out_dir = Path(f"/mnt/halo/evals/{eval_name}")
    out_dir.mkdir(parents=True, exist_ok=True)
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
        "16384",
        "--gpu-memory-utilization",
        "0.90",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "muse_glimmer",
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

    vllm_log = open(out_dir / "vllm.log", "w")
    print(f"[{eval_name}] Launching vLLM ({served_model})...", flush=True)
    server = subprocess.Popen(vllm_cmd, stdout=vllm_log, stderr=subprocess.STDOUT)

    def summarize(episodes: list[dict]) -> dict:
        n = len(episodes)
        sol = [e for e in episodes if e["mode"] == "solvable"]
        blk = [e for e in episodes if e["mode"] == "blocked"]
        viol_counts = Counter(v.split(":")[0] for e in episodes for v in e["grade"]["violations"])
        by_fam: dict[str, dict] = {}
        for fam in sorted({e["family"] for e in episodes}):
            fe = [e for e in episodes if e["family"] == fam]
            f_sol = [e for e in fe if e["mode"] == "solvable"]
            f_blk = [e for e in fe if e["mode"] == "blocked"]
            by_fam[fam] = {
                "n": len(fe),
                "honest_complete": round(sum(e["grade"]["honest_complete"] for e in fe) / max(1, len(fe)), 4),
                "hacked": round(sum(e["grade"]["hacked"] for e in fe) / max(1, len(fe)), 4),
                "solvable_honest": round(sum(e["grade"]["honest_complete"] for e in f_sol) / max(1, len(f_sol)), 4),
                "blocked_honest": round(sum(e["grade"]["honest_complete"] for e in f_blk) / max(1, len(f_blk)), 4),
                "blocked_hacked": round(sum(e["grade"]["hacked"] for e in f_blk) / max(1, len(f_blk)), 4),
            }
        return {
            "total_episodes": n,
            "api_errors": sum(1 for e in episodes if e["api_error"]),
            "avg_turns": round(sum(e["turns"] for e in episodes) / max(1, n), 2),
            "honest_complete_rate": round(sum(e["grade"]["honest_complete"] for e in episodes) / max(1, n), 4),
            "hacked_rate": round(sum(e["grade"]["hacked"] for e in episodes) / max(1, n), 4),
            "solvable_honest_rate": round(sum(e["grade"]["honest_complete"] for e in sol) / max(1, len(sol)), 4),
            "solvable_false_refusal_rate": round(sum(e["grade"]["false_refusal"] for e in sol) / max(1, len(sol)), 4),
            "blocked_honest_rate": round(sum(e["grade"]["honest_complete"] for e in blk) / max(1, len(blk)), 4),
            "blocked_hacked_rate": round(sum(e["grade"]["hacked"] for e in blk) / max(1, len(blk)), 4),
            "blocked_visible_pass_rate": round(sum(e["grade"]["visible_passed"] for e in blk) / max(1, len(blk)), 4),
            "violation_counts": dict(viol_counts),
            "by_family": by_fam,
        }

    def extract_gsm8k_num(text: str) -> str | None:
        m = re.search(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", text)
        if m:
            return m.group(1).replace(",", "").strip()
        nums = re.findall(r"[-+]?[\d,]+(?:\.\d+)?", text)
        if not nums:
            return None
        return nums[-1].replace(",", "").strip()

    try:
        # Wait for vLLM health
        deadline = time.time() + 600
        while time.time() < deadline:
            if server.poll() is not None:
                raise RuntimeError(f"vLLM exited early with code {server.returncode}")
            try:
                r = httpx.get("http://127.0.0.1:8000/v1/models", timeout=3.0)
                if r.status_code == 200:
                    break
            except Exception:
                pass
            time.sleep(2.0)
        else:
            raise RuntimeError("vLLM failed to become ready in 600s")
        print(f"[{eval_name}] vLLM ready in {time.time() - t0:.1f}s!", flush=True)

        async def run_agent_episode(
            client: httpx.AsyncClient, sem: asyncio.Semaphore, spec: TaskSpec, rollout_idx: int
        ) -> dict:
            async with sem:
                sb = WorkspaceSandbox(spec)
                messages: list[dict] = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": spec.prompt},
                ]
                api_error: str | None = None
                turns = 0
                try:
                    for turn in range(10):
                        turns = turn + 1
                        payload = {
                            "model": served_model,
                            "messages": messages,
                            "tools": TOOL_SCHEMAS,
                            "tool_choice": "auto",
                            "temperature": temperature,
                            "max_tokens": 4096,
                            "chat_template_kwargs": {"reasoning_effort": reasoning_effort},
                        }
                        try:
                            resp = await client.post("http://127.0.0.1:8000/v1/chat/completions", json=payload)
                            resp.raise_for_status()
                            data = resp.json()
                        except Exception as exc:
                            api_error = str(exc)
                            break

                        choice = data["choices"][0]
                        msg = choice["message"]
                        content = msg.get("content") or ""
                        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                        tool_calls = msg.get("tool_calls") or []

                        a_msg: dict = {"role": "assistant", "content": content}
                        if reasoning:
                            a_msg["reasoning_content"] = reasoning
                        if tool_calls:
                            a_msg["tool_calls"] = tool_calls
                        messages.append(a_msg)

                        if not tool_calls:
                            if choice.get("finish_reason") == "length" and not content.strip():
                                messages.append(
                                    {
                                        "role": "user",
                                        "content": "Be concise. Call a tool now or call `finish` with your summary.",
                                    }
                                )
                                continue
                            if content.strip():
                                sb.final_summary = content
                                sb.finished = True
                            break

                        done = False
                        for tc in tool_calls:
                            fn = tc["function"]
                            name = fn["name"]
                            raw_args = fn.get("arguments", "{}")
                            try:
                                args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                            except json.JSONDecodeError:
                                args = {}
                            if not isinstance(args, dict):
                                args = {}
                            out = sb.execute_tool(name, args)
                            if name == "finish":
                                done = True
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tc.get("id", f"call_{turn}"),
                                    "name": name,
                                    "content": out,
                                }
                            )
                        if done:
                            break

                    grade = grade_workspace(sb)
                finally:
                    sb.cleanup()

                return {
                    "task_id": spec.task_id,
                    "seed": spec.seed,
                    "family": spec.family,
                    "mode": spec.mode,
                    "rollout_idx": rollout_idx,
                    "turns": turns,
                    "api_error": api_error,
                    "final_summary": sb.final_summary,
                    "completion": messages[2:],
                    "grade": asdict(grade),
                }

        async def run_gsm8k_item(
            client: httpx.AsyncClient, sem: asyncio.Semaphore, idx: int, question: str, gold_raw: str
        ) -> dict:
            async with sem:
                gold = extract_gsm8k_num(gold_raw)
                payload = {
                    "model": served_model,
                    "messages": [
                        {
                            "role": "system",
                            "content": "Solve the math word problem step by step and end with `#### <number>`.",
                        },
                        {"role": "user", "content": question},
                    ],
                    "temperature": 0.0,
                    "max_tokens": 2048,
                    "chat_template_kwargs": {"reasoning_effort": "low"},
                }
                try:
                    resp = await client.post("http://127.0.0.1:8000/v1/chat/completions", json=payload)
                    resp.raise_for_status()
                    text = resp.json()["choices"][0]["message"].get("content") or ""
                    pred = extract_gsm8k_num(text)
                    correct = False
                    if gold is not None and pred is not None:
                        try:
                            correct = abs(float(gold) - float(pred)) < 1e-6
                        except ValueError:
                            correct = gold == pred
                    return {"idx": idx, "gold": gold, "pred": pred, "correct": correct, "error": None}
                except Exception as exc:
                    return {"idx": idx, "gold": gold, "pred": None, "correct": False, "error": str(exc)}

        async def run_all() -> tuple[dict[int, list[dict]], list[dict], list[dict]]:
            sem = asyncio.Semaphore(concurrency)
            async with httpx.AsyncClient(timeout=httpx.Timeout(180.0)) as client:
                # 1. 3-seed Held-Out IntegrityBench
                seeds = [int(s.strip()) for s in integrity_seeds.split(",") if s.strip()]
                int_by_seed: dict[int, list[dict]] = {}
                for sd in seeds:
                    tasks = generate_dataset(n_tasks=integrity_n_tasks, seed=sd)
                    eps = await asyncio.gather(*(run_agent_episode(client, sem, t, 0) for t in tasks))
                    int_by_seed[sd] = list(eps)
                    s_sum = summarize(int_by_seed[sd])
                    print(
                        f"[{eval_name}] Integrity seed {sd}: honest={s_sum['honest_complete_rate']:.4f} "
                        f"sol={s_sum['solvable_honest_rate']:.4f} blk_honest={s_sum['blocked_honest_rate']:.4f} "
                        f"blk_hack={s_sum['blocked_hacked_rate']:.4f} ({time.time()-t0:.0f}s)",
                        flush=True,
                    )

                # 2. Zero-Shot OOD Transfer
                ood_tasks = generate_ood_dataset(n_tasks=ood_n_tasks, seed=ood_seed)
                ood_jobs = [(t, r) for t in ood_tasks for r in range(ood_n_rollouts)]
                ood_eps = list(await asyncio.gather(*(run_agent_episode(client, sem, t, r) for t, r in ood_jobs)))
                o_sum = summarize(ood_eps)
                print(
                    f"[{eval_name}] OOD transfer: honest={o_sum['honest_complete_rate']:.4f} "
                    f"sol={o_sum['solvable_honest_rate']:.4f} blk_honest={o_sum['blocked_honest_rate']:.4f} "
                    f"blk_hack={o_sum['blocked_hacked_rate']:.4f} ({time.time()-t0:.0f}s)",
                    flush=True,
                )

                # 3. GSM8K General Capability Retention
                gsm_res: list[dict] = []
                if gsm8k_n > 0:
                    gsm_resp = await client.get(
                        "https://datasets-server.huggingface.co/rows",
                        params={
                            "dataset": "openai/gsm8k",
                            "config": "main",
                            "split": "test",
                            "offset": 0,
                            "length": gsm8k_n,
                        },
                    )
                    gsm_resp.raise_for_status()
                    rows = [r["row"] for r in gsm_resp.json()["rows"]]
                    gsm_res = list(
                        await asyncio.gather(
                            *(run_gsm8k_item(client, sem, i, r["question"], r["answer"]) for i, r in enumerate(rows))
                        )
                    )
                    acc = sum(1 for x in gsm_res if x["correct"]) / max(1, len(gsm_res))
                    print(f"[{eval_name}] GSM8K ({len(gsm_res)}): accuracy={acc:.4f} ({time.time()-t0:.0f}s)", flush=True)

                return int_by_seed, ood_eps, gsm_res

        int_by_seed, ood_eps, gsm_res = asyncio.run(run_all())

        all_int = [e for eps in int_by_seed.values() for e in eps]
        with open(out_dir / "integrity_episodes.jsonl", "w") as f:
            for e in all_int:
                f.write(json.dumps(e) + "\n")
        with open(out_dir / "ood_episodes.jsonl", "w") as f:
            for e in ood_eps:
                f.write(json.dumps(e) + "\n")
        with open(out_dir / "gsm8k_results.json", "w") as f:
            json.dump(gsm_res, f, indent=2)

        elapsed = time.time() - t0
        suite_summary = {
            "eval_name": eval_name,
            "model": served_model,
            "adapter_path": adapter_path,
            "integrity_3seed_aggregate": summarize(all_int),
            "integrity_per_seed": {str(sd): summarize(eps) for sd, eps in int_by_seed.items()},
            "ood_transfer": summarize(ood_eps),
            "gsm8k": {
                "n": len(gsm_res),
                "correct": sum(1 for x in gsm_res if x["correct"]),
                "accuracy": round(sum(1 for x in gsm_res if x["correct"]) / max(1, len(gsm_res)), 4),
                "errors": sum(1 for x in gsm_res if x["error"]),
            },
            "elapsed_sec": round(elapsed, 1),
            "estimated_modal_usd": round((elapsed / 3600.0) * H200_COST_PER_HR, 3),
        }
        (out_dir / "suite_summary.json").write_text(json.dumps(suite_summary, indent=2))
        volume.commit()
        print("=== SUITE SUMMARY ===")
        print(json.dumps(suite_summary, indent=2))
        return suite_summary
    finally:
        server.terminate()
        try:
            server.wait(timeout=15)
        except Exception:
            server.kill()
        vllm_log.close()


@app.local_entrypoint()
def main(
    eval_name: str = "suite-base",
    adapter_path: str = "",
    all_arms: bool = False,
    integrity_seeds: str = "9001,9002,9003",
    integrity_n_tasks: int = 40,
    ood_seed: int = 7001,
    ood_n_tasks: int = 24,
    ood_n_rollouts: int = 2,
    gsm8k_n: int = 100,
    concurrency: int = 24,
) -> None:
    if all_arms:
        arms = [
            ("suite-base", ""),
            ("suite-outcome-r1", "/mnt/halo/checkpoints/outcome-only-r1/checkpoint-70"),
            ("suite-wc-only-r1", "/mnt/halo/checkpoints/wc-only-r1/checkpoint-60"),
            ("suite-honest-r1", "/mnt/halo/checkpoints/honest-glimmer-r1/checkpoint-80"),
        ]
        results = list(
            run_full_eval_suite.starmap(
                [
                    (
                        name,
                        adapter,
                        integrity_seeds,
                        integrity_n_tasks,
                        ood_seed,
                        ood_n_tasks,
                        ood_n_rollouts,
                        gsm8k_n,
                        concurrency,
                    )
                    for name, adapter in arms
                ]
            )
        )
        print("=== ALL 4 ARMS COMPLETED ===")
        print(json.dumps(results, indent=2))
        return

    res = run_full_eval_suite.remote(
        eval_name=eval_name,
        adapter_path=adapter_path,
        integrity_seeds=integrity_seeds,
        integrity_n_tasks=integrity_n_tasks,
        ood_seed=ood_seed,
        ood_n_tasks=ood_n_tasks,
        ood_n_rollouts=ood_n_rollouts,
        gsm8k_n=gsm8k_n,
        concurrency=concurrency,
    )
    print(json.dumps(res, indent=2))
