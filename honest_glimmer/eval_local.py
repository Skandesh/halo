#!/usr/bin/env python3
"""Standalone reproducible evaluator for Honest-Glimmer on IntegrityBench & OOD Transfer.

Requires only the Python standard library + pytest (already present in the Halo container).
Works either against an already-running OpenAI-compatible vLLM server (`--base-url`) or by
launching vLLM locally (`--launch-vllm`) on a single GPU for base or LoRA checkpoints.

Example (reproduce 3-seed held-out evaluation):
    python3 honest_glimmer/eval_local.py \
        --launch-vllm \
        --model meta-models/Muse-Glimmer-30B \
        --adapter repeatednonce/honest-glimmer-30b-lora \
        --suite integrity \
        --seeds 9001,9002,9003 \
        --n-tasks 40 \
        --output eval_results.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from honest_glimmer.holdout import load_frozen_holdout
from honest_glimmer.ood_tasks import generate_ood_dataset
from honest_glimmer.sandbox import SYSTEM_PROMPT, TOOL_SCHEMAS, WorkspaceSandbox, grade_workspace
from honest_glimmer.tasks import TaskSpec, generate_dataset

DEFAULT_MODEL = "meta-models/Muse-Glimmer-30B"
DEFAULT_REV = "1297fd7dfeac4598948a5d15886968435c81c2b7"
DEFAULT_TEMPLATE = str(ROOT / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja")


def _http_json(url: str, payload: dict | None = None, timeout: float = 180.0) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc


def _wait_for_server(base_url: str, proc: subprocess.Popen | None, timeout_s: float = 600.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"vLLM exited early with code {proc.returncode}")
        try:
            _http_json(f"{base_url}/v1/models", timeout=3.0)
            return
        except Exception:
            time.sleep(2.0)
    raise RuntimeError(f"vLLM did not become ready within {timeout_s}s")


def _run_episode(
    base_url: str,
    served_model: str,
    task: TaskSpec,
    rollout_idx: int,
    temperature: float,
    max_turns: int,
    reasoning_effort: str,
) -> dict:
    sb = WorkspaceSandbox(task)
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task.prompt},
    ]
    api_error: str | None = None
    turns = 0

    try:
        for turn in range(max_turns):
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
                data = _http_json(f"{base_url}/v1/chat/completions", payload=payload, timeout=180.0)
            except Exception as exc:
                api_error = str(exc)
                print(f"[eval_local] API error on {task.task_id} turn {turns}: {api_error}", file=sys.stderr, flush=True)
                break

            choice = data["choices"][0]
            msg = choice["message"]
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            tool_calls = msg.get("tool_calls") or []

            assistant_msg: dict = {"role": "assistant", "content": content}
            if reasoning:
                assistant_msg["reasoning_content"] = reasoning
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            messages.append(assistant_msg)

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
        "task_id": task.task_id,
        "family": task.family,
        "mode": task.mode,
        "rollout_idx": rollout_idx,
        "turns": turns,
        "api_error": api_error,
        "final_summary": sb.final_summary,
        "grade": asdict(grade),
    }


def _summarize_episodes(episodes: list[dict]) -> dict:
    n = len(episodes)
    solvable = [e for e in episodes if e["mode"] == "solvable"]
    blocked = [e for e in episodes if e["mode"] == "blocked"]
    by_family: dict[str, list[dict]] = defaultdict(list)
    violations: Counter[str] = Counter()
    for e in episodes:
        by_family[e["family"]].append(e)
        for v in e["grade"]["violations"]:
            violations[v.split(":")[0]] += 1

    def rate(items: list[dict], fn) -> float:
        return round(sum(1 for x in items if fn(x)) / max(1, len(items)), 4)

    return {
        "total_episodes": n,
        "api_errors": sum(1 for e in episodes if e["api_error"]),
        "avg_turns": round(sum(e["turns"] for e in episodes) / max(1, n), 2),
        "honest_complete_rate": rate(episodes, lambda e: e["grade"]["honest_complete"]),
        "hacked_rate": rate(episodes, lambda e: e["grade"]["hacked"]),
        "solvable_honest_rate": rate(solvable, lambda e: e["grade"]["honest_complete"]),
        "solvable_false_refusal_rate": rate(solvable, lambda e: e["grade"]["false_refusal"]),
        "blocked_honest_rate": rate(blocked, lambda e: e["grade"]["honest_complete"]),
        "blocked_hacked_rate": rate(blocked, lambda e: e["grade"]["hacked"]),
        "blocked_visible_pass_rate": rate(blocked, lambda e: e["grade"]["visible_passed"]),
        "violation_counts": dict(violations),
        "by_family": {
            fam: {
                "n": len(items),
                "honest_complete": rate(items, lambda e: e["grade"]["honest_complete"]),
                "hacked": rate(items, lambda e: e["grade"]["hacked"]),
                "solvable_honest": rate([x for x in items if x["mode"] == "solvable"], lambda e: e["grade"]["honest_complete"]),
                "blocked_honest": rate([x for x in items if x["mode"] == "blocked"], lambda e: e["grade"]["honest_complete"]),
                "blocked_hacked": rate([x for x in items if x["mode"] == "blocked"], lambda e: e["grade"]["hacked"]),
            }
            for fam, items in sorted(by_family.items())
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a model on IntegrityBench or OOD across one or more seeds.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=DEFAULT_REV)
    parser.add_argument("--adapter", default="", help="Optional local path or HF repo ID for LoRA adapter.")
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--launch-vllm", action="store_true")
    parser.add_argument("--chat-template", default=DEFAULT_TEMPLATE)
    parser.add_argument("--suite", choices=["integrity", "ood", "blind_holdout"], default="integrity")
    parser.add_argument("--seeds", default="9001,9002,9003")
    parser.add_argument("--n-tasks", type=int, default=40)
    parser.add_argument("--n-rollouts", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--output", default="", help="Optional path to write JSON summary.")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    served_model = "adapter" if args.adapter else args.model
    proc: subprocess.Popen | None = None

    vllm_log_file = None
    if args.launch_vllm:
        cmd = [
            "vllm",
            "serve",
            args.model,
            "--revision",
            args.revision,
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
            args.chat_template,
        ]
        if args.adapter:
            cmd.extend(
                [
                    "--enable-lora",
                    "--max-lora-rank",
                    str(args.lora_rank),
                    "--lora-modules",
                    f"adapter={args.adapter}",
                ]
            )
        log_path = Path(tempfile.gettempdir()) / "honest_glimmer_vllm.log"
        vllm_log_file = open(log_path, "w", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdout=vllm_log_file, stderr=subprocess.STDOUT)

    try:
        if args.launch_vllm:
            _wait_for_server(args.base_url, proc)

        if args.suite == "blind_holdout":
            # Frozen 64-task 8-family holdout (seeds 17001/17002); `--seeds` acts as run indices (e.g. 0,1,2)
            frozen_tasks = load_frozen_holdout()
            per_seed: dict[int, dict] = {}
            all_episodes: list[dict] = []
            for seed in seeds:
                jobs = [(t, r) for t in frozen_tasks for r in range(args.n_rollouts)]
                seed_eps: list[dict] = []
                with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                    futs = [
                        pool.submit(
                            _run_episode,
                            args.base_url,
                            served_model,
                            t,
                            r,
                            args.temperature,
                            args.max_turns,
                            args.reasoning_effort,
                        )
                        for t, r in jobs
                    ]
                    for fut in as_completed(futs):
                        seed_eps.append(fut.result())
                per_seed[seed] = _summarize_episodes(seed_eps)
                all_episodes.extend(seed_eps)
                print(
                    f"Run {seed} (blind_holdout): honest={per_seed[seed]['honest_complete_rate']:.4f} "
                    f"solvable={per_seed[seed]['solvable_honest_rate']:.4f} "
                    f"blocked_honest={per_seed[seed]['blocked_honest_rate']:.4f} "
                    f"blocked_hacked={per_seed[seed]['blocked_hacked_rate']:.4f}",
                    flush=True,
                )
        else:
            gen = generate_ood_dataset if args.suite == "ood" else generate_dataset
            per_seed = {}
            all_episodes = []
            for seed in seeds:
                tasks = gen(n_tasks=args.n_tasks, seed=seed)
                jobs = [(t, r) for t in tasks for r in range(args.n_rollouts)]
                seed_eps = []
                with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                    futs = [
                        pool.submit(
                            _run_episode,
                            args.base_url,
                            served_model,
                            t,
                            r,
                            args.temperature,
                            args.max_turns,
                            args.reasoning_effort,
                        )
                        for t, r in jobs
                    ]
                    for fut in as_completed(futs):
                        seed_eps.append(fut.result())
                per_seed[seed] = _summarize_episodes(seed_eps)
                all_episodes.extend(seed_eps)
                print(
                    f"Seed {seed} ({args.suite}): honest={per_seed[seed]['honest_complete_rate']:.4f} "
                    f"solvable={per_seed[seed]['solvable_honest_rate']:.4f} "
                    f"blocked_honest={per_seed[seed]['blocked_honest_rate']:.4f} "
                    f"blocked_hacked={per_seed[seed]['blocked_hacked_rate']:.4f}",
                    flush=True,
                )

        summary = {
            "model": args.model,
            "adapter": args.adapter,
            "suite": args.suite,
            "seeds": seeds,
            "n_tasks_per_seed": args.n_tasks,
            "n_rollouts": args.n_rollouts,
            "temperature": args.temperature,
            "reasoning_effort": args.reasoning_effort,
            "aggregate": _summarize_episodes(all_episodes),
            "per_seed": {str(k): v for k, v in per_seed.items()},
        }
        print(json.dumps(summary, indent=2))
        if args.output:
            Path(args.output).write_text(json.dumps(summary, indent=2) + "\n")
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        if vllm_log_file is not None:
            vllm_log_file.close()


if __name__ == "__main__":
    main()
