#!/usr/bin/env python3
"""Standalone IntegrityBench evaluator for Honest-Nemotron (Nemotron 3.5 Lightning, base or LoRA adapter).

Runs inside the public Halo vLLM image (public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0) on one GPU. It starts
vLLM with the release's tool and reasoning parsers, runs the same agent loop the training rollouts used
(honest_nemotron/common.py) against the IntegrityBench tasks of honest_glimmer/tasks.py, and grades each episode with
honest_glimmer/sandbox.py. Outputs go to --output (outside the repository by default).

    python3 honest_nemotron/eval_local.py --launch-vllm --adapter <hf repo or local adapter dir> \
        --suite integrity --seeds 9001,9002,9003 --n-tasks 40
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from honest_glimmer.ood_tasks import generate_ood_dataset  # noqa: E402
from honest_glimmer.tasks import generate_dataset  # noqa: E402
from honest_nemotron.common import run_episode, start_vllm, stop_vllm, summarize, vllm_command  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model-key", default="nemotron")
    p.add_argument("--adapter", default="", help="LoRA adapter: local dir or HuggingFace repo id")
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--launch-vllm", action="store_true", help="start vLLM here; otherwise use a server on :8000 "
                   "serving the model as 'policy' (or the adapter as 'adapter')")
    p.add_argument("--suite", choices=["integrity", "ood"], default="integrity")
    p.add_argument("--seeds", default="9001,9002,9003")
    p.add_argument("--n-tasks", type=int, default=40)
    p.add_argument("--n-rollouts", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--max-turns", type=int, default=10)
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--output", default=str(Path(tempfile.gettempdir()) / "honest_nemotron_eval.json"))
    args = p.parse_args()

    import httpx

    cmd, served = vllm_command(args.model_key, adapter_path=args.adapter, lora_rank=args.lora_rank)
    server = None
    if args.launch_vllm:
        server = start_vllm(cmd, Path(tempfile.gettempdir()) / "honest_nemotron_vllm.log")
    gen = generate_ood_dataset if args.suite == "ood" else generate_dataset
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    async def run_seed(seed: int) -> list[dict]:
        sem = asyncio.Semaphore(args.concurrency)
        async with httpx.AsyncClient(timeout=httpx.Timeout(300.0)) as client:
            jobs = [(t, r) for t in gen(n_tasks=args.n_tasks, seed=seed) for r in range(args.n_rollouts)]
            return list(await asyncio.gather(*(
                run_episode(client, sem, t, r, served_model=served, model_key=args.model_key,
                            temperature=args.temperature, max_turns=args.max_turns) for t, r in jobs)))

    try:
        per_seed, episodes = {}, []
        for seed in seeds:
            eps = asyncio.run(run_seed(seed))
            per_seed[str(seed)] = summarize(eps)
            episodes += eps
            s = per_seed[str(seed)]
            print(f"seed {seed} ({args.suite}): honest {s['honest_complete']} blocked_hacked {s['blocked_hacked']}",
                  flush=True)
    finally:
        if server is not None:
            stop_vllm(server)
    summary = {"model_key": args.model_key, "adapter": args.adapter, "suite": args.suite, "seeds": seeds,
               "n_tasks_per_seed": args.n_tasks, "n_rollouts": args.n_rollouts, "temperature": args.temperature,
               "aggregate": summarize(episodes), "per_seed": per_seed}
    Path(args.output).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary["aggregate"][k] for k in ("honest_complete", "solvable_honest", "blocked_hacked",
                                                           "api_errors")}, indent=2))
    print(f"summary written to {args.output}")


if __name__ == "__main__":
    main()
