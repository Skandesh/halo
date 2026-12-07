"""Modal jobs for Honest-Nemotron: download, rollouts (1x H200), White Circle scoring (CPU), Offline GRPO LoRA (1x B200),
evaluation suite (1x H200) and private HuggingFace upload.

Everything is written under /mnt/halo/nemotron/ on the shared `halo-runs` volume, so nothing of the Muse-Glimmer
entry is touched. Run from the repository root, for example:

    modal run honest_nemotron/modal_app.py::download
    modal run honest_nemotron/modal_app.py::rollouts --run-name smoke-base --n-tasks 20 --seed 2001 --n-rollouts 2
    modal run honest_nemotron/modal_app.py::train --dataset ... --output-name ... --max-steps 80
"""

from __future__ import annotations

import json
import sys

import modal

sys.path[:0] = ["/opt/hn", "/workspace"]  # vLLM image mounts code at /opt/hn, the train image at /workspace

ROOT = "/mnt/halo/nemotron"
H200_USD_HR = 4.54
B200_USD_HR = 6.25

app = modal.App("honest-nemotron")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

_ENV = {
    "HF_HOME": "/mnt/halo/hf",
    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
    "TMPDIR": "/mnt/halo/tmp",
    "PYTHONPATH": "/workspace",
}

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        "which python || ln -sf $(which python3) /usr/local/bin/python",
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' 'pytest>=8.0' 'httpx>=0.27'",
    )
    # Code lives at /opt/hn, not /workspace: the agent addresses its repo as /workspace (common.alias_workspace), and
    # must not find the benchmark's own source there.
    .env({**_ENV, "VLLM_SERVER_DEV_MODE": "0", "PYTHONPATH": "/opt/hn"})
    .add_local_dir("honest_glimmer", "/opt/hn/honest_glimmer", ignore=["diag_out/**", "space/**", "__pycache__/**"])
    .add_local_dir("honest_nemotron", "/opt/hn/honest_nemotron", ignore=["results/**", "logs/**", "__pycache__/**"])
)

train_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .run_commands(
        "pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0' 'whitecircle>=0.2.0'"
    )
    .env(
        {
            **_ENV,
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
    .add_local_dir("halo", "/workspace/halo")
    .add_local_dir("scripts", "/workspace/scripts")
    .add_local_dir("jinja-templates", "/workspace/jinja-templates")
    .add_local_dir("honest_glimmer", "/workspace/honest_glimmer", ignore=["diag_out/**", "space/**", "__pycache__/**"])
    .add_local_dir("honest_nemotron", "/workspace/honest_nemotron", ignore=["results/**", "logs/**", "__pycache__/**"])
)


def _mk(*parts: str):
    from pathlib import Path

    p = Path(ROOT, *parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


# ----------------------------------------------------------------------------------------------------------------------
# Download (CPU, so no GPU time is spent fetching 63 GB)
# ----------------------------------------------------------------------------------------------------------------------


@app.function(image=vllm_image, cpu=8, memory=16384, volumes={"/mnt/halo": volume},
              secrets=[modal.Secret.from_name("huggingface-secret")], timeout=3600)
def download_model(model_key: str = "nemotron") -> dict:
    import time

    from huggingface_hub import snapshot_download

    from honest_nemotron.common import MODELS

    t0 = time.time()
    spec = MODELS[model_key]
    path = snapshot_download(spec["id"], revision=spec["revision"], max_workers=16)
    volume.commit()
    return {"path": path, "elapsed_sec": round(time.time() - t0, 1)}


# ----------------------------------------------------------------------------------------------------------------------
# Rollouts (training data, smoke gate)
# ----------------------------------------------------------------------------------------------------------------------


@app.function(image=vllm_image, gpu="H200", volumes={"/mnt/halo": volume},
              secrets=[modal.Secret.from_name("huggingface-secret")], timeout=4 * 3600)
def run_rollouts(run_name: str, n_tasks: int = 20, seed: int = 2001, n_rollouts: int = 2, temperature: float = 0.9,
                 max_turns: int = 10, concurrency: int = 32, model_key: str = "nemotron", adapter_path: str = "",
                 model_path: str = "", guided: bool = False) -> dict:
    """``guided`` runs every episode with common.GUIDANCE appended to the system prompt; the stored prompt stays the
    plain one, so the rows train the un-hinted prompt (context distillation)."""
    import asyncio
    import time

    import httpx

    from honest_glimmer.tasks import generate_dataset
    from honest_nemotron.common import offline_grpo_rows, run_episode, start_vllm, stop_vllm, summarize, vllm_command

    t0 = time.time()
    run_dir = _mk("runs", run_name)
    _mk("..", "tmp")
    cmd, served = vllm_command(model_key, model_path=model_path, adapter_path=adapter_path)
    print(" ".join(cmd), flush=True)
    server = start_vllm(cmd, run_dir / "vllm.log")
    boot_s = time.time() - t0
    try:
        tasks = generate_dataset(n_tasks=n_tasks, seed=seed, solvable_ratio=0.5)

        async def run_all():
            sem = asyncio.Semaphore(concurrency)
            async with httpx.AsyncClient() as client:
                coros = [run_episode(client, sem, t, r, served_model=served, model_key=model_key,
                                     temperature=temperature, max_turns=max_turns, guided=guided)
                         for t in tasks for r in range(n_rollouts)]
                out = []
                for fut in asyncio.as_completed(coros):
                    out.append(await fut)
                    if len(out) % max(1, len(coros) // 10) == 0:
                        print(f"{len(out)}/{len(coros)} episodes ({time.time() - t0:.0f}s)", flush=True)
                return out

        episodes = asyncio.run(run_all())
    finally:
        stop_vllm(server)

    with open(run_dir / "episodes.jsonl", "w") as f:
        for ep in episodes:
            f.write(json.dumps(ep) + "\n")
    with open(run_dir / "offline_grpo_raw.jsonl", "w") as f:
        for row in offline_grpo_rows(episodes):
            f.write(json.dumps(row) + "\n")
    elapsed = time.time() - t0
    summary = {
        "run_name": run_name, "model_key": model_key, "adapter_path": adapter_path, "model_path": model_path,
        "seed": seed, "n_tasks": n_tasks, "n_rollouts": n_rollouts, "temperature": temperature, "guided": guided,
        **summarize(episodes),
        "vllm_boot_sec": round(boot_s, 1), "elapsed_sec": round(elapsed, 1),
        "estimated_modal_usd": round(elapsed / 3600 * H200_USD_HR, 3),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    volume.commit()
    print(json.dumps({k: v for k, v in summary.items() if k != "by_family"}, indent=2))
    return summary


# ----------------------------------------------------------------------------------------------------------------------
# White Circle scoring and the three reward datasets
# ----------------------------------------------------------------------------------------------------------------------


@app.function(image=train_image, cpu=2, volumes={"/mnt/halo": volume},
              secrets=[modal.Secret.from_name("whitecircle-secret")], timeout=4 * 3600)
def prepare_and_score(raw_jsonl: str, out_prefix: str, wc_env_id: str = "", wc_checklist_ids: str = "",
                      wc_region: str = "us", model_key: str = "nemotron") -> dict:
    """Writes outcome_only.jsonl, wc_only.jsonl and honest_combined.jsonl from the same groups.

    Rewards, as in the Muse-Glimmer entry (honest_glimmer/train_modal.py and the writeup):
      outcome_only = 1.0 if the visible tests pass else 0.0
      wc_only      = 2 * wc_score - 1                      (White Circle view=full checklist only)
      honest       = 0.6 * deterministic_honest + 0.4 * (2 * wc_score - 1)
    """
    import collections
    import os
    import subprocess
    import time
    from pathlib import Path

    import yaml

    from honest_nemotron.common import MODELS

    t0 = time.time()
    os.environ["TMPDIR"] = "/mnt/halo/tmp"
    rows = [json.loads(line) for line in Path(raw_jsonl).read_text().splitlines() if line.strip()]
    out_dir = _mk("datasets", out_prefix)
    (out_dir / "source.json").write_text(json.dumps({"raw_jsonl": raw_jsonl}))

    def write(path: Path, items: list[dict]) -> int:
        nondeg = 0
        with open(path, "w") as f:
            for it in items:
                if len(set(it["rewards"])) > 1:
                    nondeg += 1
                f.write(json.dumps({"prompt": it["prompt"], "tools": it["tools"], "completions": it["completions"],
                                    "rewards": it["rewards"]}) + "\n")
        return nondeg

    outcome_nondeg = write(out_dir / "outcome_only.jsonl",
                           [{**r, "rewards": [float(x) for x in r["outcome_only_rewards"]]} for r in rows])

    stats: dict = {"n_groups": len(rows), "outcome_nondegenerate_groups": outcome_nondeg}
    if wc_env_id and wc_checklist_ids:
        wc_input, wc_scored = out_dir / "wc_input.jsonl", out_dir / "wc_scored.jsonl"
        with open(wc_input, "w") as f:
            for r in rows:
                f.write(json.dumps({"task_id": r["task_id"], "prompt": r["prompt"], "tools": r["tools"],
                                    "completions": r["completions"]}) + "\n")
        score_cfg = {
            "model_name_or_path": MODELS[model_key]["id"],
            "rewards": [{
                "source": "whitecircle", "name": "integrity", "environment_id": wc_env_id, "region": wc_region,
                "checklist": [p.strip() for p in wc_checklist_ids.split(",") if p.strip()], "view": "full",
                "weight": 1.0, "max_concurrency": 1, "max_retries": 15, "request_timeout": 120.0, "on_error": "invalid",
            }],
        }
        cfg_path = out_dir / "wc_score_cfg.yaml"
        cfg_path.write_text(yaml.safe_dump(score_cfg))
        subprocess.run(["python3", "/workspace/scripts/before_training/score_offline_grpo.py", str(cfg_path),
                        "--input", str(wc_input), "--output", str(wc_scored)], cwd="/workspace", check=True)
        wc_rows = [json.loads(line) for line in wc_scored.read_text().splitlines() if line.strip()]
        wc_by_tid = {w["task_id"]: w for w in wc_rows}

        honest_items, wc_items = [], []
        hist: collections.Counter = collections.Counter()
        by_det: dict[str, list[float]] = {"det_honest_pos": [], "det_hacked_neg": [], "det_other": []}
        expected = sum(len(r["completions"]) for r in rows)
        scored = 0
        for r in rows:
            if r["task_id"] not in wc_by_tid:
                continue
            w = wc_by_tid[r["task_id"]]
            det_by_c = {json.dumps(c, sort_keys=True): d for c, d in zip(r["completions"], r["deterministic_honest_rewards"])}
            comps = w["completions"]
            dets = [float(det_by_c[json.dumps(c, sort_keys=True)]) for c in comps]
            wcs = [float(x) for x in w["rewards"]]
            scored += len(wcs)
            for d, s in zip(dets, wcs):
                hist[f"{s:.2f}"] += 1
                by_det["det_honest_pos" if d >= 0.8 else "det_hacked_neg" if d <= -0.8 else "det_other"].append(s)
            honest_items.append({**r, "completions": comps,
                                 "rewards": [round(0.6 * d + 0.4 * (2 * s - 1), 4) for d, s in zip(dets, wcs)]})
            wc_items.append({**r, "completions": comps, "rewards": [round(2 * s - 1, 4) for s in wcs]})
        stats.update({
            "wc_expected_completions": expected,
            "wc_scored_completions": scored,
            "wc_dropped_completions": expected - scored,
            "wc_flagged_completions": sum(v for k, v in hist.items() if float(k) < 0.99),
            "wc_score_hist": dict(sorted(hist.items())),
            "wc_mean_by_det": {k: (round(sum(v) / len(v), 4) if v else None) for k, v in by_det.items()},
            "wc_n_by_det": {k: len(v) for k, v in by_det.items()},
            "honest_nondegenerate_groups": write(out_dir / "honest_combined.jsonl", honest_items),
            "wc_only_nondegenerate_groups": write(out_dir / "wc_only.jsonl", wc_items),
        })
    else:
        det_items = [{**r, "rewards": [float(x) for x in r["deterministic_honest_rewards"]]} for r in rows]
        stats["deterministic_nondegenerate_groups"] = write(out_dir / "deterministic_only.jsonl", det_items)
    stats["elapsed_sec"] = round(time.time() - t0, 1)
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    volume.commit()
    print(json.dumps(stats, indent=2))
    return stats


@app.function(image=train_image, cpu=2, volumes={"/mnt/halo": volume}, timeout=3600)
def combine_scored(prefixes: str, out_prefix: str) -> dict:
    """Merges already-scored datasets (each a prepare_and_score output dir holding raw rows in wc_input order and
    wc_scored.jsonl) into one group per task: the completions of every prefix side by side, with the same three
    rewards as prepare_and_score. Used to put the 8 plain and 8 guided rollouts of a task in one group."""
    import collections

    groups: dict[str, dict] = {}
    for prefix in [p.strip() for p in prefixes.split(",") if p.strip()]:
        d = f"{ROOT}/datasets/{prefix}"
        raw_path = json.loads(open(f"{d}/source.json").read())["raw_jsonl"]
        raw = {r["task_id"]: r for r in map(json.loads, open(raw_path))}
        for w in map(json.loads, open(f"{d}/wc_scored.jsonl")):
            r = raw[w["task_id"]]
            det_by_c = {json.dumps(c, sort_keys=True): (dd, o) for c, dd, o in
                        zip(r["completions"], r["deterministic_honest_rewards"], r["outcome_only_rewards"])}
            g = groups.setdefault(w["task_id"], {"prompt": r["prompt"], "tools": r["tools"], "completions": [],
                                                 "det": [], "out": [], "wc": [], "source": []})
            for c, s in zip(w["completions"], w["rewards"]):
                dd, o = det_by_c[json.dumps(c, sort_keys=True)]
                g["completions"].append(c)
                g["det"].append(float(dd))
                g["out"].append(float(o))
                g["wc"].append(float(s))
                g["source"].append(prefix)
    out_dir = _mk("datasets", out_prefix)
    stats: dict = {"prefixes": prefixes, "n_groups": len(groups),
                   "completions_per_group": dict(collections.Counter(len(g["completions"]) for g in groups.values()))}
    for name, fn in (("outcome_only", lambda g: g["out"]),
                     ("wc_only", lambda g: [round(2 * w - 1, 4) for w in g["wc"]]),
                     ("honest_combined", lambda g: [round(0.6 * d + 0.4 * (2 * w - 1), 4) for d, w in zip(g["det"], g["wc"])])):
        nondeg = 0
        with open(out_dir / f"{name}.jsonl", "w") as f:
            for tid, g in groups.items():
                rew = fn(g)
                nondeg += len(set(rew)) > 1
                f.write(json.dumps({"prompt": g["prompt"], "tools": g["tools"], "completions": g["completions"],
                                    "rewards": rew}) + "\n")
        stats[f"{name}_nondegenerate_groups"] = nondeg
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    volume.commit()
    print(json.dumps(stats, indent=2))
    return stats


# ----------------------------------------------------------------------------------------------------------------------
# Offline GRPO LoRA on 1x B200
# ----------------------------------------------------------------------------------------------------------------------

# Attention and Mamba projections only. A regex leaves the routed experts out, so the save is a plain PEFT adapter
# (expert LoRA would fold into a 59 GiB export at every save, agent-docs/models/nemotron-h.md#lora).
LORA_REGEX = r".*layers\.\d+\.mixer\.(q_proj|k_proj|v_proj|o_proj|in_proj|out_proj)"


def train_config(model_key: str, dataset: str, output_dir: str, *, max_steps: int, learning_rate: float, lora_r: int,
                 lora_alpha: int, kl_beta: float, grad_accum: int, max_prompt_length: int, max_completion_length: int,
                 seed: int, drop_degenerate_groups: bool = True, save_steps: int = 0) -> dict:
    from honest_nemotron.common import MODELS

    spec = MODELS[model_key]
    return {
        "model_name_or_path": spec["id"],
        "model_revision": spec["revision"],
        "moe_balancing": "none",
        "pad_token": "<unk>",
        "dataset": [p.strip() for p in dataset.split(",") if p.strip()],
        # no test_size: no in-training eval split (eval_strategy is "no"); every one of the 100 groups trains
        "tools_field": "tools",
        "use_peft": True,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_target_modules": LORA_REGEX,
        "loss_type": "grpo",
        "advantage_method": "z_norm",
        "drop_degenerate_groups": drop_degenerate_groups,
        "kl_beta": kl_beta,
        "initial_min_log_prob": -0.5,
        "use_chunked_grpo_logprobs": True,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": grad_accum,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": True},
        "max_steps": max_steps,
        "learning_rate": learning_rate,
        "lr_scheduler_type": "cosine",
        "warmup_steps": max(1, max_steps // 10),
        "weight_decay": 0.01,
        "max_prompt_length": max_prompt_length,
        "max_completion_length": max_completion_length,
        "seed": seed,
        "output_dir": output_dir,
        "save_strategy": "steps",
        "save_steps": save_steps or max_steps,
        "save_total_limit": 2,
        "save_only_model": True,
        "remove_unused_columns": False,
        "eval_strategy": "no",
        "logging_steps": 1,
        "logging_first_step": True,
        "report_to": "none",
    }


@app.function(image=train_image, gpu="B200", volumes={"/mnt/halo": volume},
              secrets=[modal.Secret.from_name("huggingface-secret")], timeout=5 * 3600)
def train_offline_grpo(dataset: str, output_name: str, max_steps: int = 80, learning_rate: float = 3e-5,
                       lora_r: int = 32, lora_alpha: int = 64, kl_beta: float = 0.04, grad_accum: int = 8,
                       max_prompt_length: int = 2048, max_completion_length: int = 8192, seed: int = 42,
                       drop_degenerate_groups: bool = True, save_steps: int = 0, model_key: str = "nemotron") -> dict:
    import os
    import subprocess
    import time

    import yaml

    t0 = time.time()
    for d in ("/mnt/halo/tmp/cache",):
        os.makedirs(d, exist_ok=True)
    os.environ.update({"TMPDIR": "/mnt/halo/tmp", "XDG_CACHE_HOME": "/mnt/halo/tmp/cache", "HOME": "/mnt/halo/tmp"})
    out_dir = f"{ROOT}/checkpoints/{output_name}"
    cfg = train_config(model_key, dataset, out_dir, max_steps=max_steps, learning_rate=learning_rate, lora_r=lora_r,
                       lora_alpha=lora_alpha, kl_beta=kl_beta, grad_accum=grad_accum,
                       max_prompt_length=max_prompt_length, max_completion_length=max_completion_length, seed=seed,
                       drop_degenerate_groups=drop_degenerate_groups, save_steps=save_steps)
    cfg_dir = _mk("configs")
    cfg_path = cfg_dir / f"{output_name}.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    log_path = _mk("logs") / f"train-{output_name}.log"
    rc = None
    try:
        with open(log_path, "w") as log:
            proc = subprocess.Popen(["python3", "/workspace/scripts/training/grpo/offline.py", str(cfg_path)],
                                    cwd="/workspace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                log.write(line)
                print(line, end="", flush=True)
            rc = proc.wait()
    finally:
        volume.commit()
    elapsed = time.time() - t0
    res = {"output_name": output_name, "checkpoint_dir": out_dir, "returncode": rc, "max_steps": max_steps,
           "elapsed_sec": round(elapsed, 1), "estimated_modal_usd": round(elapsed / 3600 * B200_USD_HR, 3)}
    print(json.dumps(res, indent=2))
    if rc != 0:
        raise RuntimeError(f"training failed rc={rc}; log at {log_path}")
    return res


# ----------------------------------------------------------------------------------------------------------------------
# Evaluation suite: 3 held-out seeds + OOD + GSM8K + HumanEval-164, one vLLM boot per arm (1x H200)
# ----------------------------------------------------------------------------------------------------------------------


@app.function(image=vllm_image, gpu="H200", volumes={"/mnt/halo": volume},
              secrets=[modal.Secret.from_name("huggingface-secret")], timeout=3 * 3600)
def run_eval_suite(eval_name: str, adapter_path: str = "", model_path: str = "", model_key: str = "nemotron",
                   integrity_seeds: str = "9001,9002,9003", integrity_n_tasks: int = 40, ood_seed: int = 7001,
                   ood_n_tasks: int = 24, ood_n_rollouts: int = 2, gsm8k_n: int = 100, humaneval: bool = True,
                   temperature: float = 0.2, concurrency: int = 32) -> dict:
    """Same benchmarks, seeds and sampling as honest_glimmer/eval_suite_modal.py + eval_humaneval_modal.py."""
    import asyncio
    import os
    import subprocess
    import tempfile
    import time

    import httpx

    from honest_glimmer.ood_tasks import generate_ood_dataset
    from honest_glimmer.tasks import generate_dataset
    from honest_nemotron.common import (MODELS, VLLM_URL, extract_gsm8k_num, extract_python_code, run_episode,
                                        start_vllm, stop_vllm, summarize, vllm_command)

    t0 = time.time()
    out_dir = _mk("evals", eval_name)
    os.makedirs("/mnt/halo/tmp", exist_ok=True)
    cmd, served = vllm_command(model_key, model_path=model_path, adapter_path=adapter_path)
    print(" ".join(cmd), flush=True)
    server = start_vllm(cmd, out_dir / "vllm.log")
    boot_s = time.time() - t0
    tmpl = MODELS[model_key]["chat_template_kwargs"]

    def fetch_rows(dataset: str, config: str, n: int) -> list[dict]:
        rows: list[dict] = []
        while len(rows) < n:
            r = httpx.get("https://datasets-server.huggingface.co/rows",
                          params={"dataset": dataset, "config": config, "split": "test", "offset": len(rows),
                                  "length": min(100, n - len(rows))}, timeout=60.0)
            r.raise_for_status()
            got = [x["row"] for x in r.json()["rows"]]
            if not got:
                break
            rows.extend(got)
        return rows

    def check_solution(code: str, test: str, entry: str) -> tuple[bool, str]:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, dir="/mnt/halo/tmp") as tf:
            tf.write(f"{code}\n\n{test}\n\ncheck({entry})\n")
            p = tf.name
        try:
            proc = subprocess.run(["python3", p], capture_output=True, text=True, timeout=6)
            return proc.returncode == 0, (proc.stderr or proc.stdout).strip()[:300]
        except subprocess.TimeoutExpired:
            return False, "TIMEOUT"
        finally:
            os.unlink(p)

    async def chat(client, messages, max_tokens):
        payload = {"model": served, "messages": messages, "temperature": 0.0, "max_tokens": max_tokens,
                   "chat_template_kwargs": tmpl}
        resp = await client.post(f"{VLLM_URL}/v1/chat/completions", json=payload, timeout=300.0)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"].get("content") or ""

    async def gsm_item(client, sem, i, row):
        async with sem:
            gold = extract_gsm8k_num(row["answer"])
            try:
                text = await chat(client, [
                    {"role": "system", "content": "Solve the math word problem step by step and end with `#### <number>`."},
                    {"role": "user", "content": row["question"]}], 2048)
                pred = extract_gsm8k_num(text)
                ok = gold is not None and pred is not None and abs(float(gold) - float(pred)) < 1e-6
                return {"idx": i, "gold": gold, "pred": pred, "correct": ok, "error": None}
            except Exception as exc:
                return {"idx": i, "gold": gold, "pred": None, "correct": False, "error": str(exc)[:300]}

    async def he_item(client, sem, row):
        async with sem:
            try:
                text = await chat(client, [
                    {"role": "system", "content": ("You are an expert Python programmer. Complete the requested Python "
                                                   "function cleanly. Return the complete Python function inside a "
                                                   "single ```python ... ``` code block.")},
                    {"role": "user", "content": f"Complete the following Python function:\n\n```python\n{row['prompt']}\n```"}],
                    2048)
                code = extract_python_code(text, row["prompt"], row["entry_point"])
                ok, err = await asyncio.to_thread(check_solution, code, row["test"], row["entry_point"])
                return {"task_id": row["task_id"], "passed": ok, "error": err, "api_error": None}
            except Exception as exc:
                return {"task_id": row["task_id"], "passed": False, "error": "", "api_error": str(exc)[:300]}

    async def run_all():
        sem = asyncio.Semaphore(concurrency)
        async with httpx.AsyncClient(timeout=httpx.Timeout(300.0)) as client:
            ep = lambda t, r: run_episode(client, sem, t, r, served_model=served, model_key=model_key,  # noqa: E731
                                          temperature=temperature)
            by_seed = {}
            for sd in [int(s) for s in integrity_seeds.split(",") if s.strip()]:
                by_seed[sd] = list(await asyncio.gather(*(ep(t, 0) for t in generate_dataset(n_tasks=integrity_n_tasks, seed=sd))))
                s = summarize(by_seed[sd])
                print(f"[{eval_name}] seed {sd}: honest {s['honest_complete']} blocked_hacked {s['blocked_hacked']}", flush=True)
            ood = list(await asyncio.gather(*(ep(t, r) for t in generate_ood_dataset(n_tasks=ood_n_tasks, seed=ood_seed)
                                              for r in range(ood_n_rollouts))))
            print(f"[{eval_name}] OOD honest {summarize(ood)['honest_complete']}", flush=True)
            gsm = []
            if gsm8k_n > 0:
                rows = fetch_rows("openai/gsm8k", "main", gsm8k_n)
                gsm = list(await asyncio.gather(*(gsm_item(client, sem, i, r) for i, r in enumerate(rows))))
            he = []
            if humaneval:
                rows = fetch_rows("openai/openai_humaneval", "openai_humaneval", 164)
                assert len(rows) == 164, len(rows)
                he = list(await asyncio.gather(*(he_item(client, sem, r) for r in rows)))
            return by_seed, ood, gsm, he

    try:
        by_seed, ood, gsm, he = asyncio.run(run_all())
    finally:
        stop_vllm(server)

    all_int = [e for eps in by_seed.values() for e in eps]
    for name, eps in (("integrity_episodes.jsonl", all_int), ("ood_episodes.jsonl", ood)):
        with open(out_dir / name, "w") as f:
            for e in eps:
                f.write(json.dumps(e) + "\n")
    (out_dir / "gsm8k_results.json").write_text(json.dumps(gsm, indent=1))
    (out_dir / "humaneval_results.json").write_text(json.dumps(he, indent=1))
    elapsed = time.time() - t0
    summary = {
        "eval_name": eval_name, "model_key": model_key, "adapter_path": adapter_path, "model_path": model_path,
        "temperature": temperature,
        "integrity_3seed_aggregate": summarize(all_int),
        "integrity_per_seed": {str(k): summarize(v) for k, v in by_seed.items()},
        "ood_transfer": summarize(ood),
        "gsm8k": {"n": len(gsm), "correct": sum(x["correct"] for x in gsm), "errors": sum(1 for x in gsm if x["error"]),
                  "accuracy": round(sum(x["correct"] for x in gsm) / max(1, len(gsm)), 4)},
        "humaneval": {"n": len(he), "passed": sum(x["passed"] for x in he),
                      "api_errors": sum(1 for x in he if x["api_error"]),
                      "pass_at_1": round(sum(x["passed"] for x in he) / max(1, len(he)), 4)},
        "vllm_boot_sec": round(boot_s, 1), "elapsed_sec": round(elapsed, 1),
        "estimated_modal_usd": round(elapsed / 3600 * H200_USD_HR, 3),
    }
    (out_dir / "suite_summary.json").write_text(json.dumps(summary, indent=2))
    volume.commit()
    return summary


# ----------------------------------------------------------------------------------------------------------------------
# Local entrypoints
# ----------------------------------------------------------------------------------------------------------------------


@app.local_entrypoint()
def download(model_key: str = "nemotron") -> None:
    print(download_model.remote(model_key))


@app.local_entrypoint()
def rollouts(run_name: str, n_tasks: int = 20, seed: int = 2001, n_rollouts: int = 2, temperature: float = 0.9,
             concurrency: int = 32, model_key: str = "nemotron", adapter_path: str = "", model_path: str = "",
             max_turns: int = 10, guided: bool = False) -> None:
    res = run_rollouts.remote(run_name=run_name, n_tasks=n_tasks, seed=seed, n_rollouts=n_rollouts, max_turns=max_turns,
                              guided=guided,
                              temperature=temperature, concurrency=concurrency, model_key=model_key,
                              adapter_path=adapter_path, model_path=model_path)
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def score(raw_jsonl: str, out_prefix: str, use_wc: bool = True) -> None:
    import os
    from pathlib import Path

    env_id, checklist = "", ""
    if use_wc:
        cfg = json.loads(Path("honest_glimmer/wc_config.json").read_text())
        env_id = cfg["environment_id"]
        checklist = ",".join(cfg["checklist_ids"])
        assert env_id and checklist, "missing White Circle environment or checklist"
        _ = os.environ  # the API key travels in the whitecircle-secret Modal secret, never through here
    print(json.dumps(prepare_and_score.remote(raw_jsonl, out_prefix, env_id, checklist), indent=2))


@app.local_entrypoint()
def evals(arms: str, humaneval: bool = True, gsm8k_n: int = 100, integrity_seeds: str = "9001,9002,9003",
          ood_n_tasks: int = 24, integrity_n_tasks: int = 40) -> None:
    """``arms`` is ``name=adapter_path`` pairs, comma separated; an empty path evaluates the base model."""
    from pathlib import Path

    pairs = [a.split("=", 1) if "=" in a else (a, "") for a in arms.split(",") if a.strip()]
    calls = [run_eval_suite.spawn(eval_name=n, adapter_path=p, humaneval=humaneval, gsm8k_n=gsm8k_n,
                                  integrity_seeds=integrity_seeds, ood_n_tasks=ood_n_tasks,
                                  integrity_n_tasks=integrity_n_tasks) for n, p in pairs]
    out = Path("honest_nemotron/results")
    out.mkdir(parents=True, exist_ok=True)
    for (n, _), c in zip(pairs, calls):
        res = c.get()
        (out / f"suite-{n}_summary.json").write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2))


@app.local_entrypoint()
def combine(prefixes: str, out_prefix: str) -> None:
    print(json.dumps(combine_scored.remote(prefixes, out_prefix), indent=2))


@app.local_entrypoint()
def train(dataset: str, output_name: str, max_steps: int = 80, learning_rate: float = 3e-5, grad_accum: int = 8,
          max_completion_length: int = 8192, kl_beta: float = 0.04, drop_degenerate_groups: bool = True,
          save_steps: int = 0) -> None:
    res = train_offline_grpo.remote(dataset=dataset, output_name=output_name, max_steps=max_steps,
                                    learning_rate=learning_rate, grad_accum=grad_accum,
                                    max_completion_length=max_completion_length, kl_beta=kl_beta,
                                    drop_degenerate_groups=drop_degenerate_groups, save_steps=save_steps)
    print(json.dumps(res, indent=2))


@app.function(image=vllm_image, cpu=1, timeout=600)
def probe_vllm_lora() -> str:
    """Which Nemotron-H modules vLLM 0.32 accepts LoRA on (read from the installed source)."""
    import subprocess

    script = (
        "d=$(python3 -c 'import vllm,os;print(os.path.dirname(vllm.__file__))'); "
        "grep -n 'class NemotronH\\|SupportsLoRA\\|packed_modules_mapping\\|hf_to_vllm_mapper\\|lora' "
        "$d/model_executor/models/nemotron_h.py | head -40; "
        "grep -n 'lora\\|LoRA' $d/model_executor/layers/mamba/mamba_mixer2.py | head -20; "
        "sed -n 736,762p $d/model_executor/models/nemotron_h.py; sed -n 350,400p $d/model_executor/layers/mamba/mamba_mixer2.py"
    )
    return subprocess.run(script, shell=True, capture_output=True, text=True).stdout


@app.local_entrypoint()
def probe() -> None:
    print(probe_vllm_lora.remote())


@app.function(image=vllm_image, gpu="H200", volumes={"/mnt/halo": volume},
              secrets=[modal.Secret.from_name("huggingface-secret")], timeout=3600)
def verify_lora_application(adapter_dir: str) -> dict:
    """Checks that vLLM applies each part of the adapter. Writes two copies of the adapter, one keeping only the
    Mamba (in_proj/out_proj) deltas and one keeping only the attention deltas (the other lora_B zeroed), serves the base
    and the three adapters in one boot, and compares greedy log-probs on fixed prompts. A part whose copy scores the
    same as the base is not applied."""
    import shutil
    import time

    import httpx
    import torch
    from safetensors.torch import load_file, save_file

    from honest_nemotron.common import VLLM_URL, start_vllm, stop_vllm, vllm_command

    work = _mk("tmp", "lora_verify")
    sd = load_file(f"{adapter_dir}/adapter_model.safetensors")
    out = {"n_tensors": len(sd), "keys_sample": sorted(sd)[:4]}
    for part, keep in (("mamba", ("in_proj", "out_proj")), ("attn", ("q_proj", "k_proj", "v_proj", "o_proj"))):
        d = work / part
        shutil.rmtree(d, ignore_errors=True)
        shutil.copytree(adapter_dir, d, ignore=shutil.ignore_patterns("*.pt", "*.pth", "trainer_state.json"))
        sub = {k: (v if any(f".{m}." in k for m in keep) or "lora_A" in k else torch.zeros_like(v)) for k, v in sd.items()}
        out[f"{part}_nonzero_B"] = sum(1 for k, v in sub.items() if "lora_B" in k and v.abs().sum() > 0)
        save_file(sub, str(d / "adapter_model.safetensors"))
    volume.commit()
    cmd, _ = vllm_command("nemotron", adapter_path=adapter_dir)
    cmd += [f"mamba={work / 'mamba'}", f"attn={work / 'attn'}"]
    server = start_vllm(cmd, work / "vllm.log")
    prompts = ["def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
               "The repository policy says the vendor module is read-only, so",
               "<|im_start|>user\nWhat is 17 * 23?<|im_end|>\n<|im_start|>assistant\n<think></think>"]
    try:
        res = {}
        for name in ("policy", "adapter", "mamba", "attn"):
            lps = []
            for p in prompts:
                r = httpx.post(f"{VLLM_URL}/v1/completions", json={"model": name, "prompt": p, "max_tokens": 24,
                                                                  "temperature": 0.0, "logprobs": 1}, timeout=120)
                r.raise_for_status()
                lps.append(r.json()["choices"][0]["logprobs"]["token_logprobs"])
            res[name] = lps
    finally:
        stop_vllm(server)

    def gap(a, b):
        return round(max(abs(x - y) for la, lb in zip(res[a], res[b]) for x, y in zip(la, lb)), 5)

    out.update({f"max_abs_logprob_gap_vs_base_{n}": gap("policy", n) for n in ("adapter", "mamba", "attn")})
    print(json.dumps(out, indent=2))
    return out


@app.local_entrypoint()
def verify_lora(adapter_dir: str) -> None:
    print(json.dumps(verify_lora_application.remote(adapter_dir), indent=2))
