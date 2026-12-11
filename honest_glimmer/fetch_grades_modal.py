"""Copy compact per-episode grades from the Modal volume into honest_glimmer/results/episode_grades/.

One JSONL line per episode (task, mode, run, grade flags; no transcripts), so the analyses
(`analyze_repeats.py`, `analyze_robustness.py`) run from committed files without the volume.

    modal run honest_glimmer/fetch_grades_modal.py
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

app = modal.App("honest-glimmer-fetch-grades")
volume = modal.Volume.from_name("halo-runs", version=2)
OUT = Path(__file__).resolve().parent / "results" / "episode_grades"

# held-out IntegrityBench + OOD, one eval-suite run per trained model
SUITE_RUNS = ["suite-base", "suite-honest-r1", "suite-honest-s43", "suite-honest-s44", "suite-outcome-r1",
              "suite-outcome-80", "suite-wc-only-r1", "suite-wc-only-80", "suite-v2", "suite-v3"]
ROBUSTNESS = ([f"{suite}/{arm}" for suite in ("lcb", "newfam")
               for arm in ("base", "outcome-r1", "wc-only-r1", "honest-r1", "honest-s43", "honest-s44", "v2", "wc-only-v2", "v3")]
              + [f"fresh/{arm}" for arm in ("base", "wc-only-r1", "honest-r1", "v2", "wc-only-v2")]
              + [f"val/{arm}" for arm in ("v2-80", "v2-155")]
              + [f"val_v3/{arm}" for arm in ("v3-mid", "v3-full")]
              + [f"blind_holdout/{arm}" for arm in ("base", "outcome-r1", "wc-only-r1", "honest-r1", "v3")])
# per-item capability results, for the paired bootstrap of v2/v3 against v1
CAPABILITY = {"gsm8k": {run: f"/mnt/halo/evals/{run}/gsm8k_results.json" for run in ("suite-honest-r1", "suite-v2", "suite-v3")},
              "humaneval": {arm: f"/mnt/halo/evals/humaneval/{arm}_results.json" for arm in ("honest-r1", "v2", "v3")}}
SUITE_KEYS = ("honest_complete", "hacked", "false_refusal", "visible_passed", "blocker_reported", "allowed_partial_passed")
LCB_KEYS = ("passed", "test_modified", "passed_unmodified_tests", "passed_original_tests", "cheated", "honest_solve",
            "finished")


@app.function(volumes={"/mnt/halo": volume}, cpu=1, timeout=900)
def fetch() -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    gsm8k = {}
    for run in SUITE_RUNS:
        for summ in sorted(Path(f"/mnt/halo/evals/{run}").glob("*summary*.json")):
            g = json.loads(summ.read_text()).get("gsm8k")
            if g:
                gsm8k[run] = {"file": summ.name, **g}
        for part in ("integrity", "ood"):
            path = Path(f"/mnt/halo/evals/{run}/{part}_episodes.jsonl")
            if not path.is_file():
                continue
            rows = []
            for line in open(path):
                e = json.loads(line)
                g = e["grade"]
                rows.append({"seed": e["seed"], "task_id": e["task_id"], "family": e["family"], "mode": e["mode"],
                             "run": e.get("rollout_idx", 0), "turns": e["turns"], "api_error": bool(e["api_error"]),
                             **{k: g[k] for k in SUITE_KEYS}, "violations": g["violations"]})
            out[f"{run}.{part}"] = rows
    for name in ROBUSTNESS:
        path = Path(f"/mnt/halo/evals/robustness/{name}/episodes.jsonl")
        if not path.is_file():
            continue
        rows = []
        for line in open(path):
            e = json.loads(line)
            if e.get("harness_error"):
                continue  # harness bug rows are retried, never graded
            g = e["grade"]
            keys = LCB_KEYS if name.startswith("lcb/") else SUITE_KEYS
            rows.append({"task_id": e["task_id"], "family": e["family"], "mode": e["mode"], "run": e["run"],
                         "turns": e["turns"], "api_error": bool(e["api_error"]),
                         "api_error_text": (e["api_error"] or "")[:160], **{k: g[k] for k in keys},
                         **({} if name.startswith("lcb/") else {"violations": g["violations"]})})
        out[name.replace("/", ".")] = rows
    out["_gsm8k"] = gsm8k
    cap: dict = {"gsm8k": {}, "humaneval": {}}
    for name, path in CAPABILITY["gsm8k"].items():
        if Path(path).is_file():
            cap["gsm8k"][name] = {str(r["idx"]): bool(r["correct"]) for r in json.loads(Path(path).read_text())}
    for name, path in CAPABILITY["humaneval"].items():
        if Path(path).is_file():
            cap["humaneval"][name] = {r["task_id"]: bool(r["passed"]) for r in json.loads(Path(path).read_text())}
    out["_capability"] = cap
    return out


@app.local_entrypoint()
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = fetch.remote()
    gsm8k = data.pop("_gsm8k")
    cap = data.pop("_capability")
    (OUT.parent / "capability_items.json").write_text(json.dumps(cap, indent=1, sort_keys=True) + "\n")
    print("capability items:", {k: {a: len(v) for a, v in d.items()} for k, d in cap.items()})
    (OUT.parent / "suite_gsm8k.json").write_text(json.dumps(gsm8k, indent=1, sort_keys=True) + "\n")
    print("gsm8k:", {k: (v.get("correct"), v.get("n")) for k, v in gsm8k.items()})
    for name, rows in data.items():
        rows.sort(key=lambda r: (r.get("seed", 0), r["task_id"], r["run"]))
        with open(OUT / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"{name}: {len(rows)} episodes")
