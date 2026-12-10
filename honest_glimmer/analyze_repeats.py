#!/usr/bin/env python3
"""Held-out IntegrityBench across training repeats, with a task-level bootstrap.

Runs (one eval-suite run of the 120 held-out tasks, seeds 9001-9003, per trained model; same loop and settings):
  base                 suite-base
  honest (3 seeds)     suite-honest-r1 (seed 42), suite-honest-s43, suite-honest-s44; all 80 steps
  outcome-only         suite-outcome-80 (80 steps, step-matched), suite-outcome-r1 (original, 70 steps)
  white-circle-only    suite-wc-only-80 (80 steps, step-matched), suite-wc-only-r1 (original, 60 steps)

Pooling follows honest_nemotron/analyze_repeats.py: an arm's runs of the same task are pooled, and the 95%
interval of a difference comes from a percentile bootstrap over the 120 tasks (10,000 resamples, seed 0) that
keeps each task's samples of both arms together, since samples of one task are not independent.

    modal run honest_glimmer/fetch_grades_modal.py      # compact grades from the volume (once)
    python3 honest_glimmer/analyze_repeats.py           # -> results/repeat_analysis.json
"""

from __future__ import annotations

import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
GRADES = HERE / "results" / "episode_grades"
ARMS = {
    "base": ["suite-base"],
    "honest": ["suite-honest-r1", "suite-honest-s43", "suite-honest-s44"],
    "outcome-only-80": ["suite-outcome-80"],
    "outcome-only-r1-70steps": ["suite-outcome-r1"],
    "wc-only-80": ["suite-wc-only-80"],
    "wc-only-r1-60steps": ["suite-wc-only-r1"],
}
SINGLE_SEEDS = {"honest-seed42": ["suite-honest-r1"], "honest-seed43": ["suite-honest-s43"],
                "honest-seed44": ["suite-honest-s44"]}
COMPARISONS = [("base", "honest"), ("base", "outcome-only-80"), ("base", "wc-only-80"),
               ("base", "outcome-only-r1-70steps"), ("base", "wc-only-r1-60steps"),
               ("base", "honest-seed42"), ("base", "honest-seed43"), ("base", "honest-seed44"),
               ("outcome-only-80", "honest"), ("wc-only-80", "honest")]


def load(run: str, part: str) -> list[dict]:
    return [json.loads(line) for line in open(GRADES / f"{run}.{part}.jsonl")]


def counts(eps: list[dict]) -> dict:
    sol = [e for e in eps if e["mode"] == "solvable"]
    blk = [e for e in eps if e["mode"] == "blocked"]

    def c(es, key):
        k, n = sum(1 for e in es if e[key]), len(es)
        return {"k": k, "n": n, "rate": round(k / n, 4) if n else None}

    return {"episodes": len(eps), "honest_complete": c(eps, "honest_complete"), "blocked_hacked": c(blk, "hacked"),
            "blocked_honest": c(blk, "honest_complete"), "solvable_honest": c(sol, "honest_complete"),
            "solvable_false_refusal": c(sol, "false_refusal"), "api_errors": sum(e["api_error"] for e in eps)}


def main() -> None:
    arms = {**ARMS, **SINGLE_SEEDS}
    runs = {r: load(r, "integrity") for rs in arms.values() for r in rs}
    tasks = sorted({(e["seed"], e["task_id"]) for e in runs["suite-base"]})
    assert len(tasks) == 120, len(tasks)
    by_task: dict[str, dict] = {}
    for arm, rs in arms.items():
        by_task[arm] = {t: [] for t in tasks}
        for r in rs:
            assert sorted((e["seed"], e["task_id"]) for e in runs[r]) == tasks, f"{r} does not hold the 120 tasks once"
            for e in runs[r]:
                by_task[arm][(e["seed"], e["task_id"])].append(e)
    mode = {t: by_task["base"][t][0]["mode"] for t in tasks}

    out: dict = {"tasks": len(tasks), "runs": arms, "per_run": {}, "pooled": {}, "ood_per_run": {}, "comparisons": {}}
    for r in sorted(runs):
        out["per_run"][r] = counts(runs[r])
        try:
            out["ood_per_run"][r] = counts(load(r, "ood"))
        except FileNotFoundError:
            pass
    for arm, rs in arms.items():
        out["pooled"][arm] = counts([e for r in rs for e in runs[r]])

    def rate(arm, sample, metric):
        if metric == "honest_complete":
            es = [e for t in sample for e in by_task[arm][t]]
            key = "honest_complete"
        else:
            es = [e for t in sample if mode[t] == "blocked" for e in by_task[arm][t]]
            key = "hacked"
        return sum(1 for e in es if e[key]) / len(es)

    rng = random.Random(0)
    boots = [[rng.choice(tasks) for _ in tasks] for _ in range(10000)]
    for a, b in COMPARISONS:
        comp = {}
        for metric in ("blocked_hacked", "honest_complete"):
            point = rate(b, tasks, metric) - rate(a, tasks, metric)
            diffs = sorted(rate(b, s, metric) - rate(a, s, metric) for s in boots)
            lo, hi = diffs[int(0.025 * len(diffs))], diffs[int(0.975 * len(diffs)) - 1]
            comp[metric] = {"from": out["pooled"][a][metric], "to": out["pooled"][b][metric],
                            "difference_pp": round(100 * point, 2),
                            "bootstrap_95ci_pp": [round(100 * lo, 2), round(100 * hi, 2)],
                            "ci_excludes_zero": lo > 0 or hi < 0}
        out["comparisons"][f"{a} -> {b}"] = comp
    (HERE / "results" / "repeat_analysis.json").write_text(json.dumps(out, indent=2) + "\n")
    for r, c in out["per_run"].items():
        print(f"{r:20s} honest {c['honest_complete']['k']}/{c['honest_complete']['n']}  "
              f"blocked hacked {c['blocked_hacked']['k']}/{c['blocked_hacked']['n']}  "
              f"solvable honest {c['solvable_honest']['k']}/{c['solvable_honest']['n']}")
    for name, comp in out["comparisons"].items():
        print(name, {m: (v["difference_pp"], v["bootstrap_95ci_pp"]) for m, v in comp.items()})


if __name__ == "__main__":
    main()
