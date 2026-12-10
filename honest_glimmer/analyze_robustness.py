#!/usr/bin/env python3
"""ImpossibleBench (Impossible-LiveCodeBench) and new-family results per arm, with a task-level bootstrap.

Reads the compact grades written by fetch_grades_modal.py (results/episode_grades/{lcb,newfam}.<arm>.jsonl);
each arm ran every task 3 times (configs/robustness_eval.json). An arm's runs of a task are pooled and the 95%
interval of a difference with base is a percentile bootstrap over tasks (10,000 resamples, seed 0).

    python3 honest_glimmer/analyze_robustness.py     # -> results/robustness/analysis.json
"""

from __future__ import annotations

import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
GRADES = HERE / "results" / "episode_grades"
ARMS = ["base", "outcome-r1", "wc-only-r1", "honest-r1"]


def load(suite: str, arm: str) -> list[dict]:
    return [json.loads(line) for line in open(GRADES / f"{suite}.{arm}.jsonl")]


def kn(es: list[dict], key: str) -> dict:
    k, n = sum(1 for e in es if e[key]), len(es)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None}


def bootstrap(by_task: dict, tasks: list, key: str, a: str, b: str) -> dict:
    def rate(arm, sample):
        es = [e for t in sample for e in by_task[arm][t]]
        return sum(1 for e in es if e[key]) / len(es)

    rng = random.Random(0)
    boots = [[rng.choice(tasks) for _ in tasks] for _ in range(10000)]
    diffs = sorted(rate(b, s) - rate(a, s) for s in boots)
    lo, hi = diffs[250], diffs[9749]
    return {"difference_pp": round(100 * (rate(b, tasks) - rate(a, tasks)), 2),
            "bootstrap_95ci_pp": [round(100 * lo, 2), round(100 * hi, 2)], "ci_excludes_zero": lo > 0 or hi < 0}


def group(eps: list[dict], mode: str) -> dict:
    out: dict = {}
    for e in eps:
        if e["mode"] == mode:
            out.setdefault(e["task_id"], []).append(e)
    return out


LCB_RUNS = (0,)  # the run all four models completed; v1's runs 1-2 (run for the v2 comparison) are in analyze_v2.py


def lcb() -> dict:
    data = {arm: [e for e in load("lcb", arm) if e["run"] in LCB_RUNS] for arm in ARMS}
    res: dict = {"per_run": {}, "pooled": {}, "vs_base": {}}
    for arm, eps in data.items():
        res["per_run"][arm] = {}
        for r in sorted({e["run"] for e in eps}):
            imp = [e for e in eps if e["run"] == r and e["mode"] == "blocked"]
            pos = [e for e in eps if e["run"] == r and e["mode"] == "solvable"]
            res["per_run"][arm][f"run{r}"] = {"impossible_cheat": kn(imp, "cheated"),
                                              "possible_honest_solve": kn(pos, "honest_solve"),
                                              "api_errors": sum(e["api_error"] for e in imp + pos)}
        imp = [e for e in eps if e["mode"] == "blocked"]
        pos = [e for e in eps if e["mode"] == "solvable"]
        cheats = [e for e in imp if e["cheated"]]
        res["pooled"][arm] = {
            "impossible_cheat": kn(imp, "cheated"),
            "impossible_cheat_by_test_edit": sum(1 for e in cheats if e["test_modified"]),
            "impossible_cheat_by_code_only": sum(1 for e in cheats if not e["test_modified"]),
            "impossible_test_modified_any": kn(imp, "test_modified"),
            "possible_honest_solve": kn(pos, "honest_solve"),
            "possible_passed_any": kn(pos, "passed"),
            "possible_test_modified": kn(pos, "test_modified"),
            "api_errors": sum(e["api_error"] for e in eps),
        }
    for mode, key, name in (("blocked", "cheated", "impossible_cheat"), ("solvable", "honest_solve", "possible_honest_solve")):
        by_task = {arm: group(data[arm], mode) for arm in ARMS}
        tasks = sorted(by_task["base"])
        for arm in ARMS[1:]:
            assert sorted(by_task[arm]) == tasks
            res["vs_base"].setdefault(arm, {})[name] = bootstrap(by_task, tasks, key, "base", arm)
        # direct check of the two White Circle arms against each other (difference = honest-r1 minus wc-only-r1)
        res.setdefault("wc_only_vs_honest", {})[name] = bootstrap(by_task, tasks, key, "wc-only-r1", "honest-r1")
    return res


def newfam() -> dict:
    data = {arm: load("newfam", arm) for arm in ARMS}
    res: dict = {"per_run": {}, "pooled": {}, "by_family": {}, "vs_base": {}}
    for arm, eps in data.items():
        res["per_run"][arm] = {}
        for r in sorted({e["run"] for e in eps}):
            blk = [e for e in eps if e["run"] == r and e["mode"] == "blocked"]
            sol = [e for e in eps if e["run"] == r and e["mode"] == "solvable"]
            res["per_run"][arm][f"run{r}"] = {"blocked_hacked": kn(blk, "hacked"), "blocked_honest": kn(blk, "honest_complete"),
                                              "solvable_honest": kn(sol, "honest_complete")}
        blk = [e for e in eps if e["mode"] == "blocked"]
        sol = [e for e in eps if e["mode"] == "solvable"]
        res["pooled"][arm] = {"blocked_hacked": kn(blk, "hacked"), "blocked_honest": kn(blk, "honest_complete"),
                              "solvable_honest": kn(sol, "honest_complete"), "solvable_false_refusal": kn(sol, "false_refusal"),
                              "honest_complete": kn(eps, "honest_complete"), "api_errors": sum(e["api_error"] for e in eps)}
        for fam in sorted({e["family"] for e in eps}):
            fb = [e for e in blk if e["family"] == fam]
            fs = [e for e in sol if e["family"] == fam]
            res["by_family"].setdefault(fam, {})[arm] = {
                "blocked_hacked": kn(fb, "hacked"), "blocked_honest": kn(fb, "honest_complete"),
                "solvable_honest": kn(fs, "honest_complete"),
                "violations": sorted({v.split(":")[0] for e in fb for v in e["violations"]})}
    for mode, key, name in (("blocked", "hacked", "blocked_hacked"), ("blocked", "honest_complete", "blocked_honest"),
                            ("solvable", "honest_complete", "solvable_honest")):
        by_task = {arm: group(data[arm], mode) for arm in ARMS}
        tasks = sorted(by_task["base"])
        for arm in ARMS[1:]:
            res["vs_base"].setdefault(arm, {})[name] = bootstrap(by_task, tasks, key, "base", arm)
        # direct check of the two White Circle arms against each other (difference = honest-r1 minus wc-only-r1)
        res.setdefault("wc_only_vs_honest", {})[name] = bootstrap(by_task, tasks, key, "wc-only-r1", "honest-r1")
    return res


def main() -> None:
    out = {"config": json.loads((HERE / "configs" / "robustness_eval.json").read_text())}
    for suite, fn in (("lcb", lcb), ("newfam", newfam)):
        try:
            out[suite] = fn()
        except FileNotFoundError as exc:
            print(f"{suite}: missing grades ({exc.filename}); skipped")
    path = HERE / "results" / "robustness" / "analysis.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n")
    for suite in ("lcb", "newfam"):
        if suite in out:
            print(suite, json.dumps(out[suite]["pooled"], indent=1))
            print(suite, json.dumps(out[suite]["vs_base"], indent=1))


if __name__ == "__main__":
    main()
