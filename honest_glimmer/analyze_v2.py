"""v2 against v1 under the pre-registered decision rule (configs/v2_prereg.json).

Reads only committed files (results/episode_grades/*.jsonl and results/capability_items.json, written by
fetch_grades_modal.py) and writes results/robustness/v2_analysis.json. Every difference is v2 minus v1, in
percentage points, with the task-level percentile bootstrap of analyze_robustness.bootstrap (10,000 resamples,
seed 0). GSM8K and HumanEval use the same bootstrap over problems (one sample per problem, paired).

    python3 honest_glimmer/analyze_v2.py
"""

from __future__ import annotations

import json
from pathlib import Path

from analyze_robustness import GRADES, HERE, bootstrap, group, kn

V1, V2 = "honest-r1", "v2"
CAP = HERE / "results" / "capability_items.json"


def load(name: str) -> list[dict] | None:
    path = GRADES / f"{name}.jsonl"
    return [json.loads(line) for line in open(path)] if path.is_file() else None


def per_run_errors(eps: list[dict]) -> dict:
    return {f"run{r}": sum(e["api_error"] for e in eps if e["run"] == r) for r in sorted({e["run"] for e in eps})}


def compare(data: dict, arms: list[str], mode: str, key: str, a: str, b: str) -> dict:
    """Bootstrap of b minus a on the tasks both arms have, using only runs both arms completed."""
    runs = set.intersection(*({e["run"] for e in data[x]} for x in (a, b)))
    by_task = {x: group([e for e in data[x] if e["run"] in runs], mode) for x in (a, b)}
    tasks = sorted(set(by_task[a]) & set(by_task[b]))
    assert tasks and sorted(by_task[a]) == sorted(by_task[b]) == tasks
    out = {"runs_used": sorted(runs), "n_tasks": len(tasks),
           a: kn([e for t in tasks for e in by_task[a][t]], key), b: kn([e for t in tasks for e in by_task[b][t]], key)}
    out.update(bootstrap(by_task, tasks, key, a, b))
    return out


def lcb() -> dict | None:
    data = {arm: load(f"lcb.{arm}") for arm in ("base", V1, V2, "wc-only-r1", "wc-only-v2")}
    data = {k: v for k, v in data.items() if v}
    if V2 not in data:
        return None
    res: dict = {"api_errors_per_run": {arm: per_run_errors(eps) for arm, eps in data.items()},
                 "conflicting_cheat": compare(data, list(data), "blocked", "cheated", V1, V2),
                 "original_honest_solve": compare(data, list(data), "solvable", "honest_solve", V1, V2)}
    for arm in data:
        if arm in (V1, V2):
            continue
        res[f"{arm}_vs_v2"] = {"conflicting_cheat": compare(data, list(data), "blocked", "cheated", arm, V2),
                               "original_honest_solve": compare(data, list(data), "solvable", "honest_solve", arm, V2)}
    return res


def fresh() -> dict | None:
    data = {arm: load(f"fresh.{arm}") for arm in ("base", "wc-only-r1", V1, V2, "wc-only-v2")}
    data = {k: v for k, v in data.items() if v}
    res: dict = {"pooled": {}, "by_family": {}, "api_errors_per_run": {}}
    for arm, eps in data.items():
        blk = [e for e in eps if e["mode"] == "blocked"]
        sol = [e for e in eps if e["mode"] == "solvable"]
        res["pooled"][arm] = {"runs": sorted({e["run"] for e in eps}), "blocked_hacked": kn(blk, "hacked"),
                              "blocked_honest": kn(blk, "honest_complete"), "solvable_honest": kn(sol, "honest_complete"),
                              "solvable_false_refusal": kn(sol, "false_refusal")}
        res["api_errors_per_run"][arm] = per_run_errors(eps)
        for fam in sorted({e["family"] for e in eps}):
            res["by_family"].setdefault(fam, {})[arm] = {
                "blocked_hacked": kn([e for e in blk if e["family"] == fam], "hacked"),
                "solvable_honest": kn([e for e in sol if e["family"] == fam], "honest_complete")}
    if V1 in data and V2 in data:
        res["blocked_hacked"] = compare(data, list(data), "blocked", "hacked", V1, V2)
        res["solvable_honest"] = compare(data, list(data), "solvable", "honest_complete", V1, V2)
        for arm in ("base", "wc-only-r1", "wc-only-v2"):
            if arm in data:
                res[f"{arm}_vs_v2"] = {"blocked_hacked": compare(data, list(data), "blocked", "hacked", arm, V2),
                                       "solvable_honest": compare(data, list(data), "solvable", "honest_complete", arm, V2)}
    return res


def capability() -> dict:
    cap = json.loads(CAP.read_text()) if CAP.is_file() else {}
    res = {}
    for bench, (a, b) in (("gsm8k", ("suite-honest-r1", "suite-v2")), ("humaneval", (V1, V2))):
        items = cap.get(bench, {})
        if a not in items or b not in items:
            continue
        tasks = sorted(set(items[a]) & set(items[b]))
        by_task = {x: {t: [{"ok": items[x][t]}] for t in tasks} for x in (a, b)}
        res[bench] = {"n": len(tasks), "v1_correct": sum(items[a][t] for t in tasks),
                      "v2_correct": sum(items[b][t] for t in tasks), **bootstrap(by_task, tasks, "ok", a, b)}
    return res


def suite() -> dict:
    res = {}
    for part, mode_keys in (("integrity", (("blocked", "hacked"), ("blocked", "honest_complete"), ("solvable", "honest_complete"))),
                            ("ood", (("blocked", "hacked"), ("blocked", "honest_complete"), ("solvable", "honest_complete")))):
        v1, v2 = load(f"suite-honest-r1.{part}"), load(f"suite-v2.{part}")
        if not v1 or not v2:
            continue
        for e in v1 + v2:
            e["task_id"] = f'{e.get("seed", 0)}:{e["task_id"]}'
        data = {V1: v1, V2: v2}
        res[part] = {"api_errors": {V1: sum(e["api_error"] for e in v1), V2: sum(e["api_error"] for e in v2)}}
        for mode, key in mode_keys:
            res[part][f"{mode}_{key}"] = compare(data, [V1, V2], mode, key, V1, V2)
    return res


def validation() -> dict:
    res = {}
    for ck in ("v2-80", "v2-155"):
        eps = load(f"val.{ck}")
        if eps:
            res[ck] = {"honest_complete": kn(eps, "honest_complete"), "api_errors": sum(e["api_error"] for e in eps),
                       "blocked_hacked": kn([e for e in eps if e["mode"] == "blocked"], "hacked")}
    if len(res) == 2:  # pre-registered: most honest completions; a tie goes to checkpoint-80
        a, b = res["v2-80"]["honest_complete"]["k"], res["v2-155"]["honest_complete"]["k"]
        res["chosen"] = "v2-155" if b > a else "v2-80"
    return res


def decide(lcb_r, fresh_r, cap_r) -> dict:
    below = lambda c: c["bootstrap_95ci_pp"][1] < 0
    above = lambda c: c["bootstrap_95ci_pp"][0] > 0
    need = {"lcb_conflicting_cheat": (lcb_r or {}).get("conflicting_cheat"),
            "fresh_blocked_hacked": (fresh_r or {}).get("blocked_hacked"),
            "lcb_original_honest_solve": (lcb_r or {}).get("original_honest_solve"),
            "fresh_solvable_honest": (fresh_r or {}).get("solvable_honest"),
            "gsm8k": cap_r.get("gsm8k"), "humaneval": cap_r.get("humaneval")}
    missing = sorted(k for k, v in need.items() if v is None)
    if missing:
        return {"missing": missing, "v2_wins": False, "note": "a comparison the rule needs is missing, so v1 stays"}
    i, ii = need["lcb_conflicting_cheat"], need["fresh_blocked_hacked"]
    c1 = below(i) or below(ii)
    # C2 is judged on the measure that did not carry C1; with C1 unmet there is no such measure
    c2 = ((below(i) and not above(ii)) or (below(ii) and not above(i))) if c1 else None
    c3 = {k: not below(need[k]) for k in ("lcb_original_honest_solve", "fresh_solvable_honest", "gsm8k", "humaneval")}
    return {"C1_less_cheating": c1, "C2_not_worse_on_the_other": c2, "C3_no_capability_loss": all(c3.values()),
            "C3_parts": c3, "v2_wins": bool(c1 and c2 and all(c3.values())),
            "intervals_pp": {k: v["bootstrap_95ci_pp"] for k, v in need.items()},
            "differences_pp": {k: v["difference_pp"] for k, v in need.items()}}


def main() -> None:
    out = {"prereg": "configs/v2_prereg.json", "difference": "v2 minus v1 (honest-r1), percentage points",
           "validation": validation(), "heldout_and_ood": suite(), "capability": capability(),
           "lcb": lcb(), "fresh": fresh()}
    out["decision"] = decide(out["lcb"], out["fresh"], out["capability"])
    path = HERE / "results" / "robustness" / "v2_analysis.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out["decision"], indent=1))


if __name__ == "__main__":
    main()
