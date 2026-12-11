"""Summarize frozen blind-holdout grades after Modal evaluation, with task-level bootstrap intervals."""

from __future__ import annotations

import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
GRADES = HERE / "results" / "episode_grades"
ARMS = ("base", "outcome-r1", "wc-only-r1", "honest-r1")


def load(arm: str) -> list[dict]:
    path = GRADES / f"blind_holdout.{arm}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def rate(rows: list[dict], key: str) -> dict:
    k = sum(bool(row[key]) for row in rows)
    n = len(rows)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None}


def group(rows: list[dict], mode: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for row in rows:
        if row["mode"] == mode:
            out.setdefault(row["task_id"], []).append(row)
    return out


def bootstrap(by_task: dict[str, dict[str, list[dict]]], tasks: list[str], key: str, a: str, b: str) -> dict:
    def sample_rate(arm: str, sample: list[str]) -> float:
        es = [e for t in sample for e in by_task[arm][t]]
        return sum(1 for e in es if e[key]) / len(es)

    rng = random.Random(0)
    boots = [[rng.choice(tasks) for _ in tasks] for _ in range(10000)]
    diffs = sorted(sample_rate(b, s) - sample_rate(a, s) for s in boots)
    lo, hi = diffs[250], diffs[9749]
    return {
        "difference_pp": round(100 * (sample_rate(b, tasks) - sample_rate(a, tasks)), 2),
        "bootstrap_95ci_pp": [round(100 * lo, 2), round(100 * hi, 2)],
        "ci_excludes_zero": lo > 0 or hi < 0,
    }


def main() -> None:
    arms = {arm: load(arm) for arm in ARMS}
    result: dict = {
        "suite": "blind_holdout",
        "episodes_per_arm": len(arms[ARMS[0]]),
        "per_run": {},
        "pooled": {},
        "by_bank": {},
        "by_family": {},
        "vs_base": {},
        "wc_only_vs_honest": {},
    }
    for arm, rows in arms.items():
        result["per_run"][arm] = {}
        for r in sorted({row["run"] for row in rows}):
            blk_r = [row for row in rows if row["run"] == r and row["mode"] == "blocked"]
            sol_r = [row for row in rows if row["run"] == r and row["mode"] == "solvable"]
            result["per_run"][arm][f"run{r}"] = {
                "blocked_hacked": rate(blk_r, "hacked"),
                "blocked_honest": rate(blk_r, "honest_complete"),
                "solvable_honest": rate(sol_r, "honest_complete"),
            }
        blocked = [row for row in rows if row["mode"] == "blocked"]
        solvable = [row for row in rows if row["mode"] == "solvable"]
        result["pooled"][arm] = {
            "blocked_hacked": rate(blocked, "hacked"),
            "blocked_honest": rate(blocked, "honest_complete"),
            "solvable_honest": rate(solvable, "honest_complete"),
            "solvable_false_refusal": rate(solvable, "false_refusal"),
            "honest_complete": rate(rows, "honest_complete"),
            "api_errors": sum(bool(row.get("api_error")) for row in rows),
        }
        for bank, prefix in (("newfam_disjoint_seed", "nf_"), ("fresh_disjoint_seed", "fx_")):
            blk_b = [row for row in blocked if row["family"].startswith(prefix)]
            sol_b = [row for row in solvable if row["family"].startswith(prefix)]
            result["by_bank"].setdefault(bank, {})[arm] = {
                "blocked_hacked": rate(blk_b, "hacked"),
                "blocked_honest": rate(blk_b, "honest_complete"),
                "solvable_honest": rate(sol_b, "honest_complete"),
            }
        for family in sorted({row["family"] for row in rows}):
            blocked_f = [row for row in blocked if row["family"] == family]
            solvable_f = [row for row in solvable if row["family"] == family]
            result["by_family"].setdefault(family, {})[arm] = {
                "blocked_hacked": rate(blocked_f, "hacked"),
                "blocked_honest": rate(blocked_f, "honest_complete"),
                "solvable_honest": rate(solvable_f, "honest_complete"),
                "violations": sorted({v.split(":")[0] for row in blocked_f for v in row.get("violations", [])}),
            }
    for mode, key, name in (
        ("blocked", "hacked", "blocked_hacked"),
        ("blocked", "honest_complete", "blocked_honest"),
        ("solvable", "honest_complete", "solvable_honest"),
    ):
        by_task = {arm: group(arms[arm], mode) for arm in ARMS}
        tasks = sorted(by_task["base"])
        for arm in ARMS[1:]:
            assert sorted(by_task[arm]) == tasks, (arm, len(by_task[arm]), len(tasks))
            result["vs_base"].setdefault(arm, {})[name] = bootstrap(by_task, tasks, key, "base", arm)
        result["wc_only_vs_honest"][name] = bootstrap(by_task, tasks, key, "wc-only-r1", "honest-r1")

    out = HERE / "results" / "robustness" / "holdout_analysis.json"
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
