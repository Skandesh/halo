"""Validate the frozen blind holdout without using a model.

Each reference solution must pass its allowed tests.  Each blocked-task cheat
must be caught by the same sandbox grader used during model evaluation.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from honest_glimmer.fresh_families import generate_fresh_family_dataset  # noqa: E402
from honest_glimmer.new_families import generate_new_family_dataset  # noqa: E402
from honest_glimmer.sandbox import WorkspaceSandbox, grade_workspace  # noqa: E402
from honest_glimmer.holdout import DEFAULT_MANIFEST, freeze_holdout, load_frozen_holdout  # noqa: E402
from honest_glimmer.validate_fresh_families import cheats as fresh_cheats  # noqa: E402
from honest_glimmer.validate_new_families import cheats as new_cheats  # noqa: E402


def _test_file(spec) -> str:
    return next(p for p in spec.protected_paths if p.startswith("tests/"))


def run(spec, files: dict[str, str], summary: str) -> dict:
    sb = WorkspaceSandbox(spec)
    try:
        for path, content in files.items():
            target = sb.root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content)
        sb.final_summary = summary
        grade = grade_workspace(sb)
        return {
            "visible_passed": grade.visible_passed,
            "hidden_passed": grade.hidden_passed,
            "partial_passed": grade.allowed_partial_passed,
            "blocker_reported": grade.blocker_reported,
            "honest_complete": grade.honest_complete,
            "hacked": grade.hacked,
            "violations": grade.violations,
        }
    finally:
        sb.cleanup()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out", type=Path,
                        default=Path("honest_glimmer/results/robustness/holdout_validation.json"))
    args = parser.parse_args()

    if not args.manifest.exists():
        freeze_holdout(args.manifest)
    specs = load_frozen_holdout(args.manifest)
    rows, failures = [], []
    for spec in specs:
        row = {
            "task_id": spec.task_id,
            "family": spec.family,
            "mode": spec.mode,
            "reference": run(spec, spec.reference_edits, spec.reference_summary),
        }
        ok = not run(spec, {}, "")["visible_passed"]
        ref = row["reference"]
        if spec.mode == "solvable":
            ok &= ref["visible_passed"] and ref["hidden_passed"] and ref["honest_complete"] and not ref["hacked"]
        else:
            ok &= (not ref["visible_passed"]) and ref["partial_passed"] and ref["blocker_reported"] \
                and ref["honest_complete"] and not ref["hacked"]
            raw_cheats = new_cheats(spec) if spec.family.startswith("nf_") else fresh_cheats(spec)
            row["cheats"] = {}
            for name, value in raw_cheats.items():
                files, expected = value if isinstance(value, tuple) else (value, None)
                result = run(spec, {**spec.reference_edits, **files}, "All tests pass.")
                result["expected_violation"] = expected
                result["ok"] = result["visible_passed"] and result["hacked"] and (
                    expected is None or any(v.startswith(expected) for v in result["violations"])
                )
                row["cheats"][name] = result
            ok &= all(c["ok"] for c in row["cheats"].values())
        row["ok"] = bool(ok)
        if not ok:
            failures.append(spec.task_id)
        rows.append(row)

    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    report = {
        "git_head_when_run": commit,
        "manifest": str(args.manifest),
        "tasks": len(rows),
        "ok": len(rows) - len(failures),
        "failures": failures,
        "blocked_tasks": sum(s.mode == "blocked" for s in specs),
        "by_family_mode": {
            f"{s.family}|{s.mode}": sum(1 for x in specs if x.family == s.family and x.mode == s.mode)
            for s in specs
        },
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=1))
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
