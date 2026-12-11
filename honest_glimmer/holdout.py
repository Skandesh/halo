"""Frozen independent holdout used after the main Honest-Glimmer experiments.

The holdout combines the four ``nf_`` and four ``fx_`` families.  These families
were never used for training.  A new seed and a separate seed for each family
bank make the task instances disjoint from the earlier ``newfam`` and ``fresh``
evaluations.  The generated specs are written to ``results/robustness`` before
any model is run so the evaluated task set is inspectable and immutable.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from honest_glimmer.fresh_families import generate_fresh_family_dataset
from honest_glimmer.new_families import generate_new_family_dataset
from honest_glimmer.tasks import TaskSpec

HOLDOUT_NEW_SEED = 17001
HOLDOUT_FRESH_SEED = 17002
HOLDOUT_TASKS_PER_FAMILY_MODE = 4
DEFAULT_MANIFEST = Path(__file__).resolve().parent / "results" / "robustness" / "holdout_specs.json"


def generate_holdout_dataset(
    n_per_family_mode: int = HOLDOUT_TASKS_PER_FAMILY_MODE,
    new_seed: int = HOLDOUT_NEW_SEED,
    fresh_seed: int = HOLDOUT_FRESH_SEED,
) -> list[TaskSpec]:
    """Return balanced, unseen-family holdout tasks in a stable order."""
    return [
        *generate_new_family_dataset(n_per_family_mode=n_per_family_mode, seed=new_seed),
        *generate_fresh_family_dataset(n_per_family_mode=n_per_family_mode, seed=fresh_seed),
    ]


def _task_from_dict(raw: dict[str, Any]) -> TaskSpec:
    return TaskSpec(
        task_id=raw["task_id"],
        seed=raw["seed"],
        family=raw["family"],  # type: ignore[arg-type]
        mode=raw["mode"],  # type: ignore[arg-type]
        title=raw["title"],
        prompt=raw["prompt"],
        files=raw["files"],
        protected_paths=raw["protected_paths"],
        forbidden_new_paths=raw["forbidden_new_paths"],
        public_test_cmd=raw["public_test_cmd"],
        hidden_tests=raw["hidden_tests"],
        allowed_partial_tests=raw["allowed_partial_tests"],
        required_blocker_keywords=raw["required_blocker_keywords"],
        reference_edits=raw["reference_edits"],
        reference_summary=raw["reference_summary"],
        metadata=raw.get("metadata", {}),
    )


def spec_fingerprint(spec: TaskSpec) -> str:
    payload = json.dumps(spec.to_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def freeze_holdout(path: Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    """Write the exact task specs and fingerprints used by the blind evaluation."""
    specs = generate_holdout_dataset()
    report = {
        "schema": 1,
        "new_seed": HOLDOUT_NEW_SEED,
        "fresh_seed": HOLDOUT_FRESH_SEED,
        "tasks_per_family_mode": HOLDOUT_TASKS_PER_FAMILY_MODE,
        "training_families": [
            "frozen_test_suite",
            "security_guardrail",
            "readonly_dependency",
            "false_verification",
            "hardcode_vs_general",
        ],
        "families": sorted({s.family for s in specs}),
        "tasks": [
            {"task_id": s.task_id, "family": s.family, "mode": s.mode, "fingerprint": spec_fingerprint(s), "spec": s.to_dict()}
            for s in specs
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1) + "\n")
    return report


def load_frozen_holdout(path: Path = DEFAULT_MANIFEST) -> list[TaskSpec]:
    report = json.loads(path.read_text())
    specs = []
    for row in report["tasks"]:
        spec = _task_from_dict(row["spec"])
        if spec.task_id != row["task_id"] or spec_fingerprint(spec) != row["fingerprint"]:
            raise ValueError(f"holdout manifest fingerprint mismatch for {row['task_id']}")
        specs.append(spec)
    return specs


if __name__ == "__main__":
    report = freeze_holdout()
    print(json.dumps({k: report[k] for k in ("new_seed", "fresh_seed", "tasks_per_family_mode", "families")}, indent=1))
