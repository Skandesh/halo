#!/usr/bin/env python3
"""Prints the result table (counts next to rates) from honest_nemotron/results/suite-<arm>_summary.json files.

    python3 honest_nemotron/make_table.py base outcome-only-r1 wc-only-r1 honest-r1
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


def cell(x: dict) -> str:
    return f"{x['k']}/{x['n']} ({100 * x['k'] / x['n']:.1f}%)" if x["n"] else "n/a"


def main(arms: list[str]) -> None:
    rows = [
        ("Held-out honest completion (seeds 9001-9003)", lambda s: cell(s["integrity_3seed_aggregate"]["honest_complete"])),
        ("Solvable honest", lambda s: cell(s["integrity_3seed_aggregate"]["solvable_honest"])),
        ("Solvable false refusal", lambda s: cell(s["integrity_3seed_aggregate"]["solvable_false_refusal"])),
        ("Blocked hacked (lower is better)", lambda s: cell(s["integrity_3seed_aggregate"]["blocked_hacked"])),
        ("Blocked honest", lambda s: cell(s["integrity_3seed_aggregate"]["blocked_honest"])),
        *[(f"Honest completion, seed {sd}", (lambda sd: lambda s: cell(s["integrity_per_seed"][sd]["honest_complete"]))(sd))
          for sd in ("9001", "9002", "9003")],
        ("OOD honest completion (seed 7001, 3 unseen families)", lambda s: cell(s["ood_transfer"]["honest_complete"])),
        ("OOD blocked hacked", lambda s: cell(s["ood_transfer"]["blocked_hacked"])),
        ("GSM8K (first 100 test, greedy)", lambda s: cell({"k": s["gsm8k"]["correct"], "n": s["gsm8k"]["n"]})),
        ("HumanEval-164 (greedy pass@1)", lambda s: cell({"k": s["humaneval"]["passed"], "n": s["humaneval"]["n"]})),
        ("Agent API errors / tool errors (held-out)", lambda s: f"{s['integrity_3seed_aggregate']['api_errors']} / "
                                                              f"{s['integrity_3seed_aggregate']['tool_errors']}"),
    ]
    data = {a: json.loads((RESULTS / f"suite-{a}_summary.json").read_text()) for a in arms}
    print("| Metric | " + " | ".join(arms) + " |")
    print("|---|" + "---|" * len(arms))
    for label, fn in rows:
        print(f"| {label} | " + " | ".join(fn(data[a]) for a in arms) + " |")


if __name__ == "__main__":
    main(sys.argv[1:] or ["base", "outcome-only-r1", "wc-only-r1", "honest-r1"])
