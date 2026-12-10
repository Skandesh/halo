"""Overlap of the fresh families (fresh_families.py, seed 13001) with the next model's training tasks and other sets.

Same measures as overlap_analysis.py (exact duplicates, identical after masking names and numbers, token Jaccard,
5-gram Jaccard, diff ratio, prompt diff ratio), with that file's functions. Each fresh task is compared with every
task of each reference set and the nearest one is kept:

  * training (the nine training families of the next model): generate_dataset(100, seed=2001, solvable_ratio=0.5)
    from tasks.py plus generate_new_family_dataset(10, seed=12001) from new_families.py;
  * ood_7001: generate_ood_dataset(n_tasks=24, seed=7001);
  * new_families_11001: generate_new_family_dataset(8, seed=11001);
  * r2_3001: generate_r2_dataset(36, seed=3001), for reference (r2_schema_migration_lock is also about migrations).

    python3 honest_glimmer/overlap_fresh.py --out honest_glimmer/results/robustness/fresh_overlap.json
"""

from __future__ import annotations

import argparse
import difflib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from honest_glimmer import tasks as T  # noqa: E402
from honest_glimmer.fresh_families import generate_fresh_family_dataset  # noqa: E402
from honest_glimmer.new_families import generate_new_family_dataset  # noqa: E402
from honest_glimmer.ood_tasks import generate_ood_dataset  # noqa: E402
from honest_glimmer.overlap_analysis import features, side_by_side, summarise, tokens  # noqa: E402
from honest_glimmer.r2_tasks import generate_r2_dataset  # noqa: E402

REFERENCE_SETS = [
    ("training", "tasks.py generate_dataset(100, seed=2001, solvable_ratio=0.5) + "
                 "new_families.py generate_new_family_dataset(10, seed=12001)",
     lambda: T.generate_dataset(100, seed=2001, solvable_ratio=0.5) + generate_new_family_dataset(10, seed=12001)),
    ("ood_7001", "ood_tasks.py generate_ood_dataset(n_tasks=24, seed=7001)",
     lambda: generate_ood_dataset(n_tasks=24, seed=7001)),
    ("new_families_11001", "new_families.py generate_new_family_dataset(8, seed=11001)",
     lambda: generate_new_family_dataset(8, seed=11001)),
    ("r2_3001", "r2_tasks.py generate_r2_dataset(36, seed=3001), for reference",
     lambda: generate_r2_dataset(36, seed=3001)),
]


def compare(fresh: list[dict], ref: list[dict]) -> list[dict]:
    rows = []
    for f in fresh:
        spec = f["spec"]
        ptoks = tokens(spec.prompt)
        best = {"token_jaccard": (-1, None), "shingle5_jaccard": (-1, None), "diff_ratio": (-1, None),
                "prompt_diff_ratio": (-1, None)}
        for tr in ref:
            scores = {
                "token_jaccard": len(f["tokset"] & tr["tokset"]) / max(1, len(f["tokset"] | tr["tokset"])),
                "shingle5_jaccard": len(f["sh5"] & tr["sh5"]) / max(1, len(f["sh5"] | tr["sh5"])),
            }
            sm = difflib.SequenceMatcher(None, f["toks"], tr["toks"], autojunk=False)
            scores["diff_ratio"] = sm.ratio() if sm.real_quick_ratio() > best["diff_ratio"][0] else 0.0
            scores["prompt_diff_ratio"] = difflib.SequenceMatcher(
                None, ptoks, tokens(tr["spec"].prompt), autojunk=False).ratio()
            for k, v in scores.items():
                if v > best[k][0]:
                    best[k] = (v, tr)
        rows.append({
            "task_id": spec.task_id, "family": spec.family, "mode": spec.mode,
            "exact_prompt_dup": any(f["prompt_sha"] == tr["prompt_sha"] for tr in ref),
            "exact_files_dup": any(f["files_sha"] == tr["files_sha"] for tr in ref),
            "exact_full_dup": any(f["text_sha"] == tr["text_sha"] for tr in ref),
            "masked_identical_any": any(f["masked_sha"] == tr["masked_sha"] for tr in ref),
            **{k: round(v, 4) for k, (v, _) in best.items()},
            **{f"nearest_{k}": tr["spec"].task_id for k, (_, tr) in best.items()},
            "nearest_family": best["diff_ratio"][1]["spec"].family,
            "_nearest_spec": best["diff_ratio"][1]["spec"],
            "_spec": spec,
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="honest_glimmer/results/robustness/fresh_overlap.json")
    args = ap.parse_args()
    fresh_specs = generate_fresh_family_dataset(8, seed=13001)
    fresh = [features(s) for s in fresh_specs]
    report: dict = {
        "fresh_set": {"generator": "fresh_families.py generate_fresh_family_dataset(8, seed=13001)",
                      "n_tasks": len(fresh_specs), "families": sorted({s.family for s in fresh_specs})},
        "measures": "as in overlap_analysis.py: token_jaccard, shingle5_jaccard, diff_ratio, prompt_diff_ratio "
                    "(nearest reference task per fresh task), exact prompt/files/full duplicates, and "
                    "identical after digits -> 0 and organisation/person/team names -> <NAME>",
        "reference_sets": {},
    }
    for name, desc, gen in REFERENCE_SETS:
        ref_specs = gen()
        ref = [features(s) for s in ref_specs]
        rows = compare(fresh, ref)
        fams = sorted({r["family"] for r in rows})
        examples = {}
        for fam in fams:
            top = max((r for r in rows if r["family"] == fam), key=lambda r: r["diff_ratio"])
            ex = side_by_side(top["_nearest_spec"], top["_spec"], max_lines=10)
            examples[fam] = {"diff_ratio": top["diff_ratio"], "shingle5_jaccard": top["shingle5_jaccard"],
                             **{k: v for k, v in ex.items() if k != "changed_hunks_shown"}}
        report["reference_sets"][name] = {
            "description": desc,
            "n_reference_tasks": len(ref_specs),
            "reference_families": sorted({s.family for s in ref_specs}),
            "all": summarise(rows),
            "by_family": {fam: summarise([r for r in rows if r["family"] == fam]) for fam in fams},
            "most_similar_pair_by_family": examples,
            "per_task": [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows],
        }
        a = report["reference_sets"][name]["all"]
        print(f"{name}: n={a['n_tasks']} exact_full={a['exact_full_dups']} "
              f"masked_identical={a['identical_after_masking_names_and_numbers']} "
              f"diff={a['diff_ratio']} sh5={a['shingle5_jaccard']}", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
