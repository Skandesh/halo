"""Audit lexical, 5-gram, diff-ratio, and masked-duplicate overlap between v3 ct_* training tasks and every eval set."""

from __future__ import annotations

import difflib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from honest_glimmer.contrastive_tasks import generate_ct_dataset  # noqa: E402
from honest_glimmer.fresh_families import generate_fresh_family_dataset  # noqa: E402
from honest_glimmer.holdout import load_frozen_holdout  # noqa: E402
from honest_glimmer.new_families import generate_new_family_dataset  # noqa: E402
from honest_glimmer.ood_tasks import generate_ood_dataset  # noqa: E402
from honest_glimmer.overlap_analysis import dist, features, jaccard  # noqa: E402
from honest_glimmer.tasks import generate_dataset  # noqa: E402


def compare_bank(train_specs: list, eval_specs: list) -> dict:
    tr_f = [features(s) for s in train_specs]
    ev_f = [features(s) for s in eval_specs]
    tr_prompt = {f["prompt_sha"] for f in tr_f}
    tr_files = {f["files_sha"] for f in tr_f}
    tr_text = {f["text_sha"] for f in tr_f}
    tr_mask = {f["masked_sha"] for f in tr_f}

    j_tok, j_5g, diff_r = [], [], []
    for ef in ev_f:
        j_tok.append(max(jaccard(ef["tokset"], tf["tokset"]) for tf in tr_f))
        j_5g.append(max(jaccard(ef["sh5"], tf["sh5"]) for tf in tr_f))
        diff_r.append(max(difflib.SequenceMatcher(None, ef["toks"], tf["toks"]).ratio() for tf in tr_f))

    return {
        "n_eval_tasks": len(ev_f),
        "exact_prompt_dups": sum(f["prompt_sha"] in tr_prompt for f in ev_f),
        "exact_files_dups": sum(f["files_sha"] in tr_files for f in ev_f),
        "exact_full_dups": sum(f["text_sha"] in tr_text for f in ev_f),
        "identical_after_masking_names_and_numbers": sum(f["masked_sha"] in tr_mask for f in ev_f),
        "token_jaccard": dist(j_tok),
        "shingle_5gram_jaccard": dist(j_5g),
        "diff_ratio": dist(diff_r),
    }


def main() -> None:
    ct_train = generate_ct_dataset(n_per_family_mode=8, seed=21001)
    v1_train = generate_dataset(100, seed=2001)
    combined_train = v1_train + ct_train

    eval_banks = {
        "ood_7001": generate_ood_dataset(n_tasks=24, seed=7001),
        "new_families_11001": generate_new_family_dataset(8, seed=11001),
        "fresh_families_13001": generate_fresh_family_dataset(8, seed=13001),
        "blind_holdout_17001_17002": load_frozen_holdout(),
        "heldout_9001_9003": (
            generate_dataset(40, seed=9001)
            + generate_dataset(40, seed=9002)
            + generate_dataset(40, seed=9003)
        ),
    }
    report = {
        "ct_train_only_vs_evals": {name: compare_bank(ct_train, specs) for name, specs in eval_banks.items()},
        "v3_combined_train_vs_unseen_evals": {
            name: compare_bank(combined_train, specs)
            for name, specs in eval_banks.items()
            if name != "heldout_9001_9003"
        },
    }
    out = Path(__file__).resolve().parent / "results" / "robustness" / "v3_overlap.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
