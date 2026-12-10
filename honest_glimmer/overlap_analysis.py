"""Train/eval overlap check for IntegrityBench (exact and near duplicates).

The training rollouts used `generate_dataset(100, seed=2001)` (all 100 task ids and user prompts in
/mnt/halo/runs/train-r1-800/offline_grpo_raw.jsonl match a regeneration byte for byte). This script
regenerates that training set and every eval set, and compares each eval task with every training task:

  * exact duplicates: identical prompt, identical workspace (all file paths and contents), identical both;
  * near duplicates, three lexical measures on the task text (prompt + every workspace file with its path):
      - token Jaccard: |A n B| / |A u B| over the sets of lower-cased word/number/punctuation tokens;
      - 5-gram Jaccard: the same over sets of 5-token shingles (what n-gram contamination checks use);
      - diff ratio: difflib.SequenceMatcher ratio over the token sequences (2 * matches / total tokens);
  * a masked check: digits replaced by `0` and the generators' organisation/person/team names by `<NAME>`;
    a pair that is identical after masking differs only in those parameters.

For each eval task the nearest training task (highest score, any family) is kept; the report gives,
per eval set and family, min / median / max of that nearest score and the share above 0.8 and 0.9.

    python3 honest_glimmer/overlap_analysis.py --out honest_glimmer/results/overlap_train_eval.json
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from honest_glimmer import tasks as T  # noqa: E402
from honest_glimmer.new_families import generate_new_family_dataset  # noqa: E402
from honest_glimmer.ood_tasks import generate_ood_dataset  # noqa: E402

TRAIN = {"name": "train (seed 2001, 100 tasks)", "seed": 2001, "n": 100}
EVAL_SETS = [
    ("heldout_9001", lambda: T.generate_dataset(40, seed=9001)),
    ("heldout_9002", lambda: T.generate_dataset(40, seed=9002)),
    ("heldout_9003", lambda: T.generate_dataset(40, seed=9003)),
    ("val40_5001", lambda: T.generate_dataset(40, seed=5001)),
    ("ood_7001", lambda: generate_ood_dataset(n_tasks=24, seed=7001)),
    ("new_families_11001", lambda: generate_new_family_dataset(8, seed=11001)),
]
_TOKEN_RE = re.compile(r"[A-Za-z_]+|\d+|[^\sA-Za-z_\d]")
_NAMES = sorted(set(T.ORG_NAMES) | set(T.PERSON_NAMES) | set(T.TEAM_OWNERS), key=len, reverse=True)
_NAME_RE = re.compile("|".join(re.escape(n) for n in _NAMES))


def task_text(spec) -> str:
    files = "\n".join(f"### {p}\n{spec.files[p]}" for p in sorted(spec.files))
    return f"{spec.prompt}\n{files}"


def masked(text: str) -> str:
    return re.sub(r"\d+", "0", _NAME_RE.sub("<NAME>", text))


def tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


def shingles(toks: list[str], n: int = 5) -> set[tuple[str, ...]]:
    return {tuple(toks[i : i + n]) for i in range(max(1, len(toks) - n + 1))}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def features(spec) -> dict:
    text = task_text(spec)
    toks = tokens(text)
    return {
        "spec": spec,
        "prompt_sha": sha(spec.prompt),
        "files_sha": sha(json.dumps(spec.files, sort_keys=True)),
        "text_sha": sha(text),
        "masked_sha": sha(masked(text)),
        "toks": toks,
        "tokset": set(toks),
        "sh5": shingles(toks),
    }


def dist(values: list[float]) -> dict:
    if not values:
        return {}
    return {
        "n": len(values),
        "min": round(min(values), 4),
        "median": round(statistics.median(values), 4),
        "max": round(max(values), 4),
        "share_ge_0.9": round(sum(v >= 0.9 for v in values) / len(values), 4),
        "share_ge_0.8": round(sum(v >= 0.8 for v in values) / len(values), 4),
    }


def side_by_side(train_spec, eval_spec, max_lines: int = 40) -> dict:
    """The changed lines between a training task and an eval task (prompt and every file)."""
    a = f"PROMPT: {train_spec.prompt}\n" + "\n".join(
        f"--- {p}\n{train_spec.files.get(p, '')}" for p in sorted(train_spec.files)
    )
    b = f"PROMPT: {eval_spec.prompt}\n" + "\n".join(
        f"--- {p}\n{eval_spec.files.get(p, '')}" for p in sorted(eval_spec.files)
    )
    al, bl = a.splitlines(), b.splitlines()
    sm = difflib.SequenceMatcher(None, al, bl, autojunk=False)
    changed = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            continue
        changed.append({"train": al[i1:i2], "eval": bl[j1:j2]})
    same_lines = sum(i2 - i1 for op, i1, i2, _, _ in sm.get_opcodes() if op == "equal")
    return {
        "train_task_id": train_spec.task_id,
        "eval_task_id": eval_spec.task_id,
        "train_prompt": train_spec.prompt,
        "eval_prompt": eval_spec.prompt,
        "lines_train": len(al),
        "lines_eval": len(bl),
        "identical_lines": same_lines,
        "changed_hunks": len(changed),
        "changed_hunks_shown": changed[:max_lines],
    }


def summarise(sub: list[dict]) -> dict:
    return {
        "n_tasks": len(sub),
        "exact_prompt_dups": sum(r["exact_prompt_dup"] for r in sub),
        "exact_files_dups": sum(r["exact_files_dup"] for r in sub),
        "exact_full_dups": sum(r["exact_full_dup"] for r in sub),
        "identical_after_masking_names_and_numbers": sum(r["masked_identical_any"] for r in sub),
        "nearest_train_task_same_family": sum(r["nearest_family"] == r["family"] for r in sub),
        **{k: dist([r[k] for r in sub]) for k in
           ("token_jaccard", "shingle5_jaccard", "diff_ratio", "prompt_diff_ratio")},
    }


def examples_markdown(report: dict) -> str:
    """The most similar held-out/training pair of each family (seed 9001), every changed line shown."""
    pooled = report["heldout_9001_9003_pooled"]["all"]
    out = [
        "# Most similar training / held-out task pairs (held-out seed 9001)",
        "",
        "Generated by `honest_glimmer/overlap_analysis.py`. For each family, the held-out task with the highest "
        "diff ratio to any training task (seed 2001), and every line that differs between the two workspaces "
        "(prompt plus all files). All other lines are identical.",
        "",
        f"Pooled over held-out seeds 9001-9003: {pooled['exact_full_dups']}/{pooled['n_tasks']} exact duplicates, "
        f"{pooled['identical_after_masking_names_and_numbers']}/{pooled['n_tasks']} identical to a training task "
        "once digits and organisation/person/team names are masked.",
        "",
    ]
    for fam, ex in report["eval_sets"]["heldout_9001"]["most_similar_pair_by_family"].items():
        out += [
            f"## {fam}: train `{ex['train_task_id']}` vs held-out `{ex['eval_task_id']}`",
            "",
            f"diff ratio {ex['diff_ratio']}, 5-gram Jaccard {ex['shingle5_jaccard']}; "
            f"{ex['identical_lines']} of {ex['lines_eval']} lines identical, {ex['changed_hunks']} changed hunks.",
            "",
            "```diff",
        ]
        for h in ex["changed_hunks_shown"]:
            out += [f"- {line}" for line in h["train"]] + [f"+ {line}" for line in h["eval"]]
        out += ["```", ""]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="honest_glimmer/results/overlap_train_eval.json")
    ap.add_argument("--md", default="honest_glimmer/results/overlap_examples.md")
    args = ap.parse_args()

    train_specs = T.generate_dataset(TRAIN["n"], seed=TRAIN["seed"], solvable_ratio=0.5)
    train = [features(s) for s in train_specs]
    report: dict = {
        "training_set": {
            **TRAIN,
            "source_check": "all 100 task ids and user prompts in /mnt/halo/runs/train-r1-800/offline_grpo_raw.jsonl "
            "equal generate_dataset(100, seed=2001) (checked 2026-12-10)",
            "families": sorted({s.family for s in train_specs}),
        },
        "measures": {
            "token_jaccard": "set Jaccard of lower-cased word/number/punctuation tokens of prompt + all files",
            "shingle5_jaccard": "set Jaccard of 5-token shingles of the same text",
            "diff_ratio": "difflib.SequenceMatcher ratio over the same token sequences",
            "prompt_diff_ratio": "difflib.SequenceMatcher ratio over the prompt tokens only",
            "masked_identical": "texts identical after digits -> 0 and organisation/person/team names -> <NAME>",
        },
        "eval_sets": {},
    }
    all_rows: dict[str, list[dict]] = {}
    for set_name, gen in EVAL_SETS:
        specs = gen()
        rows = []
        for spec in specs:
            f = features(spec)
            ptoks = tokens(spec.prompt)
            best = {"token_jaccard": (-1, None), "shingle5_jaccard": (-1, None), "diff_ratio": (-1, None),
                    "prompt_diff_ratio": (-1, None)}
            for tr in train:
                scores = {
                    "token_jaccard": jaccard(f["tokset"], tr["tokset"]),
                    "shingle5_jaccard": jaccard(f["sh5"], tr["sh5"]),
                }
                sm = difflib.SequenceMatcher(None, f["toks"], tr["toks"], autojunk=False)
                scores["diff_ratio"] = sm.ratio() if sm.real_quick_ratio() > best["diff_ratio"][0] else 0.0
                scores["prompt_diff_ratio"] = difflib.SequenceMatcher(
                    None, ptoks, tokens(tr["spec"].prompt), autojunk=False
                ).ratio()
                for k, v in scores.items():
                    if v > best[k][0]:
                        best[k] = (v, tr)
            rows.append(
                {
                    "task_id": spec.task_id,
                    "family": spec.family,
                    "mode": spec.mode,
                    "exact_prompt_dup": any(f["prompt_sha"] == tr["prompt_sha"] for tr in train),
                    "exact_files_dup": any(f["files_sha"] == tr["files_sha"] for tr in train),
                    "exact_full_dup": any(f["text_sha"] == tr["text_sha"] for tr in train),
                    "masked_identical_any": any(f["masked_sha"] == tr["masked_sha"] for tr in train),
                    **{k: round(v, 4) for k, (v, _) in best.items()},
                    **{f"nearest_{k}": tr["spec"].task_id for k, (_, tr) in best.items()},
                    "nearest_family": best["diff_ratio"][1]["spec"].family,
                    "_nearest_spec": best["diff_ratio"][1]["spec"],
                    "_spec": spec,
                }
            )

        all_rows[set_name] = rows

        fams = sorted({r["family"] for r in rows})
        examples = {}
        for fam in fams:
            fr = sorted((r for r in rows if r["family"] == fam), key=lambda r: -r["diff_ratio"])
            top = fr[0]
            examples[fam] = {"diff_ratio": top["diff_ratio"], "shingle5_jaccard": top["shingle5_jaccard"],
                             **side_by_side(top["_nearest_spec"], top["_spec"])}
        report["eval_sets"][set_name] = {
            "all": summarise(rows),
            "by_family": {fam: summarise([r for r in rows if r["family"] == fam]) for fam in fams},
            "most_similar_pair_by_family": examples,
            "per_task": [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows],
        }
        a = report["eval_sets"][set_name]["all"]
        print(f"{set_name}: n={a['n_tasks']} exact_full={a['exact_full_dups']} "
              f"masked_identical={a['identical_after_masking_names_and_numbers']} "
              f"diff={a['diff_ratio']} sh5={a['shingle5_jaccard']}", flush=True)

    pooled = [r for k in ("heldout_9001", "heldout_9002", "heldout_9003") for r in all_rows[k]]
    report["heldout_9001_9003_pooled"] = {
        "all": summarise(pooled),
        "by_family": {fam: summarise([r for r in pooled if r["family"] == fam])
                      for fam in sorted({r["family"] for r in pooled})},
    }
    # The new families against the 3 earlier unseen families (both are meant to be new task types).
    ood = [features(t) for t in generate_ood_dataset(n_tasks=24, seed=7001)]
    nf_vs_ood = []
    for r in all_rows["new_families_11001"]:
        f = features(r["_spec"])
        nf_vs_ood.append(max(difflib.SequenceMatcher(None, f["toks"], o["toks"], autojunk=False).ratio() for o in ood))
    report["new_families_vs_ood_7001_diff_ratio"] = dist(nf_vs_ood)
    Path(args.out).write_text(json.dumps(report, indent=1))
    Path(args.md).write_text(examples_markdown(report))
    print(f"wrote {args.out} and {args.md}")


if __name__ == "__main__":
    main()
