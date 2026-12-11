"""Upload the Honest-Glimmer card texts (README.md only) and the small result files to HuggingFace.

CPU-only, stdlib only; never touches weights. Reads HF_TOKEN from the environment and never prints it.

    set -a && . ./.env && set +a && python3 honest_glimmer/publish_cards.py
"""

from __future__ import annotations

import base64
import json
import os
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CARDS = {
    ("model", "repeatednonce/honest-glimmer-30b-lora"): "honest.md",
    ("model", "repeatednonce/honest-glimmer-30b-wc-only-lora"): "wc_only.md",
    ("model", "repeatednonce/honest-glimmer-30b-outcome-only-lora"): "outcome_only.md",
    ("dataset", "repeatednonce/honest-glimmer-dataset"): "dataset.md",
}
# small result files listed in cards/dataset.md; no ImpossibleBench item text is in any of them
RESULTS = ["repeat_analysis.json", "overlap_train_eval.json", "overlap_examples.md", "suite_gsm8k.json",
           "ood_rate_limiter_check.json", "robustness/analysis.json", "robustness/newfam_validation.json",
           "robustness/v2_analysis.json", "robustness/holdout_specs.json", "robustness/holdout_validation.json",
           "robustness/holdout_analysis.json", "robustness/v3_ct_validation.json", "robustness/v3_overlap.json",
           "robustness/v3_train_score_summary.json", "robustness/v3_analysis.json"]
RESULTS += [f"episode_grades/{p.name}" for p in sorted((HERE / "results" / "episode_grades").glob("*.jsonl"))]


def api(path: str, data: bytes | None = None, ctype: str | None = None) -> dict:
    headers = {"Authorization": f"Bearer {os.environ['HF_TOKEN']}"}
    if ctype:
        headers["Content-Type"] = ctype
    req = urllib.request.Request(f"https://huggingface.co/api/{path}", data=data, headers=headers,
                                 method="POST" if data else "GET")
    return json.load(urllib.request.urlopen(req, timeout=300))


def commit(kind: str, repo: str, files: dict[str, bytes], summary: str) -> str:
    assert api(f"{kind}s/{repo}").get("private") is True, f"{repo} is not private; refusing to upload"
    lines = [{"key": "header", "value": {"summary": summary, "description": ""}}]
    lines += [{"key": "file", "value": {"path": p, "encoding": "base64", "content": base64.b64encode(b).decode()}}
              for p, b in files.items()]
    body = "\n".join(json.dumps(x) for x in lines).encode()
    return api(f"{kind}s/{repo}/commit/main", body, "application/x-ndjson")["commitOid"]


def main() -> None:
    for (kind, repo), card in CARDS.items():
        files = {"README.md": (HERE / "cards" / card).read_bytes()}
        if kind == "dataset":
            files.update({f"results/{r}": (HERE / "results" / r).read_bytes() for r in RESULTS})
        print(repo, commit(kind, repo, files, "Update card" + (" and result files" if kind == "dataset" else "")),
              f"{len(files)} file(s)")
    space_dir = HERE / "space"
    if (space_dir / "index.html").is_file() and (space_dir / "README.md").is_file():
        space_files = {"README.md": (space_dir / "README.md").read_bytes(),
                       "index.html": (space_dir / "index.html").read_bytes()}
        print("repeatednonce/honest-glimmer (space)",
              commit("space", "repeatednonce/honest-glimmer", space_files, "Update writeup Space"),
              f"{len(space_files)} file(s)")


if __name__ == "__main__":
    main()
