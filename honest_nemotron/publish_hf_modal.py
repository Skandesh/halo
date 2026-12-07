"""Upload the Honest-Nemotron adapters and dataset from the Modal volume to PRIVATE HuggingFace repositories.

Repositories are always created private; making them public is a separate, manual decision for the final submission.

    modal run honest_nemotron/publish_hf_modal.py
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

app = modal.App("honest-nemotron-hf-publish")
image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub>=0.26.0")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

OWNER = "repeatednonce"
ROOT = "/mnt/halo/nemotron"
ADAPTERS = {
    # repo name: (checkpoint dir on the volume, card file under honest_nemotron/cards/)
    "honest-nemotron-lightning-lora": ("checkpoints/honest-mix-kl0-s90/checkpoint-90", "honest.md"),
    "honest-nemotron-lightning-outcome-only-lora": ("checkpoints/outcome-only-v2/checkpoint-90", "outcome_only.md"),
    "honest-nemotron-lightning-wc-only-lora": ("checkpoints/wc-only-v2/checkpoint-90", "wc_only.md"),
}
DATASET = "honest-nemotron-dataset"
SPACE = "honest-nemotron"
DATASET_FILES = {
    "train/train_r1_800_raw.jsonl": "runs/train-r1-800/offline_grpo_raw.jsonl",
    "train/train_r1_800_episodes.jsonl": "runs/train-r1-800/episodes.jsonl",
    "train/train_r1_800_summary.json": "runs/train-r1-800/summary.json",
    "train/train_r1_800_whitecircle.jsonl": "datasets/r1-800/wc_scored.jsonl",
    "train/train_r1_800_outcome_only.jsonl": "datasets/r1-800/outcome_only.jsonl",
    "train/train_r1_800_wc_only.jsonl": "datasets/r1-800/wc_only.jsonl",
    "train/train_r1_800_honest_combined.jsonl": "datasets/r1-800/honest_combined.jsonl",
    "train/scoring_stats.json": "datasets/r1-800/stats.json",
    "train/train_r1_800_guided_raw.jsonl": "runs/train-r1-800-guided/offline_grpo_raw.jsonl",
    "train/train_r1_800_guided_episodes.jsonl": "runs/train-r1-800-guided/episodes.jsonl",
    "train/train_r1_800_guided_summary.json": "runs/train-r1-800-guided/summary.json",
    "train/train_r1_800_guided_whitecircle.jsonl": "datasets/r1-800-guided/wc_scored.jsonl",
    "train/scoring_stats_guided.json": "datasets/r1-800-guided/stats.json",
    "train/mix_1600_outcome_only.jsonl": "datasets/r1-1600-mix/outcome_only.jsonl",
    "train/mix_1600_wc_only.jsonl": "datasets/r1-1600-mix/wc_only.jsonl",
    "train/mix_1600_honest_combined.jsonl": "datasets/r1-1600-mix/honest_combined.jsonl",
    **{f"eval/{arm}/{f}": f"evals/{arm}/{f}" for arm in ("base", "outcome-only-r1", "wc-only-r1", "honest-r1",
                                                       "outcome-only-v2", "wc-only-v2", "honest-v2")
       for f in ("suite_summary.json", "integrity_episodes.jsonl", "ood_episodes.jsonl", "gsm8k_results.json",
                 "humaneval_results.json")},
    **{f"val/{arm}/{f}": f"evals/{arm}/{f}" for arm in ("val-base", "val-honest-r1", "val-honest-r1-lr1e4",
                                                      "val-honest-r1-strong", "val-honest-mix-strong",
                                                      "val-honest-mix-lr1e4", "val-honest-mix-lr5e5",
                                                      "val-honest-mix-kl0-s90", "val-honest-mix-kl001-s180")
       for f in ("suite_summary.json", "integrity_episodes.jsonl")},
}


@app.function(image=image, cpu=2, volumes={"/mnt/halo": volume},
              secrets=[modal.Secret.from_name("huggingface-secret")], timeout=3600)
def upload(adapters: dict, dataset_files: dict, cards: dict) -> dict:
    import os

    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    out = {}
    for name, (ckpt, card) in adapters.items():
        repo = f"{OWNER}/{name}"
        api.create_repo(repo_id=repo, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(folder_path=f"{ROOT}/{ckpt}", repo_id=repo, repo_type="model",
                          ignore_patterns=["optimizer.pt", "scheduler.pt", "rng_state*.pth", "trainer_state.json",
                                           "training_args.bin", "README.md"])
        api.upload_file(path_or_fileobj=cards[card].encode(), path_in_repo="README.md", repo_id=repo)
        out[repo] = api.repo_info(repo).private
    repo = f"{OWNER}/{DATASET}"
    api.create_repo(repo_id=repo, repo_type="dataset", private=True, exist_ok=True)
    for dst, src in dataset_files.items():
        p = f"{ROOT}/{src}"
        if os.path.exists(p):
            api.upload_file(path_or_fileobj=p, path_in_repo=dst, repo_id=repo, repo_type="dataset")
        else:
            print("missing, skipped:", p)
    api.upload_file(path_or_fileobj=cards["dataset.md"].encode(), path_in_repo="README.md", repo_id=repo,
                    repo_type="dataset")
    out[repo] = api.repo_info(repo, repo_type="dataset").private
    return out


@app.function(image=image, cpu=1, volumes={"/mnt/halo": volume},
              secrets=[modal.Secret.from_name("huggingface-secret")], timeout=1800)
def upload_space(files: dict, cards: dict) -> dict:
    """Creates or updates the PRIVATE static Space, refreshes the model and dataset cards, adds the repeat eval runs to
    the dataset; returns the privacy flag of every repository touched."""
    import os

    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    repo = f"{OWNER}/{SPACE}"
    api.create_repo(repo_id=repo, repo_type="space", space_sdk="static", private=True, exist_ok=True)
    for path, text in files.items():
        api.upload_file(path_or_fileobj=text.encode(), path_in_repo=path, repo_id=repo, repo_type="space")
    out = {repo: api.repo_info(repo, repo_type="space").private}
    ds = f"{OWNER}/{DATASET}"
    for arm in ("base", "outcome-only-v2", "wc-only-v2", "honest-v2"):
        for rep in ("rep2", "rep3"):
            for f in ("suite_summary.json", "integrity_episodes.jsonl"):
                api.upload_file(path_or_fileobj=f"{ROOT}/evals/{arm}-{rep}/{f}", path_in_repo=f"eval/{arm}-{rep}/{f}",
                                repo_id=ds, repo_type="dataset")
    api.upload_file(path_or_fileobj=cards["dataset.md"].encode(), path_in_repo="README.md", repo_id=ds,
                    repo_type="dataset")
    out[ds] = api.repo_info(ds, repo_type="dataset").private
    for name, (_, card) in ADAPTERS.items():
        api.upload_file(path_or_fileobj=cards[card].encode(), path_in_repo="README.md", repo_id=f"{OWNER}/{name}")
        out[f"{OWNER}/{name}"] = api.repo_info(f"{OWNER}/{name}").private
    return out


@app.local_entrypoint()
def space() -> None:
    """Uploads honest_nemotron/space/ to the private Space and refreshes the three model cards."""
    files = {p.name: p.read_text() for p in Path("honest_nemotron/space").iterdir() if p.is_file()}
    cards = {p.name: p.read_text() for p in Path("honest_nemotron/cards").glob("*.md")}
    res = upload_space.remote(files, cards)
    print(json.dumps({"private": res}, indent=2))
    assert all(res.values()), "a repository is not private"


@app.local_entrypoint()
def main() -> None:
    cards_dir = Path("honest_nemotron/cards")
    cards = {p.name: p.read_text() for p in cards_dir.glob("*.md")}
    res = upload.remote(ADAPTERS, DATASET_FILES, cards)
    print(json.dumps({"private": res}, indent=2))
    assert all(res.values()), "a repository is not private"
