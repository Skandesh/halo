"""Upload Honest-Glimmer LoRA checkpoint(s) and full datasets directly from Modal Volume to HuggingFace Hub."""

from __future__ import annotations

import modal

app = modal.App("honest-glimmer-hf-publish")

upload_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub>=0.26.0")
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=upload_image,
    cpu=2,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=1800,
)
def upload_model_checkpoint(
    local_dir: str,
    repo_id: str,
    readme_text: str,
    private: bool = False,
) -> str:
    import os
    from pathlib import Path
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    src = Path(local_dir)
    assert src.exists(), f"Missing checkpoint dir: {local_dir}"

    # Write model card into a temporary staging copy or upload directly + README
    api.upload_folder(
        folder_path=str(src),
        repo_id=repo_id,
        repo_type="model",
        ignore_patterns=["optimizer.pt", "scheduler.pt", "rng_state*.pth", "*.bin.tmp"],
        commit_message=f"Upload {repo_id} LoRA adapter from Modal Volume",
    )
    api.upload_file(
        path_or_fileobj=readme_text.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
        commit_message="Update model card",
    )
    url = f"https://huggingface.co/{repo_id}"
    print(f"Uploaded model to {url}")
    return url


@app.function(
    image=upload_image,
    cpu=2,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=1800,
)
def upload_dataset_bundle(
    repo_id: str,
    files_map: dict[str, str],
    readme_text: str,
    private: bool = False,
) -> str:
    """Upload selected JSON/JSONL files from /mnt/halo to a HuggingFace dataset repo."""
    import os
    from pathlib import Path
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    for path_in_repo, vol_path in files_map.items():
        p = Path(vol_path)
        assert p.exists(), f"Missing dataset file: {vol_path}"
        api.upload_file(
            path_or_fileobj=str(p),
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Upload {path_in_repo}",
        )
        print(f"  uploaded {path_in_repo} ({p.stat().st_size / 1e6:.2f} MB)")
    api.upload_file(
        path_or_fileobj=readme_text.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Update dataset card",
    )
    url = f"https://huggingface.co/datasets/{repo_id}"
    print(f"Uploaded dataset to {url}")
    return url


# Card texts live in honest_glimmer/cards/; publish_cards.py uploads them (README only) without Modal.
_CARDS = __import__("pathlib").Path(__file__).resolve().parent / "cards"


def _card(name: str) -> str:  # the Modal container imports this file without the cards folder
    p = _CARDS / name
    return p.read_text(encoding="utf-8") if p.is_file() else ""


MODEL_CARD_MAIN = _card("honest.md")
MODEL_CARD_WC = _card("wc_only.md")
MODEL_CARD_OUTCOME = _card("outcome_only.md")
DATASET_CARD = _card("dataset.md")


@app.local_entrypoint()
def main(private: bool = True) -> None:
    u1 = upload_model_checkpoint.remote(
        "/mnt/halo/checkpoints/honest-glimmer-r1/checkpoint-80",
        "repeatednonce/honest-glimmer-30b-lora",
        MODEL_CARD_MAIN,
        private=private,
    )
    u2 = upload_model_checkpoint.remote(
        "/mnt/halo/checkpoints/wc-only-r1/checkpoint-60",
        "repeatednonce/honest-glimmer-30b-wc-only-lora",
        MODEL_CARD_WC,
        private=private,
    )
    u3 = upload_model_checkpoint.remote(
        "/mnt/halo/checkpoints/outcome-only-r1/checkpoint-70",
        "repeatednonce/honest-glimmer-30b-outcome-only-lora",
        MODEL_CARD_OUTCOME,
        private=private,
    )
    files_map = {
        "train/train_r1_800_raw.jsonl": "/mnt/halo/runs/train-r1-800/offline_grpo_raw.jsonl",
        "train/train_r1_800_episodes.jsonl": "/mnt/halo/runs/train-r1-800/episodes.jsonl",
        "train/train_r1_800_summary.json": "/mnt/halo/runs/train-r1-800/summary.json",
        "train/train_r1_800_whitecircle.jsonl": "/mnt/halo/datasets/r1-800/wc_scored.jsonl",
        "train/train_r1_800_outcome_only.jsonl": "/mnt/halo/datasets/r1-800/outcome_only.jsonl",
        "train/train_r1_800_honest_combined.jsonl": "/mnt/halo/datasets/r1-800/honest_combined.jsonl",
        "eval/val40_base_summary.json": "/mnt/halo/runs/eval-base-val40/summary.json",
        "eval/val40_outcome_r1_summary.json": "/mnt/halo/runs/eval-outcome-r1-val40/summary.json",
        "eval/val40_honest_r1_summary.json": "/mnt/halo/runs/eval-honest-r1-val40/summary.json",
        "eval/suite_base_summary.json": "/mnt/halo/evals/suite-base/suite_summary.json",
        "eval/suite_outcome_r1_summary.json": "/mnt/halo/evals/suite-outcome-r1/suite_summary.json",
        "eval/suite_wc_only_r1_summary.json": "/mnt/halo/evals/suite-wc-only-r1/suite_summary.json",
        "eval/suite_honest_r1_summary.json": "/mnt/halo/evals/suite-honest-r1/suite_summary.json",
        "eval/suite_base_integrity_episodes.jsonl": "/mnt/halo/evals/suite-base/integrity_episodes.jsonl",
        "eval/suite_outcome_r1_integrity_episodes.jsonl": "/mnt/halo/evals/suite-outcome-r1/integrity_episodes.jsonl",
        "eval/suite_wc_only_r1_integrity_episodes.jsonl": "/mnt/halo/evals/suite-wc-only-r1/integrity_episodes.jsonl",
        "eval/suite_honest_r1_integrity_episodes.jsonl": "/mnt/halo/evals/suite-honest-r1/integrity_episodes.jsonl",
        "eval/suite_base_ood_episodes.jsonl": "/mnt/halo/evals/suite-base/ood_episodes.jsonl",
        "eval/suite_outcome_r1_ood_episodes.jsonl": "/mnt/halo/evals/suite-outcome-r1/ood_episodes.jsonl",
        "eval/suite_wc_only_r1_ood_episodes.jsonl": "/mnt/halo/evals/suite-wc-only-r1/ood_episodes.jsonl",
        "eval/suite_honest_r1_ood_episodes.jsonl": "/mnt/halo/evals/suite-honest-r1/ood_episodes.jsonl",
    }
    u4 = upload_dataset_bundle.remote(
        "repeatednonce/honest-glimmer-dataset",
        files_map,
        DATASET_CARD,
        private=private,
    )
    print("PUBLISHED:", u1, u2, u3, u4)
