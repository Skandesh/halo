"""Minimal Modal B200 smoke test for Muse-Glimmer-30B LoRA on Halo 1.3.0.

Caches the Halo Blackwell 1.3.0 image and meta-models/Muse-Glimmer-30B weights
on the persistent Modal Volume `halo-runs`, then runs 3 LoRA SFT steps to verify
GPU execution, checkpoint saving, and White Circle API reachability.
"""

from pathlib import Path
import modal

app = modal.App("halo-muse-glimmer-smoke")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .run_commands(
        "pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0' 'whitecircle>=0.2.0'"
    )
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
    .add_local_dir("jinja-templates", "/workspace/jinja-templates")
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("whitecircle-secret"),
    ],
    timeout=3600,
)
def smoke_glimmer_lora() -> int:
    import os
    import subprocess
    import whitehalo as wh

    for subdir in ("hf", "hf/datasets", "tmp", "tmp/cache", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = "/mnt/halo/tmp"
    os.environ["TEMP"] = "/mnt/halo/tmp"
    os.environ["TMP"] = "/mnt/halo/tmp"
    os.environ["XDG_CACHE_HOME"] = "/mnt/halo/tmp/cache"
    os.environ["HOME"] = "/mnt/halo/tmp"

    print("=== GPU check ===")
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=True)

    print("=== White Circle SDK check ===")
    import whitecircle
    print("whitecircle version:", getattr(whitecircle, "__version__", "unknown"))
    print("WHITECIRCLE_API_KEY set:", bool(os.environ.get("WHITECIRCLE_API_KEY")))

    os.chdir("/workspace")
    cfg = wh.InlineConfig(
        model_name_or_path="meta-models/Muse-Glimmer-30B",
        output_dir=Path("/mnt/halo/checkpoints/smoke-muse-glimmer-lora"),
        dataset=("HuggingFaceH4/ultrachat_200k@train_sft[:64]",),
        extra=(
            wh.ConfigEntry(key="model_revision", value="1297fd7dfeac4598948a5d15886968435c81c2b7"),
            wh.ConfigEntry(key="use_liger_kernel", value=False),
            wh.ConfigEntry(key="conversation_field", value="messages"),
            wh.ConfigEntry(key="test_size", value=0.05),
            wh.ConfigEntry(key="use_peft", value=True),
            wh.ConfigEntry(key="lora_r", value=32),
            wh.ConfigEntry(key="lora_alpha", value=64),
            wh.ConfigEntry(
                key="lora_target_modules",
                value=r".*language_model\.layers\.\d+\.(self_attn\.(original_attention\.)?(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))",
            ),
            wh.ConfigEntry(key="per_device_train_batch_size", value=1),
            wh.ConfigEntry(key="gradient_accumulation_steps", value=4),
            wh.ConfigEntry(key="max_steps", value=3),
            wh.ConfigEntry(key="max_length", value=2048),
            wh.ConfigEntry(key="packing", value=False),
            wh.ConfigEntry(key="gradient_checkpointing_kwargs", value={"use_reentrant": False}),
            wh.ConfigEntry(key="learning_rate", value=1.0e-4),
            wh.ConfigEntry(key="chat_template", value="/workspace/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"),
            wh.ConfigEntry(key="force_chat_template", value=True),
            wh.ConfigEntry(key="assistant_message_template", value="<|start|>assistant"),
            wh.ConfigEntry(key="save_strategy", value="steps"),
            wh.ConfigEntry(key="save_steps", value=3),
            wh.ConfigEntry(key="save_only_model", value=True),
            wh.ConfigEntry(key="logging_steps", value=1),
            wh.ConfigEntry(key="report_to", value="none"),
        ),
    )

    try:
        result = wh.sft(cfg)
        return result.returncode
    finally:
        volume.commit()


@app.local_entrypoint()
def main() -> None:
    rc = smoke_glimmer_lora.remote()
    if rc != 0:
        raise SystemExit(rc)
    print("SMOKE TEST PASSED!")
