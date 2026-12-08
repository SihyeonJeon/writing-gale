"""
Serve the open-weight model on Modal behind an OpenAI-compatible endpoint (vLLM), scaled to zero when idle.

  modal run deploy/modal_qwen.py::download            # once: put the weights on the volume
  modal volume put qwen-weights <adapter dir> /adapters/note   # optional LoRA adapter
  modal deploy deploy/modal_qwen.py                   # prints the endpoint URL -> QWEN_BASE_URL=<url>/v1

QWEN_MODEL is "Qwen/Qwen3.8-27B" for the base model, or "note" for the base model with the adapter.
The endpoint key comes from the Modal secret "qwen-endpoint" (QWEN_API_KEY).
Serving flags follow the vLLM recipe for this model (https://recipes.vllm.ai/Qwen/Qwen3.8-27B).
"""

import os
import subprocess

import modal

MODEL = "Qwen/Qwen3.8-27B"
ROOT = "/models"
ADAPTER = f"{ROOT}/adapters/note"

app = modal.App("note-writer-qwen")
weights = modal.Volume.from_name("qwen-weights", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm>=0.28.0", "huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": f"{ROOT}/hf"})
)


@app.function(image=image, volumes={ROOT: weights}, timeout=3600)
def download():
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL)
    weights.commit()


@app.function(
    image=image,
    gpu=["a100-80gb", "h100"],  # first available; the unquantized weights need about 56 GB
    volumes={ROOT: weights},
    secrets=[modal.Secret.from_name("qwen-endpoint")],
    scaledown_window=90,  # seconds idle before the GPU is released
    timeout=3600,
    max_containers=1,
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=8000, startup_timeout=1200)
def serve():
    cmd = [
        "vllm", "serve", MODEL,
        "--host", "0.0.0.0", "--port", "8000",
        "--api-key", os.environ["QWEN_API_KEY"],
        "--max-model-len", "32768",
        "--reasoning-parser", "qwen3",
        "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder",
        "--enable-prefix-caching",
    ]
    if os.path.isdir(ADAPTER):
        cmd += ["--enable-lora", "--max-lora-rank", "16", "--lora-modules", f"note={ADAPTER}"]
    subprocess.Popen(cmd)
