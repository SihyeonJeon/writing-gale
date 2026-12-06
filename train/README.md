# Fine-tuning spec: note-wording adapter

Status: the pipeline below ran end to end on Colab (T4) with Qwen2.5-7B-Instruct for 20 steps. It has
not been run on Qwen3.8-27B, and no adapter is used by the writer yet. The writer runs on the base model
until an adapter beats it on the test-note evaluator scores.

## What is trained

A LoRA adapter (QLoRA: base model frozen and loaded in 4-bit, small trainable matrices added). The
adapter is for one step only: turning a claim, evidence text and source links into a short correction
that states only what the evidence states. Research, tool use and image reading stay with the base model.

## Data

| | |
|---|---|
| Source | PUBHEALTH (Kotonya and Toni, 2020), MIT license, from the Hugging Face dataset `ImperialCollegeLondon/health_fact` |
| X data | None. No posts, Community Notes or ratings (contest rule: no training on X content) |
| Built by | `train/build_dataset.py` -> `train/data/{train,val}.jsonl` (not committed, rebuilt on demand) |
| Kept rows | label false / mixture / unproven; explanation 60-400 characters; at least one source link; no mention of Twitter, tweets or x.com |
| Size | 827 training, 107 validation examples (of 9,832 / 1,225) |

Example format (chat messages):

- system: write a short correction, use only the evidence given, one point, end with the source links
- user: `Claim:` + `Evidence:` (first 2,500 characters of the fact-check article) + `Sources:` (up to 2 links)
- assistant: the dataset's explanation, a blank line, the same links

## Training settings (`train/train_lora.py` defaults)

| Setting | Value |
|---|---|
| Base model | `--model`, default `Qwen/Qwen2.5-7B-Instruct`; target `Qwen/Qwen3.8-27B` (both Apache 2.0) |
| Quantization | 4-bit NF4, double quantization, float16 compute (GPU only) |
| LoRA | rank 16, alpha 32, dropout 0.05, on q/k/v/o and gate/up/down projections |
| Loss | answer tokens only (prompt masked) |
| Sequence length | 1,024 tokens; the prompt is cut from the front so the answer is always whole |
| Batch | 1, gradients accumulated over 16 steps |
| Optimizer | AdamW, learning rate 2e-4, 3% warm-up then cosine decay, gradient clipping 1.0 |
| Epochs | 2 (about 100 optimizer steps on 827 examples) |
| Output | `train/out/adapter` (adapter weights + tokenizer), validation loss before and after, one sample |

## Hardware

| Model | GPU | Seen |
|---|---|---|
| Qwen2.5-7B | 16 GB (Colab T4) | 13.4 GB peak at batch 2; default is now batch 1 |
| Qwen3.8-27B | 40 GB or more (Colab A100) | not run; about 16 GB of weights in 4-bit plus activations |

## How to run

    pip install -r train/requirements.txt
    python train/build_dataset.py
    python train/train_lora.py --max-steps 20 --max-train 200      # smoke test
    python train/train_lora.py --model Qwen/Qwen3.8-27B             # full run

`train/colab.ipynb` does the same on Colab.

## Open items before a 27B run

1. Qwen3.8-27B takes images. The script loads the model as a text-only causal LM; it may need the
   image-text loader class, and the LoRA target names must be limited to the language model so the
   vision encoder is left untouched.
2. Serving the adapter: either merge it into the base weights or load it at the server (vLLM can load
   LoRA adapters). The merged model must stay within the declared size.

## Acceptance

The adapter is used only if, on the same posts in test mode, notes written with it score at least as
well on X's evaluators (ClaimOpinion, UrlValidity, HarassmentAbuse) as notes from the base model, and
the share of notes passing the writer's own gates does not drop.
