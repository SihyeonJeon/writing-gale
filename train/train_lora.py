"""
LoRA fine-tuning of a Qwen chat model on train/data/{train,val}.jsonl (see build_dataset.py).

The loss is computed on the assistant's answer only. On a GPU the base model is loaded in 4-bit
(QLoRA), which fits a 7B model on a free Colab T4; without a GPU it loads in full precision, which is
only practical for the 0.5B model and a few steps (a smoke test).

  python train/train_lora.py                                   # Qwen2.5-7B-Instruct, 2 epochs
  python train/train_lora.py --model Qwen/Qwen2.5-0.5B-Instruct --max-steps 5 --max-train 64   # smoke test
"""

import argparse
import json
import os
import math
import random
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
HERE = Path(__file__).resolve().parent


SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def chat_prompt(tok, msgs) -> str:
    """Prompt up to where the answer starts. Thinking is switched off for models that have it: the
    training answers contain no reasoning text."""
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def load_base(name: str, **kw):
    """Models that also take images use a different class; only their language part is trained."""
    from transformers import AutoConfig

    if hasattr(AutoConfig.from_pretrained(name), "vision_config"):
        from transformers import AutoModelForImageTextToText

        return AutoModelForImageTextToText.from_pretrained(name, **kw)
    return AutoModelForCausalLM.from_pretrained(name, **kw)


def lora_targets(model) -> list:
    """Projection layers of the language model, by full name; nothing in a vision encoder."""
    return [
        n for n, m in model.named_modules()
        if n.split(".")[-1] in SUFFIXES and hasattr(m, "weight") and not any(v in n for v in ("visual", "vision"))
    ]


class ChatDataset(torch.utils.data.Dataset):
    def __init__(self, path: Path, tok, max_len: int, limit: int = 0):
        self.items = []
        for i, line in enumerate(path.open()):
            if limit and i >= limit:
                break
            msgs = json.loads(line)["messages"]
            prompt = chat_prompt(tok, msgs[:-1])
            full = tok.apply_chat_template(msgs, tokenize=False, enable_thinking=False)
            # The answer as the model's own template ends it; fall back to the end-of-sequence token.
            answer = full[len(prompt):] if full.startswith(prompt) else msgs[-1]["content"] + (tok.eos_token or "")
            p = tok(prompt, add_special_tokens=False)["input_ids"]
            a = tok(answer, add_special_tokens=False)["input_ids"]
            p = p[-(max_len - len(a)):] if len(p) + len(a) > max_len else p  # keep the whole answer
            self.items.append({"input_ids": p + a, "labels": [-100] * len(p) + a})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(pad_id: int):
    def fn(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), pad_id)
        labels = torch.full((len(batch), n), -100)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            ids[i, :k] = torch.tensor(b["input_ids"])
            labels[i, :k] = torch.tensor(b["labels"])
            mask[i, :k] = 1
        return {"input_ids": ids, "attention_mask": mask, "labels": labels}

    return fn


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--data", type=Path, default=HERE / "data")
    ap.add_argument("--out", type=Path, default=HERE / "out" / "adapter")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--max-train", type=int, default=0, help="Use only the first N training examples")
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    args = ap.parse_args()

    cuda = torch.cuda.is_available()
    tok = AutoTokenizer.from_pretrained(args.model)
    if cuda:
        from transformers import BitsAndBytesConfig

        quant = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True
        )
        model = load_base(args.model, quantization_config=quant, device_map={"": 0})
        # Not peft's prepare_model_for_kbit_training: it converts every unquantized weight to float32,
        # and on a 27B model the embedding table alone then needs 4.7 GB more. The base stays frozen in
        # half precision; only the adapter trains.
        for p_ in model.parameters():
            p_.requires_grad = False
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    else:
        model = load_base(args.model)
        if torch.backends.mps.is_available():
            model = model.to("mps")
    model.config.use_cache = False
    targets = lora_targets(model)
    print(f"{len(targets)} LoRA target layers, e.g. {targets[:2]}")
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=targets,
    ))
    model.print_trainable_parameters()

    train = ChatDataset(args.data / "train.jsonl", tok, args.max_len, args.max_train)
    val = ChatDataset(args.data / "val.jsonl", tok, args.max_len, 200 if args.max_steps < 0 else 16)
    print(f"{len(train)} training examples, {len(val)} validation examples")

    # A plain loop instead of transformers.Trainer, whose arguments change between versions.
    pad = tok.pad_token_id or tok.eos_token_id
    order = sorted(range(len(train)), key=lambda i: len(train[i]["input_ids"]))  # similar lengths together
    batches = [order[i : i + args.batch] for i in range(0, len(order), args.batch)]
    accum = args.grad_accum if args.max_steps < 0 else 1
    total = args.max_steps if args.max_steps > 0 else math.ceil(len(batches) * args.epochs / accum)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    warmup = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total - warmup)))
    )
    device = next(model.parameters()).device
    fn = collate(pad)

    def run(idx):
        batch = {k: v.to(device) for k, v in fn([train[i] for i in idx]).items()}
        with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
            return model(**batch).loss

    def evaluate() -> float:
        model.eval()
        losses = []
        with torch.no_grad():
            for i in range(len(val)):
                batch = {k: v.to(device) for k, v in fn([val[i]]).items()}
                with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                    losses.append(model(**batch).loss.item())
        model.train()
        return sum(losses) / max(len(losses), 1)

    print("validation loss before:", round(evaluate(), 4), flush=True)
    model.train()
    step, micro, rng = 0, 0, random.Random(0)
    while step < total:
        rng.shuffle(batches)
        for idx in batches:
            loss = run(idx) / accum
            loss.backward()
            micro += 1
            if micro % accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad()
                step += 1
                if step % (10 if total > 20 else 1) == 0:
                    print(f"step {step}/{total} loss {loss.item() * accum:.4f}", flush=True)
                if step >= total:
                    break
    print("validation loss after:", round(evaluate(), 4), flush=True)
    model.eval()
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)

    # One sample, so a run shows what the tuned model writes.
    msgs = json.loads((args.data / "val.jsonl").open().readline())["messages"]
    ids = tok(chat_prompt(tok, msgs[:-1]), add_special_tokens=False, return_tensors="pt").to(model.device)
    model.config.use_cache = True
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=220, do_sample=False)
    print("SAMPLE:\n" + tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True))
    print(f"Adapter saved to {args.out}")


if __name__ == "__main__":
    main()
