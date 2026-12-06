"""
Build the fine-tuning set for the note-wording model from PUBHEALTH (Kotonya and Toni, 2020; MIT
license): about 12k public-health claims checked by fact-checking outlets, each with the fact-check
article, the sources it cites and a short written explanation of the verdict.

No X data is used: no posts, no Community Notes, no ratings.

Each example asks for what the writer's last step does: given a claim, evidence text and source links,
write a short correction that states only what the evidence states and ends with the links.

  input   claim + the start of the fact-check article (evidence) + up to 2 source links
  output  the dataset's explanation, followed by the same links

Kept: claims labelled false, mixture or unproven (a note is written when something needs correcting),
with an explanation of 60-400 characters (the length of a note) and at least one source link.
Rows whose claim, article, explanation or links mention Twitter, tweets or x.com are dropped, so no
text that originated on X reaches the model through a fact-check article quoting it.

  python train/build_dataset.py            # writes train/data/{train,val}.jsonl
"""

import argparse
import json
import re
from pathlib import Path

DATASET = "ImperialCollegeLondon/health_fact"
REVISION = "refs/convert/parquet"
LABELS = {0: "false", 1: "mixture", 2: "true", 3: "unproven"}
KEEP = {"false", "mixture", "unproven"}
MAX_EVIDENCE_CHARS = 2500
X_RE = re.compile(r"twitter|tweet|\bx\.com\b|t\.co/", re.I)
SYSTEM = (
    "You write a short correction for a claim. Use only the evidence given. State what the evidence "
    "states, make one point, and end with the source links."
)


def clean(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip().strip('"').strip()


def example(row: dict) -> dict | None:
    label = LABELS.get(int(row["label"]))
    claim, explanation, evidence = clean(row["claim"]), clean(row["explanation"]), clean(row["main_text"])
    urls = [u for u in (s.strip() for s in (row["sources"] or "").split(", ")) if u.startswith("http")][:2]
    if label not in KEEP or not urls or not claim or len(evidence) < 300 or not 60 <= len(explanation) <= 400:
        return None
    if X_RE.search(" ".join([claim, evidence, explanation, row["sources"] or ""])):
        return None
    user = f"Claim:\n{claim}\n\nEvidence:\n{evidence[:MAX_EVIDENCE_CHARS]}\n\nSources:\n" + "\n".join(urls)
    return {"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
        {"role": "assistant", "content": explanation + "\n\n" + "\n".join(urls)},
    ]}


def main() -> None:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "data")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for split, name in (("train", "train"), ("validation", "val")):
        path = hf_hub_download(DATASET, f"default/{split}/0000.parquet", repo_type="dataset", revision=REVISION)
        rows = pd.read_parquet(path).to_dict("records")
        kept = [e for e in map(example, rows) if e]
        with (args.out / f"{name}.jsonl").open("w") as f:
            for e in kept:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        print(f"{name}: kept {len(kept)} of {len(rows)} rows")


if __name__ == "__main__":
    main()
