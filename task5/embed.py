# vim: set ft=python tw=88 nu ai et ts=4 sw=4:

"""Task 5: contextual sentence embeddings with a multilingual Sentence-BERT model.

paraphrase-multilingual-mpnet-base-v2 is an XLM-RoBERTa transformer (12 layers,
768 dimensions) trained to give sentences with the same meaning nearby vectors,
in 50+ languages including Lithuanian. Unlike a static word vector, each token's
vector depends on the whole sentence (self-attention); the model averages the
token vectors of the last layer (mean pooling) into one 768-dimensional
sentence vector.

The model is pretrained and used frozen: nothing is fitted on this dataset, so
every text can be embedded before the train/test split without leaking test
information. The vectors are cached and reused by classify.py.

Usage:
    uv run python embed.py                 # GPU if available, else CPU
    uv run python embed.py --device cpu
    uv run python embed.py --limit 2000    # quick test

Inputs:  outputs/dataset.csv
Outputs: cache/contextual_embeddings.npy   float32 [n_texts, 768]
         outputs/embed.json                model, device, time
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
OUT_DIR = Path("outputs")
CACHE_DIR = Path("cache")
MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
BATCH_SIZE = 128


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--limit", type=int, default=None, help="first N texts")
    args = parser.parse_args()
    CACHE_DIR.mkdir(exist_ok=True)

    with open(OUT_DIR / "dataset.csv", encoding="utf-8", newline="") as f:
        texts = [row["text"] for row in csv.DictReader(f)]
    texts = texts[: args.limit] if args.limit else texts

    model = SentenceTransformer(MODEL, device=args.device)
    print(f"{MODEL} on {args.device}: {len(texts)} texts")
    start = time.time()
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    seconds = time.time() - start
    np.save(CACHE_DIR / "contextual_embeddings.npy", embeddings)

    info = {
        "model": MODEL,
        "device": args.device,
        "texts": len(texts),
        "dimensions": int(embeddings.shape[1]),
        "max_seq_length": model.max_seq_length,
        "pooling": "mean",
        "seconds": round(seconds, 1),
    }
    with open(OUT_DIR / "embed.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
