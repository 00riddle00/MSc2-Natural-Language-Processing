# vim: set ft=python tw=88 nu ai et ts=4 sw=4:

"""Task 5: run spaCy's Lithuanian pipeline over the dataset once and cache it.

For every text in outputs/dataset.csv, spaCy (lt_core_news_lg) tokenizes it
and gives each token
    - its lemma (dictionary form: "džiugios" -> "džiugus"),
    - its universal part-of-speech tag (NOUN, VERB, ADJ, ...),
    - whether it is a stop word (spaCy's Lithuanian stop-word list),
    - its static word vector: the pipeline ships 300-dimensional fastText
      vectors (CBOW, OSCAR Common Crawl + Wikipedia) for 500,000 word forms.

Text analysis (analyze_text.py) and the frequency-based representation in
classify.py use the lemmas, POS tags and stop-word flags. The static
embedding of a text is the mean of the vectors of its tokens that have one;
tokens without a vector (out of vocabulary) are skipped instead of being
counted as zero vectors, which spaCy's Doc.vector would do. The vectors are
pretrained, so nothing here is fitted on the data and the whole dataset can
be processed before the train/test split.

The parser and the named-entity recogniser are not needed and are excluded
to save time.

Usage:
    uv run python preprocess.py                   # all CPU cores but one
    uv run python preprocess.py --processes 1
    uv run python preprocess.py --limit 2000      # quick test on 2,000 texts

Inputs:  outputs/dataset.csv
Outputs: cache/spacy.tsv           text_id, tokens, lemmas, pos, stop (space-
                                   separated per token; stop is 1/0)
         cache/static_vectors.npy  float32 [n_texts, 300]
         outputs/preprocess.json   token counts, vector coverage
"""

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import spacy

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
OUT_DIR = Path("outputs")
CACHE_DIR = Path("cache")
SPACY_MODEL = "lt_core_news_lg"
BATCH_SIZE = 1000


def read_texts(limit=None):
    with open(OUT_DIR / "dataset.csv", encoding="utf-8", newline="") as f:
        texts = [row["text"] for row in csv.DictReader(f)]
    return texts[:limit] if limit else texts


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--processes", type=int, default=max(1, (os.cpu_count() or 2) - 1)
    )
    parser.add_argument("--limit", type=int, default=None, help="first N texts")
    args = parser.parse_args()
    CACHE_DIR.mkdir(exist_ok=True)

    texts = read_texts(args.limit)
    nlp = spacy.load(SPACY_MODEL, exclude=["parser", "ner"])
    width = nlp.vocab.vectors.shape[1]
    print(f"{SPACY_MODEL}: pipes {nlp.pipe_names}, vectors {nlp.vocab.vectors.shape}")
    print(f"Processing {len(texts)} texts with {args.processes} process(es)...")

    vectors = np.zeros((len(texts), width), dtype=np.float32)
    n_tokens = n_with_vector = n_texts_without_vector = 0
    start = time.time()
    with open(CACHE_DIR / "spacy.tsv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["text_id", "tokens", "lemmas", "pos", "stop"])
        docs = nlp.pipe(texts, batch_size=BATCH_SIZE, n_process=args.processes)
        for i, doc in enumerate(docs):
            tokens = [t for t in doc if not t.is_space]
            writer.writerow([
                i,
                " ".join(t.lower_ for t in tokens),
                " ".join(t.lemma_.lower() for t in tokens),
                " ".join(t.pos_ for t in tokens),
                " ".join("1" if t.is_stop else "0" for t in tokens),
            ])
            # Static embedding: mean of the in-vocabulary token vectors.
            known = [t.vector for t in tokens if t.has_vector]
            n_tokens += len(tokens)
            n_with_vector += len(known)
            if known:
                vectors[i] = np.mean(known, axis=0)
            else:
                n_texts_without_vector += 1
            if (i + 1) % 20000 == 0:
                print(f"  {i + 1} texts, {time.time() - start:.0f} s")
    np.save(CACHE_DIR / "static_vectors.npy", vectors)

    stats = {
        "spacy_model": SPACY_MODEL,
        "spacy_model_version": nlp.meta["version"],
        "pipes": nlp.pipe_names,
        "vector_table": list(nlp.vocab.vectors.shape),
        "texts": len(texts),
        "tokens": n_tokens,
        "tokens_with_vector": n_with_vector,
        "token_vector_coverage": round(n_with_vector / n_tokens, 4),
        "texts_without_any_vector": n_texts_without_vector,
        "stop_words_in_list": len(nlp.Defaults.stop_words),
        "seconds": round(time.time() - start, 1),
    }
    with open(OUT_DIR / "preprocess.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
