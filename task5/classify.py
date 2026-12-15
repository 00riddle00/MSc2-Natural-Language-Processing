# vim: set ft=python tw=88 nu ai et ts=4 sw=4:

"""Task 5, parts 3-4: three text representations and logistic regression.

1. Split the dataset once into training (80 %) and test (20 %) sets with
   stratified sampling, so both keep the class proportions. All three
   representations use this same split.
2. Build three fixed-length representations of each text:
     tfidf       frequency-based: TF-IDF of lemma unigrams and bigrams
                 (lemmas from preprocess.py; stop words are kept, because
                 words such as "ak", "ar" and "kaip" carry emotion).
                 The vocabulary and IDF weights are fitted on the training
                 texts only.
     static      static word embeddings: mean of the pretrained fastText
                 vectors of the words (300 dimensions, from preprocess.py).
     contextual  contextual embeddings: multilingual Sentence-BERT sentence
                 vectors (768 dimensions, from embed.py).
   The dense embeddings are standardised (zero mean, unit variance per
   dimension) with statistics from the training set only.
3. Train one logistic regression classifier per representation. Its L2
   regularisation strength alpha (= 1/C in older scikit-learn) is chosen by
   3-fold stratified cross-validation on the training set (macro F1); the
   representation and the scaler sit in
   the same scikit-learn Pipeline as the classifier, so inside every fold they
   are refitted on that fold's training part only.
4. Evaluate on the test set: accuracy, precision, recall and F1 (macro and per
   class), confusion matrices; a majority-class baseline for reference.
5. Near-duplicate check. The corpus texts are phrases of a limited set of
   source sentences, and different speakers' phrases of one sentence differ
   by a word or two, so exact duplicate removal leaves many variants of the
   same sentence on both sides of the split. For every test text the most
   similar training text is found (cosine similarity of word TF-IDF
   vectors). Reported: how many test texts have a close training variant,
   the accuracy of simply copying the label of the most similar training
   text (nearest-neighbour baseline), and every classifier's scores on the
   "unseen" test texts, whose most similar training text has a similarity
   below UNSEEN_MAX_SIMILARITY.

Usage:
    uv run python classify.py
    uv run python classify.py --sample 10000   # quick test on a subset

Inputs:  outputs/dataset.csv, cache/spacy.tsv, cache/static_vectors.npy,
         cache/contextual_embeddings.npy
Outputs: outputs/results.json
         outputs/predictions.csv     test texts with the three predictions
         outputs/confusion_matrices.pdf/.png
"""

import argparse
import csv
import json
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from matplotlib.colors import LinearSegmentedColormap
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
OUT_DIR = Path("outputs")
CACHE_DIR = Path("cache")
SEED = 451
TEST_SIZE = 0.20
EMOTIONS = ["joy", "sadness", "surprise", "anger", "neutral"]
ALPHA_GRID = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]  # regularisation strength (1/C)
CV_FOLDS = 3
MAX_ITER = 3000
N_JOBS = max(1, (os.cpu_count() or 2) - 1)
# Near-duplicate check: a test text is "unseen" if no training text reaches
# this cosine similarity; the levels are reported as shares of the test set.
UNSEEN_MAX_SIMILARITY = 0.5
SIMILARITY_LEVELS = [0.5, 0.8, 0.9]
NAMES = {
    "tfidf": "TF-IDF (lemmas, 1-2-grams)",
    "static": "fastText (mean of word vectors)",
    "contextual": "Sentence-BERT (multilingual)",
}
SHORT = {"tfidf": "TF-IDF", "static": "fastText", "contextual": "Sentence-BERT"}
INK, INK_2 = "#191919", "#666666"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load():
    with open(OUT_DIR / "dataset.csv", encoding="utf-8", newline="") as f:
        dataset = list(csv.DictReader(f))
    with open(CACHE_DIR / "spacy.tsv", encoding="utf-8", newline="") as f:
        lemmas = [row["lemmas"] for row in csv.DictReader(f, delimiter="\t")]
    static = np.load(CACHE_DIR / "static_vectors.npy")
    contextual = np.load(CACHE_DIR / "contextual_embeddings.npy")
    n = len(dataset)
    if not len(lemmas) == len(static) == len(contextual) == n:
        raise SystemExit("Cached features do not match the dataset; rerun the steps")
    texts = np.array([row["text"] for row in dataset], dtype=object)
    y = np.array([row["emotion"] for row in dataset])
    return texts, np.array(lemmas, dtype=object), static, contextual, y


# ---------------------------------------------------------------------------
# Representations + classifier
# ---------------------------------------------------------------------------
def logistic_regression():
    return LogisticRegression(max_iter=MAX_ITER, random_state=SEED)


def make_pipelines():
    """One Pipeline per representation: feature step(s) + logistic regression."""
    tfidf = TfidfVectorizer(
        tokenizer=str.split,  # lemmas are already tokenized by spaCy
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, 2),
        min_df=2,  # drop n-grams seen in only one training text
        sublinear_tf=True,  # 1 + log(tf)
    )
    return {
        "tfidf": Pipeline([("tfidf", tfidf), ("lr", logistic_regression())]),
        "static": Pipeline(
            [("scale", StandardScaler()), ("lr", logistic_regression())]
        ),
        "contextual": Pipeline(
            [("scale", StandardScaler()), ("lr", logistic_regression())]
        ),
    }


def describe_features(matrix):
    """Dimensionality and sparsity of a feature matrix (training set)."""
    n_rows, n_cols = matrix.shape
    nonzero = matrix.nnz if sp.issparse(matrix) else int(np.count_nonzero(matrix))
    return {
        "dimensions": int(n_cols),
        "sparsity": round(1 - nonzero / (n_rows * n_cols), 6),
        "mean_nonzero_per_text": round(nonzero / n_rows, 1),
        "sparse_storage": bool(sp.issparse(matrix)),
    }


# ---------------------------------------------------------------------------
# Near-duplicate check
# ---------------------------------------------------------------------------
def nearest_training_text(texts, train, test, chunk=1000):
    """For every test text, the most similar training text.

    Texts are word-form TF-IDF vectors (vocabulary and IDF from the training
    texts), L2-normalised, so their dot product is the cosine similarity.
    Returns the similarity and the dataset index of the nearest training text.
    """
    vectorizer = TfidfVectorizer(token_pattern=r"\S+")
    train_matrix = vectorizer.fit_transform(texts[train]).T.tocsc()
    test_matrix = vectorizer.transform(texts[test])
    similarity = np.zeros(len(test))
    nearest = np.zeros(len(test), dtype=int)
    for start in range(0, len(test), chunk):
        block = test_matrix[start : start + chunk] @ train_matrix
        similarity[start : start + chunk] = block.max(axis=1).toarray().ravel()
        nearest[start : start + chunk] = np.asarray(block.argmax(axis=1)).ravel()
    return similarity, train[nearest]


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate(y_true, y_pred):
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=EMOTIONS, average=None, zero_division=0
    )
    pm, rm, fm, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=EMOTIONS, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=EMOTIONS)
    errors = [
        {"true": EMOTIONS[i], "predicted": EMOTIONS[j], "count": int(cm[i, j])}
        for i in range(len(EMOTIONS))
        for j in range(len(EMOTIONS))
        if i != j
    ]
    errors.sort(key=lambda e: -e["count"])
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision_macro": round(pm, 4),
        "recall_macro": round(rm, 4),
        "f1_macro": round(fm, 4),
        "per_class": {
            e: {
                "precision": round(p[i], 4),
                "recall": round(r[i], 4),
                "f1": round(f[i], 4),
                "support": int(s[i]),
            }
            for i, e in enumerate(EMOTIONS)
        },
        "confusion_matrix": cm.tolist(),
        "top_confusions": errors[:6],
    }


def summarize(y_true, y_pred):
    """Accuracy and macro F1 only (for the subset of unseen test texts)."""
    return {
        "texts": len(y_true),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "f1_macro": round(
            f1_score(y_true, y_pred, labels=EMOTIONS, average="macro", zero_division=0),
            4,
        ),
    }


def plot_confusion_matrices(results):
    ramp = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#1757ac", "#0e3d7e"]
    cmap = LinearSegmentedColormap.from_list("blue", ramp)
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9), sharey=True)
    for k, (ax, name) in enumerate(zip(axes, NAMES)):
        cm = np.array(results[name]["test"]["confusion_matrix"], dtype=float)
        share = 100 * cm / cm.sum(axis=1, keepdims=True)  # row = true class
        image = ax.imshow(share, cmap=cmap, vmin=0, vmax=100)
        for i in range(len(EMOTIONS)):
            for j in range(len(EMOTIONS)):
                ax.text(
                    j,
                    i,
                    f"{share[i, j]:.0f}",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="white" if share[i, j] > 55 else INK,
                )
        ax.set_xticks(range(len(EMOTIONS)), EMOTIONS, rotation=45, ha="right")
        ax.set_yticks(range(len(EMOTIONS)), EMOTIONS)
        ax.tick_params(length=0, colors=INK_2, labelsize=8)
        for spine in ax.spines.values():
            spine.set_visible(False)
        acc = results[name]["test"]["accuracy"]
        ax.set_title(
            f"({'abc'[k]}) {SHORT[name]}, acc. {acc:.3f}", fontsize=8.5, color=INK
        )
        ax.set_xlabel("Predicted", color=INK_2, fontsize=8)
    axes[0].set_ylabel("True", color=INK_2, fontsize=8)
    bar = fig.colorbar(image, ax=axes, fraction=0.025, pad=0.02)
    bar.set_label("% of the true class", color=INK_2, fontsize=8)
    bar.ax.tick_params(labelsize=7, colors=INK_2)
    bar.outline.set_visible(False)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"confusion_matrices.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sample", type=int, default=None, help="random N texts")
    args = parser.parse_args()

    texts, lemmas, static, contextual, y = load()
    index = np.arange(len(y))
    if args.sample:
        index, _ = train_test_split(
            index, train_size=args.sample, stratify=y, random_state=SEED
        )

    # 1. One stratified train/test split, shared by all representations.
    train, test = train_test_split(
        index, test_size=TEST_SIZE, stratify=y[index], random_state=SEED
    )
    inputs = {"tfidf": lemmas, "static": static, "contextual": contextual}
    print(
        f"Train {len(train)}, test {len(test)}; "
        f"alpha grid {ALPHA_GRID}, {CV_FOLDS}-fold CV"
    )

    results = {
        "seed": SEED,
        "test_size": TEST_SIZE,
        "n_train": len(train),
        "n_test": len(test),
        "train_class_counts": {e: int((y[train] == e).sum()) for e in EMOTIONS},
        "test_class_counts": {e: int((y[test] == e).sum()) for e in EMOTIONS},
        "alpha_grid": ALPHA_GRID,
        "cv_folds": CV_FOLDS,
    }
    baseline = DummyClassifier(strategy="most_frequent").fit(static[train], y[train])
    baseline_pred = baseline.predict(static[test])
    results["majority_baseline"] = evaluate(y[test], baseline_pred)

    # 5 (computed first, used below). Nearest training text of every test text.
    similarity, nearest = nearest_training_text(texts, train, test)
    unseen = similarity < UNSEEN_MAX_SIMILARITY
    results["near_duplicates"] = {
        "share_of_test_with_similarity_at_least": {
            str(level): round(float((similarity >= level).mean()), 4)
            for level in SIMILARITY_LEVELS
        },
        "unseen_max_similarity": UNSEEN_MAX_SIMILARITY,
        "unseen_test_texts": int(unseen.sum()),
        "unseen_test_class_counts": {
            e: int((y[test][unseen] == e).sum()) for e in EMOTIONS
        },
        "nearest_neighbour_baseline": summarize(y[test], y[nearest]),
        "nearest_neighbour_baseline_unseen": summarize(
            y[test][unseen], y[nearest][unseen]
        ),
        "majority_baseline_unseen": summarize(y[test][unseen], baseline_pred[unseen]),
    }
    nd = results["near_duplicates"]
    print(
        "Test texts with a training text of similarity >= 0.8: "
        f"{nd['share_of_test_with_similarity_at_least']['0.8']:.1%}; unseen "
        f"(< {UNSEEN_MAX_SIMILARITY}): {nd['unseen_test_texts']}; nearest-neighbour "
        f"baseline acc {nd['nearest_neighbour_baseline']['accuracy']:.4f}"
    )
    predictions = {}

    # 2-3. Representation + logistic regression, alpha chosen by CV on train.
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    for name, pipeline in make_pipelines().items():
        X = inputs[name]
        start = time.time()
        search = GridSearchCV(
            pipeline,
            {"lr__alpha": ALPHA_GRID},
            scoring="f1_macro",
            cv=cv,
            n_jobs=N_JOBS,
        )
        search.fit(X[train], y[train])
        seconds = time.time() - start
        best = search.best_estimator_
        features = best[:-1].transform(X[train])  # what the classifier sees
        predictions[name] = best.predict(X[test])
        results[name] = {
            "description": NAMES[name],
            "features": describe_features(features),
            "best_alpha": search.best_params_["lr__alpha"],
            "cv_f1_macro": {
                str(a): round(s, 4)
                for a, s in zip(ALPHA_GRID, search.cv_results_["mean_test_score"])
            },
            "fit_seconds": round(seconds, 1),
            "test": evaluate(y[test], predictions[name]),
            "test_unseen": summarize(y[test][unseen], predictions[name][unseen]),
        }
        r = results[name]
        print(
            f"{name:10s} dim {r['features']['dimensions']:>7} "
            f"sparsity {r['features']['sparsity']:.4f}  alpha={r['best_alpha']:<5} "
            f"acc {r['test']['accuracy']:.4f}  F1 {r['test']['f1_macro']:.4f}  "
            f"unseen acc {r['test_unseen']['accuracy']:.4f}  ({seconds:.0f} s)"
        )

    # 4. Outputs.
    agree = predictions["tfidf"] == predictions["static"]
    agree &= predictions["static"] == predictions["contextual"]
    all_wrong = np.logical_and.reduce([predictions[n] != y[test] for n in NAMES])
    results["all_three_agree_share"] = round(float(agree.mean()), 4)
    results["all_three_wrong_share"] = round(float(all_wrong.mean()), 4)
    with open(OUT_DIR / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    with open(OUT_DIR / "predictions.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "true", *NAMES, "nearest_train_similarity"])
        for k, i in enumerate(test):
            writer.writerow([
                texts[i],
                y[i],
                *(predictions[n][k] for n in NAMES),
                round(float(similarity[k]), 3),
            ])
    plot_confusion_matrices(results)
    print(f"Majority baseline accuracy {results['majority_baseline']['accuracy']}")
    print(f"Wrote {OUT_DIR}/results.json, predictions.csv, confusion_matrices")


if __name__ == "__main__":
    main()
