# vim: set ft=python tw=88 nu ai et ts=4 sw=4:

"""Task 5, part 2: linguistic analysis of the emotion dataset.

Uses the spaCy annotations cached by preprocess.py (cache/spacy.tsv).

    Text length     words per text (whitespace tokens; the texts have no
                    punctuation), compared across the five classes.
    Vocabulary      content lemmas: stop words removed and only content parts
                    of speech kept (see CONTENT_POS, EXTRA_STOP_LEMMAS). Most
                    frequent lemmas per
                    class, how much the top lists overlap between classes,
                    and the most class-specific lemmas (frequency in the class
                    relative to the whole dataset). One word cloud per class.
    Parts of speech universal POS tags of all tokens, as the share of each
                    tag within each class.

Usage:
    uv run python analyze_text.py

Inputs:  outputs/dataset.csv, cache/spacy.tsv
Outputs: outputs/analysis.json
         outputs/top_words.csv
         outputs/lengths.pdf/.png, outputs/wordclouds.pdf/.png, outputs/pos.pdf/.png
"""

import csv
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import spacy
from matplotlib.colors import LinearSegmentedColormap
from wordcloud import WordCloud

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
OUT_DIR = Path("outputs")
CACHE_DIR = Path("cache")
SPACY_MODEL = "lt_core_news_lg"
EMOTIONS = ["joy", "sadness", "surprise", "anger", "neutral"]
# One fixed colour per class, used in every figure (colour-blind checked).
COLORS = dict(zip(EMOTIONS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
INK, INK_2, GRID = "#191919", "#666666", "#e7e7e7"
TOP_N = 15  # most frequent lemmas per class
SPECIFIC_MIN_COUNT = 30  # minimum class count for the class-specific lemmas
POS_SHOWN = 12  # most frequent POS tags in the figure; the rest are "other"
# Stop-word removal. spaCy's Lithuanian list (1,314 words) is mostly pronoun
# forms and interjections; it lacks the most frequent function words of this
# corpus (yra, čia, labai, daug, ...). So a token is kept only if (1) neither
# its form nor its lemma is in spaCy's list, (2) its POS tag is a content
# class, and (3) its lemma is not one of the frequent auxiliary/modal verbs
# and function adverbs below (taken from the top of the frequency list).
CONTENT_POS = {"NOUN", "PROPN", "VERB", "ADJ", "ADV", "INTJ"}
EXTRA_STOP_LEMMAS = {
    "būti", "nebūti", "galėti", "negalėti", "turėti", "neturėti", "reikėti",
    "tapti", "čia", "ten", "daug", "labai", "dabar", "todėl", "tiek", "tada",
}  # fmt: skip

plt.rcParams.update({
    "font.size": 9,
    "axes.edgecolor": "#c2c2c2",
    "axes.labelcolor": INK_2,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load():
    """Return a list of dicts: emotion, n_words, lemmas, content, pos."""
    with open(OUT_DIR / "dataset.csv", encoding="utf-8", newline="") as f:
        dataset = list(csv.DictReader(f))
    with open(CACHE_DIR / "spacy.tsv", encoding="utf-8", newline="") as f:
        annotations = list(csv.DictReader(f, delimiter="\t"))
    if len(annotations) != len(dataset):
        raise SystemExit("cache/spacy.tsv does not match the dataset; rerun preprocess")

    stop_words = spacy.load(SPACY_MODEL, exclude=["parser", "ner"]).Defaults.stop_words
    stop_lemmas = stop_words | EXTRA_STOP_LEMMAS
    rows = []
    for item, ann in zip(dataset, annotations):
        lemmas = ann["lemmas"].split()
        pos = ann["pos"].split()
        stop = ann["stop"].split()
        # Content lemmas: alphabetic, content POS, not a stop word.
        content = [
            lemma
            for lemma, tag, s in zip(lemmas, pos, stop)
            if s == "0"
            and tag in CONTENT_POS
            and lemma.isalpha()
            and lemma not in stop_lemmas
        ]
        rows.append({
            "emotion": item["emotion"],
            "n_words": len(item["text"].split()),
            "content": content,
            "pos": pos,
        })
    return rows


def length_analysis(rows):
    lengths = {
        e: np.array([r["n_words"] for r in rows if r["emotion"] == e]) for e in EMOTIONS
    }
    stats = {
        e: {
            "mean": round(float(v.mean()), 2),
            "median": float(np.median(v)),
            "std": round(float(v.std()), 2),
            "min": int(v.min()),
            "max": int(v.max()),
        }
        for e, v in lengths.items()
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    box = ax1.boxplot(
        [lengths[e] for e in EMOTIONS],
        tick_labels=EMOTIONS,
        patch_artist=True,
        widths=0.55,
        showfliers=False,
        medianprops={"color": INK, "linewidth": 1.5},
    )
    for patch, e in zip(box["boxes"], EMOTIONS):
        patch.set(facecolor=COLORS[e], edgecolor="white", alpha=0.9)
    means = [lengths[e].mean() for e in EMOTIONS]
    ax1.plot(range(1, 6), means, "D", color=INK, markersize=4, label="mean")
    ax1.set_ylabel("Words per text")
    ax1.set_title("(a) Text length by class (outliers hidden)", fontsize=9, color=INK)
    ax1.legend(frameon=False, fontsize=8)
    ax1.grid(axis="y", color=GRID, linewidth=0.6)
    ax1.set_axisbelow(True)

    max_len = max(v.max() for v in lengths.values())
    bins = np.arange(1, max_len + 2) - 0.5
    for e in EMOTIONS:
        ax2.hist(
            lengths[e],
            bins=bins,
            density=True,
            histtype="step",
            linewidth=1.8,
            color=COLORS[e],
            label=e,
        )
    ax2.set_xlim(0.5, 25.5)
    ax2.set_xlabel("Words per text")
    ax2.set_ylabel("Share of texts in the class")
    ax2.set_title("(b) Length distribution by class", fontsize=9, color=INK)
    ax2.legend(frameon=False, fontsize=8)
    ax2.grid(axis="y", color=GRID, linewidth=0.6)
    ax2.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "lengths")
    return stats


def vocabulary_analysis(rows):
    counts = {e: Counter() for e in EMOTIONS}
    for r in rows:
        counts[r["emotion"]].update(r["content"])
    overall = sum(counts.values(), Counter())
    total_all = sum(overall.values())

    top, specific, per_class = {}, {}, {}
    for e in EMOTIONS:
        total = sum(counts[e].values())
        top[e] = [
            (w, c, round(1000 * c / total, 2)) for w, c in counts[e].most_common(TOP_N)
        ]
        # Class-specific lemmas: how many times more frequent in the class
        # than in the whole dataset (relative frequencies).
        ratio = {
            w: (c / total) / (overall[w] / total_all)
            for w, c in counts[e].items()
            if c >= SPECIFIC_MIN_COUNT
        }
        specific[e] = [
            (w, counts[e][w], round(r, 2))
            for w, r in sorted(ratio.items(), key=lambda x: -x[1])[:TOP_N]
        ]
        per_class[e] = {"content_lemmas": total, "distinct_lemmas": len(counts[e])}

    # Overlap of the top-N lists (Jaccard index).
    sets = {e: {w for w, _, _ in top[e]} for e in EMOTIONS}
    overlap = {
        f"{a}-{b}": round(len(sets[a] & sets[b]) / len(sets[a] | sets[b]), 2)
        for a, b in combinations(EMOTIONS, 2)
    }
    shared_by_all = sorted(set.intersection(*sets.values()))

    with open(OUT_DIR / "top_words.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["emotion", "rank", "lemma", "count", "per_1000"])
        for e in EMOTIONS:
            for rank, (w, c, pm) in enumerate(top[e], start=1):
                writer.writerow([e, rank, w, c, pm])

    # Word clouds: one per class plus the whole dataset.
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.0))
    panels = [(e, counts[e]) for e in EMOTIONS] + [("all classes", overall)]
    for ax, (name, freq) in zip(axes.flat, panels):
        cloud = WordCloud(
            width=800,
            height=500,
            background_color="white",
            max_words=60,
            color_func=lambda *args, **kwargs: "#0f4a96",  # one ink; size = frequency
            random_state=451,
        ).generate_from_frequencies(dict(freq.most_common(200)))
        ax.imshow(cloud, interpolation="bilinear")
        ax.set_title(name, fontsize=10, color=INK)
        ax.axis("off")
    fig.tight_layout()
    save(fig, "wordclouds")

    return {
        "per_class": per_class,
        "top_lemmas": top,
        "class_specific_lemmas": specific,
        "top_overlap_jaccard": overlap,
        "top_lemmas_shared_by_all_classes": shared_by_all,
    }


def pos_analysis(rows):
    counts = {e: Counter() for e in EMOTIONS}
    for r in rows:
        counts[r["emotion"]].update(r["pos"])
    overall = sum(counts.values(), Counter())
    tags = [t for t, _ in overall.most_common(POS_SHOWN)]
    shares = {}
    for e in EMOTIONS:
        total = sum(counts[e].values())
        shares[e] = {t: 100 * counts[e][t] / total for t in overall}
    matrix = np.array(
        [[shares[e][t] for e in EMOTIONS] for t in tags]
        + [[sum(shares[e][t] for t in overall if t not in tags) for e in EMOTIONS]]
    )
    labels = tags + ["other"]

    # Heatmap of percentages, one blue ramp (light = rare, dark = frequent).
    ramp = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
    cmap = LinearSegmentedColormap.from_list("blue", ramp)
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    image = ax.imshow(matrix, cmap=cmap, aspect="auto")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            dark = value > 0.55 * matrix.max()
            ax.text(
                j,
                i,
                f"{value:.1f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if dark else INK,
            )
    ax.set_xticks(range(len(EMOTIONS)), EMOTIONS)
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(image, ax=ax, fraction=0.04, pad=0.03)
    bar.set_label("% of tokens in the class")
    bar.outline.set_visible(False)
    fig.tight_layout()
    save(fig, "pos")

    return {
        "tags_by_frequency": [t for t, _ in overall.most_common()],
        "share_percent": {
            e: {t: round(shares[e][t], 2) for t, _ in overall.most_common()}
            for e in EMOTIONS
        },
    }


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    rows = load()
    results = {
        "texts": len(rows),
        "length_words": length_analysis(rows),
        "vocabulary": vocabulary_analysis(rows),
        "pos": pos_analysis(rows),
    }
    with open(OUT_DIR / "analysis.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(json.dumps(results["length_words"], indent=2))
    for e in EMOTIONS:
        print(e, [w for w, _, _ in results["vocabulary"]["top_lemmas"][e]])
    print(f"Wrote {OUT_DIR}/analysis.json, top_words.csv, lengths, wordclouds, pos")


if __name__ == "__main__":
    main()
