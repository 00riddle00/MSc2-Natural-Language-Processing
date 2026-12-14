# vim: set ft=python tw=88 nu ai et ts=4 sw=4:

"""Task 5, part 1: build the text emotion dataset from the EMO corpus metadata.

The Lithuanian Emotional Speech Corpus (EMO) lists every recording in
metadata.csv as "path|speaker|transcription". The emotion is not a separate
column: it is the first folder of the path (wavs/<emotion>/...). Many speakers
read the same sentence, so one text appears many times, and a few texts were
read with more than one emotion.

Steps (as in the task description):
    1. extract (text, emotion) from every metadata line;
    2. find the texts that carry more than one emotion label and drop them;
    3. drop duplicate texts, so that each text appears once;
    4. save the result as CSV (text, emotion).

Usage:
    uv run python prepare_dataset.py
    uv run python prepare_dataset.py --metadata path/to/metadata.csv

Inputs:  metadata.csv of the EMO corpus (default: data/metadata.csv)
Outputs: outputs/dataset.csv              text,emotion (one row per unique text)
         outputs/multi_label_texts.csv    the excluded texts and their labels
         outputs/dataset.json             counts for the report
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
OUT_DIR = Path("outputs")
DEFAULT_METADATA = Path("data/metadata.csv")
# Corpus emotion codes (Lithuanian initials) and the labels used in this task.
EMOTIONS = {
    "D": "joy",  # džiaugsmas
    "L": "sadness",  # liūdesys
    "N": "surprise",  # nuostaba
    "P": "anger",  # pyktis
    "Z": "neutral",  # neutrali
}


def read_metadata(path):
    """Return a list of (text, emotion code) pairs, one per recording.

    The emotion code is read from the folder (wavs/<code>/...) and checked
    against the code in the file name ({speaker}{session}-{sex}{age}{code}-NNNN).
    """
    pairs = []
    with open(path, encoding="utf-8", newline="") as f:
        for line_no, row in enumerate(csv.reader(f, delimiter="|"), start=1):
            wav_path, _speaker, text = row
            code = wav_path.split("/")[1]
            name_code = Path(wav_path).stem.split("-")[1][-1]
            if code not in EMOTIONS or code != name_code:
                raise ValueError(f"line {line_no}: unexpected emotion in {wav_path}")
            pairs.append((text.strip(), code))
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    args = parser.parse_args()
    OUT_DIR.mkdir(exist_ok=True)

    # 1. Extract (text, emotion) pairs.
    pairs = read_metadata(args.metadata)
    print(f"Recordings (text samples) in metadata: {len(pairs)}")

    # 2. Texts associated with more than one emotion label.
    labels = defaultdict(Counter)  # text -> Counter of emotion codes
    for text, code in pairs:
        labels[text][code] += 1
    multi = {t: c for t, c in labels.items() if len(c) > 1}
    kept = [(t, c) for t, c in pairs if t not in multi]
    print(
        f"Unique texts: {len(labels)}; with several labels: {len(multi)} "
        f"({len(pairs) - len(kept)} samples excluded)"
    )

    # 3. Remove duplicates: keep the first occurrence of each text.
    seen = set()
    dataset = []
    for text, code in kept:
        if text not in seen:
            seen.add(text)
            dataset.append((text, EMOTIONS[code]))
    print(f"Samples before duplicate removal: {len(kept)}; after: {len(dataset)}")

    # 4. Save.
    with open(OUT_DIR / "dataset.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "emotion"])
        writer.writerows(dataset)
    with open(
        OUT_DIR / "multi_label_texts.csv", "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["text", "emotions", "recordings"])
        for text, counts in sorted(multi.items()):
            emotions = " ".join(EMOTIONS[c] for c in sorted(counts))
            writer.writerow([text, emotions, sum(counts.values())])

    class_counts = Counter(emotion for _, emotion in dataset)
    stats = {
        "metadata": str(args.metadata),
        "samples_in_metadata": len(pairs),
        "samples_per_emotion_in_metadata": {
            EMOTIONS[c]: n for c, n in sorted(Counter(c for _, c in pairs).items())
        },
        "unique_texts": len(labels),
        "multi_label_texts": len(multi),
        "multi_label_label_counts": {
            str(k): v
            for k, v in sorted(Counter(len(c) for c in multi.values()).items())
        },
        "samples_excluded_multi_label": len(pairs) - len(kept),
        "samples_before_dedup": len(kept),
        "samples_after_dedup": len(dataset),
        "duplicates_removed": len(kept) - len(dataset),
        "class_counts": {e: class_counts[e] for e in EMOTIONS.values()},
        "class_shares": {
            e: round(class_counts[e] / len(dataset), 4) for e in EMOTIONS.values()
        },
    }
    with open(OUT_DIR / "dataset.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print("Class counts:", stats["class_counts"])
    print(f"Wrote {OUT_DIR}/dataset.csv, multi_label_texts.csv, dataset.json")


if __name__ == "__main__":
    main()
