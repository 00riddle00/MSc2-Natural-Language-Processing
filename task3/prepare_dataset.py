# vim: set ft=python tw=88 nu ai et ts=4 sw=4:

"""Task 3, part 3: prepare a Lithuanian TTS dataset from the EMO corpus.

Reads the recordings directly out of one part of the split WAV archive of the
Lithuanian Emotional Speech Corpus (see zip_part.py), selects one speaker and
one emotion, and writes them in the Coqui TTS (LJSpeech) format:

    dataset/
    ├── wavs/0001.wav, 0002.wav, ...
    ├── metadata_train.csv   (90 %)
    ├── metadata_val.csv     (10 %)
    └── sources.csv          (new name -> original corpus file)

Each metadata line is "id|transcription|model text". The transcription is the
original text from the corpus. The model text is the same text with the
Lithuanian letters that YourTTS's character set lacks replaced by unused
characters of that set (see CHAR_MAP); the LJSpeech formatter of Coqui TTS
reads this third column, so the fine-tuning in finetune.py can use it.

By default, the speaker-emotion pair with the most complete recordings in the
archive part is selected; --speaker and --emotion select one explicitly.

Usage:
    uv run python prepare_dataset.py                       # largest pair
    uv run python prepare_dataset.py --speaker 07 --emotion Z
    uv run python prepare_dataset.py --list                # pairs in the part

Inputs:  data/emo-wavs.zip.NNN, data/metadata.csv (from the EMO metadata bundle)
Outputs: dataset/, outputs/dataset.json, outputs/durations.pdf/.png
"""

import argparse
import csv
import io
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

import zip_part

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEED = 451
VAL_FRACTION = 0.10  # task requirement: 90 % training, 10 % validation
EMOTIONS = {
    "D": "joy (džiaugsmas)",
    "L": "sadness (liūdesys)",
    "N": "surprise (nuostaba)",
    "P": "anger (pyktis)",
    "Z": "neutral (neutrali)",
}
# Lithuanian letters missing from the YourTTS character set, written with
# characters that are in the set but unused in its English training data.
CHAR_MAP = str.maketrans({"č": "ч", "š": "ш", "ž": "ж", "ė": "ē", "į": "ī", "ų": "ǔ"})

DATA = Path("data")
METADATA = DATA / "metadata.csv"
DATASET = Path("dataset")
OUT = Path("outputs")
# Corpus file names: {speaker}{session}-{sex}{age group}{emotion}-{number}.wav
NAME_RE = re.compile(r"(\d{2})(\d{2})-([FM])([234])([DLNPZ])-(\d{4})\.wav$")


def to_model_text(text):
    """Lower-case the text and map the missing Lithuanian letters (CHAR_MAP)."""
    return text.lower().translate(CHAR_MAP)


def find_part():
    parts = sorted(DATA.glob("emo-wavs.zip.*"))
    if not parts:
        raise SystemExit("No data/emo-wavs.zip.NNN part found; see README.md")
    return parts[0]


def load_transcriptions():
    """Map corpus file name (e.g. 0701-F2D-0001.wav) to its transcription."""
    texts = {}
    with open(METADATA, encoding="utf-8") as f:
        for line in f:
            path, _, text = line.rstrip("\n").split("|", 2)
            texts[Path(path).name] = text
    return texts


def group_entries(entries, texts):
    """Group the complete, transcribed WAVs of the part by (speaker, emotion)."""
    groups = defaultdict(list)
    for e in entries:
        m = NAME_RE.search(e.name)
        if m and Path(e.name).name in texts:
            speaker, emotion = m.group(1), m.group(5)
            groups[speaker, emotion].append(e)
    return groups


def plot_durations(durations, path, title):
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.hist(durations, bins=20, color="C0", edgecolor="white")
    ax.axvline(np.mean(durations), color="C1", ls="--", label="mean")
    ax.set(xlabel="Duration (s)", ylabel="Number of recordings", title=title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--speaker", help="two-digit speaker code, e.g. 07")
    parser.add_argument("--emotion", choices=sorted(EMOTIONS), help="emotion code")
    parser.add_argument("--list", action="store_true", help="list pairs and exit")
    args = parser.parse_args()

    part = find_part()
    texts = load_transcriptions()
    entries = zip_part.scan(part)
    groups = group_entries(entries, texts)
    wav_count = sum(len(v) for v in groups.values())
    print(f"{part}: {len(entries)} complete files, {wav_count} transcribed WAVs")

    if args.list or not groups:
        for (spk, emo), es in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            print(f"  speaker {spk}, emotion {emo}: {len(es)} recordings")
        return

    if args.speaker or args.emotion:
        key = (args.speaker, args.emotion)
        if key not in groups:
            raise SystemExit(f"No recordings for speaker/emotion {key}; try --list")
    else:
        key = max(groups, key=lambda k: len(groups[k]))
    speaker, emotion = key
    selected = sorted(groups[key], key=lambda e: Path(e.name).name)

    # Extract, renaming to 0001.wav, 0002.wav, ... in corpus order
    wav_dir = DATASET / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    rows, durations, params = [], [], set()
    for i, e in enumerate(selected, start=1):
        data = zip_part.read(part, e)
        new_id = f"{i:04d}"
        (wav_dir / f"{new_id}.wav").write_bytes(data)
        info = sf.info(io.BytesIO(data))
        params.add((info.samplerate, info.subtype, info.channels))
        durations.append(info.frames / info.samplerate)
        original = Path(e.name).name
        rows.append((new_id, original, texts[original]))

    # 90/10 split, shuffled with a fixed seed
    order = list(range(len(rows)))
    random.Random(SEED).shuffle(order)
    n_val = max(1, round(VAL_FRACTION * len(rows)))
    val_idx = set(order[:n_val])
    for name, keep in (("metadata_train.csv", False), ("metadata_val.csv", True)):
        with open(DATASET / name, "w", encoding="utf-8") as f:
            for i, (new_id, _, text) in enumerate(rows):
                if (i in val_idx) == keep:
                    f.write(f"{new_id}|{text}|{to_model_text(text)}\n")
    with open(DATASET / "sources.csv", "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([("id", "corpus_file", "transcription"), *rows])

    d = np.array(durations)
    (samplerate, subtype, channels), *rest = sorted(params)
    stats = {
        "archive_part": part.name,
        "speaker": speaker,
        "sex_age_group": NAME_RE.search(selected[0].name).group(3, 4),
        "emotion": f"{emotion} - {EMOTIONS[emotion]}",
        "recordings": len(rows),
        "total_duration_s": round(float(d.sum()), 1),
        "total_duration_min": round(float(d.sum()) / 60, 2),
        "min_duration_s": round(float(d.min()), 2),
        "max_duration_s": round(float(d.max()), 2),
        "mean_duration_s": round(float(d.mean()), 2),
        "median_duration_s": round(float(np.median(d)), 2),
        "sampling_rate_hz": samplerate,
        "sample_format": subtype,
        "channels": channels,
        "uniform_audio_parameters": not rest,
        "train_recordings": len(rows) - n_val,
        "val_recordings": n_val,
        "pairs_in_part": {f"{s}-{e}": len(v) for (s, e), v in sorted(groups.items())},
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "dataset.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n"
    )
    plot_durations(
        d,
        OUT / "durations",
        f"Recording durations (speaker {speaker}, emotion {emotion}, n={len(d)})",
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
