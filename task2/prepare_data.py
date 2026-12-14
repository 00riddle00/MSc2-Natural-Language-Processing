# vim: set ft=python tw=88 nu ai et ts=4 sw=4:

"""Task 2, part 1: prepare the 10-word dataset from Google Speech Commands.

Downloads Speech Commands v0.02 (Warden 2018), extracts the 10 selected words and
the background noise recordings, assigns every recording to the training,
validation or test set by speaker, checks that no speaker appears in two sets and
collects the dataset statistics for the report.

The split follows the dataset's own validation_list.txt and testing_list.txt.
They assign recordings by a hash of the speaker ID, so all recordings of one
speaker land in the same set. This script checks that property itself instead
of relying on it.

Usage:
    uv run python prepare_data.py

Outputs: data/speech_commands/ (extracted audio), data/splits.csv,
         outputs/dataset.json
"""

import csv
import hashlib
import json
import tarfile
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
URL = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
# SHA-256 of the intact archive (2,428,923,189 bytes). A broken download is
# otherwise easy to miss: tarfile stops at the first damaged block without an
# error and extracts only the files before it.
SHA256 = "af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58"
WORDS = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]
NOISE_DIR = "_background_noise_"
# Noise statistics: frequency bands (lower edges; the last band ends at the
# Nyquist frequency) and the frame length of the loudness spread.
NOISE_BAND_EDGES_HZ = [0, 500, 2000, 4000]
NOISE_FRAME_S = 0.1

DATA = Path("data")
ARCHIVE = DATA / "speech_commands_v0.02.tar.gz"
ROOT = DATA / "speech_commands"  # extracted subset
SPLITS_CSV = DATA / "splits.csv"
SPLITS = ["train", "val", "test"]
OUT = Path("outputs")

# Top-level entries of the archive that are extracted; the other 25 words are
# skipped.
KEEP = set(WORDS) | {NOISE_DIR, "validation_list.txt", "testing_list.txt"}
KEEP |= {"README.md", "LICENSE"}


# ---------------------------------------------------------------------------
# 1. Download and extract
# ---------------------------------------------------------------------------
def download():
    if ARCHIVE.exists():
        print(f"Archive already downloaded: {ARCHIVE}")
        return
    DATA.mkdir(exist_ok=True)
    print(f"Downloading {URL} (2.3 GB) ...")
    tmp = ARCHIVE.with_suffix(".part")
    done = [0]

    def progress(blocks, block_size, total):
        pct = int(100 * blocks * block_size / total) if total > 0 else 0
        if pct >= done[0] + 10:
            done[0] = pct - pct % 10
            print(f"  {done[0]} %")

    urllib.request.urlretrieve(URL, tmp, progress)
    tmp.rename(ARCHIVE)


def verify():
    """Stop if the archive is damaged; delete it so that it is downloaded again."""
    print(f"Checking the SHA-256 checksum of {ARCHIVE} ...")
    digest = hashlib.sha256()
    with ARCHIVE.open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    if digest.hexdigest() != SHA256:
        ARCHIVE.unlink()
        raise SystemExit(
            f"{ARCHIVE} is damaged (checksum mismatch) and was deleted. Run the"
            " script again to download it again."
        )


def extract():
    if (ROOT / "testing_list.txt").exists():
        print(f"Already extracted: {ROOT}")
        return
    print(f"Extracting the 10 words and the noise recordings into {ROOT} ...")
    with tarfile.open(ARCHIVE, "r:gz") as tar:
        members = [
            m for m in tar if Path(m.name).parts and Path(m.name).parts[0] in KEEP
        ]
        tar.extractall(ROOT, members=members, filter="data")
    missing = [name for name in sorted(KEEP) if not (ROOT / name).exists()]
    if missing:
        raise SystemExit(f"Not found in the archive: {', '.join(missing)}")


# ---------------------------------------------------------------------------
# 2. Speaker-independent split
# ---------------------------------------------------------------------------
def speaker_of(path):
    """Speaker ID from a file name such as 'yes/0a7c2a8d_nohash_1.wav'."""
    return Path(path).name.split("_nohash_")[0]


def split_recordings():
    """Assign every recording of the 10 words to train, val or test."""
    lists = {}
    for split, name in [("val", "validation_list.txt"), ("test", "testing_list.txt")]:
        lines = (ROOT / name).read_text().split()
        lists[split] = {p for p in lines if p.split("/")[0] in WORDS}
    rows = []
    for word in WORDS:
        for wav in sorted((ROOT / word).glob("*.wav")):
            rel = f"{word}/{wav.name}"
            split = next((s for s in ("val", "test") if rel in lists[s]), "train")
            rows.append(
                {"path": rel, "word": word, "speaker": speaker_of(rel), "split": split}
            )
    return rows


def check_no_overlap(rows):
    """Speakers shared by two sets; the split is only valid if all are 0."""
    speakers = defaultdict(set)
    for r in rows:
        speakers[r["split"]].add(r["speaker"])
    overlap = {
        f"{a}-{b}": len(speakers[a] & speakers[b])
        for a, b in [("train", "val"), ("train", "test"), ("val", "test")]
    }
    if any(overlap.values()):
        raise SystemExit(f"Speaker overlap between sets: {overlap}")
    return speakers, overlap


# ---------------------------------------------------------------------------
# 3. Statistics for the report
# ---------------------------------------------------------------------------
def audio_stats(rows):
    """Sampling rates, formats and durations as stored in the files."""
    rates, formats, channels, durations = Counter(), Counter(), Counter(), []
    for r in rows:
        info = sf.info(ROOT / r["path"])
        rates[info.samplerate] += 1
        formats[f"{info.format}/{info.subtype}"] += 1
        channels[info.channels] += 1
        durations.append(info.frames / info.samplerate)
    d = np.array(durations)
    return {
        "sampling_rates_hz": dict(rates),
        "formats": dict(formats),
        "channels": dict(channels),
        "duration_s": {
            "min": round(float(d.min()), 3),
            "max": round(float(d.max()), 3),
            "mean": round(float(d.mean()), 3),
            "shorter_than_1s": int((d < 1.0).sum()),
        },
    }


def noise_stats():
    """Length, spectrum and loudness spread of the background noise recordings.

    band_power_share: share of the total power in each frequency band, from the
    power spectrum of the whole recording. level_spread_db: 90th minus 10th
    percentile of the power of 100 ms frames, in dB; near 0 for stationary
    noise, large for noise that comes and goes.
    """
    out = {}
    for wav in sorted((ROOT / NOISE_DIR).glob("*.wav")):
        x, sr = sf.read(wav, dtype="float64")
        spectrum = np.abs(np.fft.rfft(x)) ** 2
        freqs = np.fft.rfftfreq(len(x), 1 / sr)
        band = np.searchsorted(NOISE_BAND_EDGES_HZ, freqs, side="right") - 1
        shares = np.bincount(band, weights=spectrum) / spectrum.sum()
        uppers = NOISE_BAND_EDGES_HZ[1:] + [sr // 2]
        frame = int(NOISE_FRAME_S * sr)
        frames = x[: len(x) // frame * frame].reshape(-1, frame)
        level_db = 10 * np.log10(np.mean(frames**2, axis=1) + 1e-12)
        out[wav.stem] = {
            "sampling_rate_hz": sr,
            "duration_s": round(len(x) / sr, 1),
            "band_power_share": {
                f"{lo}-{hi} Hz": round(float(s), 3)
                for lo, hi, s in zip(NOISE_BAND_EDGES_HZ, uppers, shares)
            },
            "level_spread_db": round(
                float(np.percentile(level_db, 90) - np.percentile(level_db, 10)), 1
            ),
        }
    return out


def main():
    download()
    if not (ROOT / "testing_list.txt").exists():
        verify()
    extract()

    rows = split_recordings()
    speakers, overlap = check_no_overlap(rows)
    with SPLITS_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "word", "speaker", "split"])
        writer.writeheader()
        writer.writerows(rows)

    per_word = {
        w: {s: sum(r["word"] == w and r["split"] == s for r in rows) for s in SPLITS}
        for w in WORDS
    }
    for w in WORDS:
        per_word[w]["total"] = sum(per_word[w][s] for s in SPLITS)
    stats = {
        "dataset": "Google Speech Commands v0.02",
        "url": URL,
        "words": WORDS,
        "recordings_total": len(rows),
        "recordings_per_split": {s: sum(r["split"] == s for r in rows) for s in SPLITS},
        "recordings_per_word": per_word,
        "speakers_total": len({r["speaker"] for r in rows}),
        "speakers_per_split": {s: len(speakers[s]) for s in SPLITS},
        "speaker_overlap": overlap,
        **audio_stats(rows),
        "background_noise": noise_stats(),
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "dataset.json").write_text(json.dumps(stats, indent=2) + "\n")

    print(
        f"\n{len(rows)} recordings of {len(WORDS)} words, {stats['speakers_total']}"
        " speakers"
    )
    print(f"{'word':>6} {'train':>6} {'val':>5} {'test':>5} {'total':>6}")
    for w in WORDS:
        c = per_word[w]
        print(f"{w:>6} {c['train']:>6} {c['val']:>5} {c['test']:>5} {c['total']:>6}")
    print(f"Speakers per set: {stats['speakers_per_split']}")
    print(f"Speakers shared between sets: {overlap}")
    print(f"Sampling rates: {stats['sampling_rates_hz']}, formats: {stats['formats']}")
    print(f"Wrote {SPLITS_CSV} and {OUT / 'dataset.json'}")


if __name__ == "__main__":
    main()
