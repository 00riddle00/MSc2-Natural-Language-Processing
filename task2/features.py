# vim: set ft=python tw=88 nu ai et ts=4 sw=4:

"""Task 2, part 2: log-mel spectrogram features.

Every recording is brought to the same length (1 s at 16 kHz, zero-padded at the
end) and turned into a log-mel spectrogram with the same parameters. The
functions load_clip() and log_mel() are also used by evaluate.py, so the noisy
test recordings go through exactly the same feature extraction.

Usage:
    uv run python features.py

Inputs:  data/splits.csv, data/speech_commands/ (from prepare_data.py)
Outputs: data/features/{train,val,test}.npz, outputs/features.json,
         outputs/feature_example.pdf/.png
"""

import csv
import json
import time
from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SR = 16000  # sampling frequency of all Speech Commands recordings
CLIP_SAMPLES = SR  # 1 s; shorter recordings are zero-padded at the end
WIN_LENGTH = 400  # 25 ms frame (window) length
HOP_LENGTH = 160  # 10 ms frame shift, 15 ms (60 %) overlap
N_FFT = 512  # FFT size: next power of 2 above the frame; frames zero-padded
WINDOW = "hamming"  # usual for acoustic features (Jurafsky & Martin)
# Triangular mel filters between 0 Hz and the Nyquist frequency. 80 as in
# Jurafsky & Martin (80 or 128); with N_FFT = 512, several of the lowest of
# 128 filters would cover a single FFT bin.
N_MELS = 80
F_MIN, F_MAX = 0.0, SR / 2
AMIN = 1e-10  # power floor before the log: digital silence gives -100 dB

DATA = Path("data")
ROOT = DATA / "speech_commands"
FEATURES = DATA / "features"
OUT = Path("outputs")
EXAMPLE_WORDS = ["yes", "no"]  # words shown in the feature plot
MEL_TICKS_HZ = [0, 500, 1000, 2000, 4000, 8000]  # y-axis ticks of the plots


# ---------------------------------------------------------------------------
# 1. Preprocessing: same sampling rate and same length
# ---------------------------------------------------------------------------
def load_clip(path):
    """Read a recording as float32 in [-1, 1] and zero-pad it to 1 s."""
    x, sr = sf.read(path, dtype="float32")
    if sr != SR:
        raise ValueError(f"{path}: {sr} Hz, expected {SR} Hz")
    x = x[:CLIP_SAMPLES]
    return np.pad(x, (0, CLIP_SAMPLES - len(x)))


# ---------------------------------------------------------------------------
# 2. Log-mel spectrogram
# ---------------------------------------------------------------------------
def log_mel(x):
    """Log-mel spectrogram in dB, shape (N_MELS, frames) = (80, 101).

    Steps: frames of WIN_LENGTH samples every HOP_LENGTH samples, Hamming window,
    FFT of size N_FFT, power spectrum |X[k]|^2, N_MELS triangular mel filters,
    10*log10. The frames are centred (librosa pads N_FFT/2 zeros at both ends),
    so a 1 s clip gives 1 + 16000/160 = 101 frames.
    """
    power = librosa.feature.melspectrogram(
        y=x,
        sr=SR,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        window=WINDOW,
        center=True,
        pad_mode="constant",
        power=2.0,
        n_mels=N_MELS,
        fmin=F_MIN,
        fmax=F_MAX,
    )
    return librosa.power_to_db(power, ref=1.0, amin=AMIN, top_db=None).astype(
        np.float32
    )


def read_splits():
    with (DATA / "splits.csv").open() as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# 3. Feature plot for the report
# ---------------------------------------------------------------------------
def pick_example(rows):
    """First test speaker (by ID) who recorded all EXAMPLE_WORDS."""
    test = [r for r in rows if r["split"] == "test"]
    by_speaker = {}
    for r in sorted(test, key=lambda r: r["path"]):
        by_speaker.setdefault(r["speaker"], {}).setdefault(r["word"], r["path"])
    for speaker in sorted(by_speaker):
        if all(w in by_speaker[speaker] for w in EXAMPLE_WORDS):
            return speaker, [by_speaker[speaker][w] for w in EXAMPLE_WORDS]
    raise SystemExit("No test speaker recorded all example words")


def plot_example(rows):
    speaker, paths = pick_example(rows)
    fig, axes = plt.subplots(
        2, len(paths), figsize=(5 * len(paths), 6), sharex="col", squeeze=False
    )
    t = np.arange(CLIP_SAMPLES) / SR
    for col, (word, path) in enumerate(zip(EXAMPLE_WORDS, paths)):
        x = load_clip(ROOT / path)
        axes[0, col].plot(t, x, linewidth=0.5)
        axes[0, col].set(title=f'"{word}" (speaker {speaker})', ylabel="Amplitude")
        img = librosa.display.specshow(
            log_mel(x),
            sr=SR,
            hop_length=HOP_LENGTH,
            x_axis="time",
            y_axis="mel",
            fmin=F_MIN,
            fmax=F_MAX,
            ax=axes[1, col],
        )
        axes[1, col].set(xlabel="Time (s)", ylabel="Frequency (Hz, mel scale)")
        axes[1, col].set_yticks(MEL_TICKS_HZ, MEL_TICKS_HZ)
        fig.colorbar(img, ax=axes[1, col], format="%+.0f dB", pad=0.01)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"feature_example.{ext}", dpi=150)
    plt.close(fig)
    return speaker, paths


# ---------------------------------------------------------------------------
# 4. Features of all recordings
# ---------------------------------------------------------------------------
def main():
    rows = read_splits()
    words = sorted({r["word"] for r in rows}, key=[r["word"] for r in rows].index)
    FEATURES.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)

    start = time.time()
    shapes = {}
    for split in ("train", "val", "test"):
        part = [r for r in rows if r["split"] == split]
        X = np.stack([log_mel(load_clip(ROOT / r["path"])) for r in part])
        y = np.array([words.index(r["word"]) for r in part], dtype=np.int64)
        np.savez(FEATURES / f"{split}.npz", X=X, y=y, paths=[r["path"] for r in part])
        shapes[split] = list(X.shape)
        print(f"{split}: {X.shape[0]} recordings -> features {X.shape[1:]}")
    elapsed = time.time() - start

    speaker, paths = plot_example(rows)
    info = {
        "representation": "log-mel spectrogram (dB)",
        "sampling_rate_hz": SR,
        "clip_length_samples": CLIP_SAMPLES,
        "padding": "zeros at the end, to 1 s",
        "frame_length_samples": WIN_LENGTH,
        "frame_length_ms": 1000 * WIN_LENGTH / SR,
        "hop_length_samples": HOP_LENGTH,
        "hop_length_ms": 1000 * HOP_LENGTH / SR,
        "window": WINDOW,
        "n_fft": N_FFT,
        "frequency_resolution_hz": SR / N_FFT,
        "n_mels": N_MELS,
        "f_min_hz": F_MIN,
        "f_max_hz": F_MAX,
        "power_floor_db": 10 * np.log10(AMIN),
        "feature_shape": shapes["train"][1:],
        "dataset_shapes": shapes,
        "words": words,
        "example_speaker": speaker,
        "example_files": paths,
        "extraction_time_s": round(elapsed, 1),
    }
    (OUT / "features.json").write_text(json.dumps(info, indent=2) + "\n")
    print(
        f"Done in {elapsed:.0f} s; wrote {FEATURES}/, {OUT / 'features.json'},"
        f" {OUT / 'feature_example.pdf'}"
    )


if __name__ == "__main__":
    main()
