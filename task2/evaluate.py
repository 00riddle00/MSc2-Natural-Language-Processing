# vim: set ft=python tw=88 nu ai et ts=4 sw=4:

"""Task 2, part 4: test the trained CNN on clean and noisy speech.

The same test recordings (speakers unseen in training) are classified clean and
with added noise: white Gaussian noise (synthetic) and four real background
recordings shipped with Speech Commands, each at 30, 20, 10 and 0 dB SNR. Noise
is added to the waveform, then the noisy recording goes through the same
feature extraction as the training data (features.log_mel).

SNR = 10 log10(P_signal / P_noise), with P the mean of the squared samples over
the 1 s clip. For a target SNR the noise is scaled by
g = sqrt(P_signal / (P_noise * 10^(SNR/10))).

Every test clip gets one fixed noise segment per noise type (fixed random
generator), reused at all SNRs, so the conditions differ only in the noise
level and type.

Usage:
    uv run python evaluate.py

Inputs:  outputs/model.pt (from train.py), data/splits.csv, data/speech_commands/
Outputs: outputs/results.json, outputs/accuracy_vs_snr.pdf/.png,
         outputs/per_word.pdf/.png, outputs/confusion.pdf/.png,
         outputs/noisy_example.pdf/.png
"""

import json
from pathlib import Path

import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch

from features import (
    CLIP_SAMPLES,
    F_MAX,
    F_MIN,
    HOP_LENGTH,
    MEL_TICKS_HZ,
    ROOT,
    SR,
    load_clip,
    log_mel,
    read_splits,
)
from train import DEVICE, SpeechCNN

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEED = 451
SNRS_DB = [30, 20, 10, 0]
# Real recordings from _background_noise_; white_noise.wav and pink_noise.wav
# in the same folder are synthetic and therefore not used as real noise.
REAL_NOISES = ["doing_the_dishes", "dude_miaowing", "exercise_bike", "running_tap"]
NOISES = ["white_gaussian"] + REAL_NOISES
EXAMPLE_NOISES = ["white_gaussian", "running_tap"]  # shown in noisy_example
EXAMPLE_SNR_DB = 10
TOP_CONFUSIONS = 5

OUT = Path("outputs")


# ---------------------------------------------------------------------------
# 1. Noise
# ---------------------------------------------------------------------------
def power(x):
    """Mean of the squared samples (signal power)."""
    return float(np.mean(x.astype(np.float64) ** 2))


def add_noise(x, noise, snr_db):
    """Scale the noise to the target SNR relative to x and add it."""
    p_signal, p_noise = power(x), power(noise)
    gain = np.sqrt(p_signal / (p_noise * 10 ** (snr_db / 10)))
    return (x + gain * noise).astype(np.float32)


def load_clip_full(path):
    """Read a whole noise recording (about 1 min) as float32."""
    x, sr = sf.read(path, dtype="float32")
    if sr != SR:
        raise ValueError(f"{path}: {sr} Hz, expected {SR} Hz")
    return x


def noise_segments(n_clips, rng):
    """One 1 s noise segment per test clip and noise type."""
    segments = {"white_gaussian": rng.standard_normal((n_clips, CLIP_SAMPLES))}
    for name in REAL_NOISES:
        recording = load_clip_full(ROOT / "_background_noise_" / f"{name}.wav")
        starts = rng.integers(0, len(recording) - CLIP_SAMPLES, n_clips)
        segments[name] = np.stack([recording[s : s + CLIP_SAMPLES] for s in starts])
    return {k: v.astype(np.float32) for k, v in segments.items()}


# ---------------------------------------------------------------------------
# 2. Classification
# ---------------------------------------------------------------------------
def predict(model, clips, mean, std):
    """Word index predicted for each waveform."""
    X = np.stack([log_mel(x) for x in clips])
    X = torch.from_numpy((X - mean) / std).unsqueeze(1)
    preds = []
    with torch.no_grad():
        for batch in torch.split(X, 512):
            preds.append(model(batch.to(DEVICE)).argmax(1).cpu())
    return torch.cat(preds).numpy()


def summarize(y, pred, words):
    cm = np.zeros((len(words), len(words)), dtype=int)  # rows: true, cols: pred
    np.add.at(cm, (y, pred), 1)
    per_word = cm.diagonal() / cm.sum(1)
    off = [
        (words[i], words[j], int(cm[i, j]))
        for i in range(len(words))
        for j in range(len(words))
        if i != j and cm[i, j] > 0
    ]
    off.sort(key=lambda t: -t[2])
    return {
        "accuracy": round(float((y == pred).mean()), 4),
        "per_word": {w: round(float(a), 4) for w, a in zip(words, per_word)},
        "top_confusions": off[:TOP_CONFUSIONS],
        "confusion_matrix": cm.tolist(),
    }


# ---------------------------------------------------------------------------
# 3. Figures
# ---------------------------------------------------------------------------
def save(fig, name):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=150)
    plt.close(fig)


def plot_accuracy(results):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.axhline(results["clean"]["accuracy"], color="black", ls="--", label="clean")
    for noise in NOISES:
        acc = [results[f"{noise}_{s}dB"]["accuracy"] for s in SNRS_DB]
        ax.plot(SNRS_DB, acc, marker="o", label=noise.replace("_", " "))
    ax.set(xlabel="SNR (dB)", ylabel="Accuracy", ylim=(0, 1), xticks=SNRS_DB)
    ax.invert_xaxis()  # noise gets stronger to the right
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    save(fig, "accuracy_vs_snr")


def plot_per_word(results, words):
    conditions = ["clean"] + [f"{n}_{s}dB" for n in NOISES for s in SNRS_DB]
    acc = np.array([[results[c]["per_word"][w] for c in conditions] for w in words])
    labels = ["clean"] + [f"{n.replace('_', ' ')} {s}" for n in NOISES for s in SNRS_DB]
    fig, ax = plt.subplots(figsize=(13, 4.2))
    img = ax.imshow(acc, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    for i in range(acc.shape[0]):
        for j in range(acc.shape[1]):
            ax.text(
                j,
                i,
                f"{100 * acc[i, j]:.0f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if acc[i, j] < 0.6 else "black",
            )
    ax.set_xticks(range(len(labels)), labels, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(words)), words)
    for x in range(1, len(conditions), len(SNRS_DB)):
        ax.axvline(x - 0.5, color="white", lw=2)
    fig.colorbar(img, ax=ax, label="Accuracy", pad=0.01)
    save(fig, "per_word")


def plot_confusions(results, words):
    shown = ["clean", "white_gaussian_0dB", "real_mean_0dB"]
    titles = ["Clean", "White Gaussian, 0 dB", "Real noise (4 types), 0 dB"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, key, title in zip(axes, shown, titles):
        cm = np.array(results[key]["confusion_matrix"], dtype=float)
        cm /= cm.sum(1, keepdims=True)  # each row: shares of one true word
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(words)):
            for j in range(len(words)):
                if cm[i, j] >= 0.005:
                    ax.text(
                        j,
                        i,
                        f"{100 * cm[i, j]:.0f}",
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="white" if cm[i, j] > 0.5 else "black",
                    )
        ax.set_xticks(range(len(words)), words, rotation=45)
        ax.set_yticks(range(len(words)), words)
        ax.set(title=title, xlabel="Predicted word", ylabel="True word")
    save(fig, "confusion")


def plot_noisy_example(clip, segments, index, word):
    versions = [("clean", clip)] + [
        (
            f"{n.replace('_', ' ')}, {EXAMPLE_SNR_DB} dB",
            add_noise(clip, segments[n][index], EXAMPLE_SNR_DB),
        )
        for n in EXAMPLE_NOISES
    ]
    fig, axes = plt.subplots(
        2, 3, figsize=(15, 6), sharex=True, sharey="row", layout="constrained"
    )
    t = np.arange(CLIP_SAMPLES) / SR
    ylim = max(np.abs(x).max() for _, x in versions) * 1.05
    for col, (title, x) in enumerate(versions):
        axes[0, col].plot(t, x, linewidth=0.5)
        axes[0, col].set(title=f'"{word}": {title}', ylim=(-ylim, ylim))
        img = librosa.display.specshow(
            log_mel(x),
            sr=SR,
            hop_length=HOP_LENGTH,
            x_axis="time",
            y_axis="mel",
            fmin=F_MIN,
            fmax=F_MAX,
            vmin=-100,
            vmax=0,
            ax=axes[1, col],
        )
        axes[1, col].set(xlabel="Time (s)", ylabel="")
        axes[1, col].set_yticks(MEL_TICKS_HZ, MEL_TICKS_HZ)
    axes[0, 0].set_ylabel("Amplitude")
    axes[1, 0].set_ylabel("Frequency (Hz, mel scale)")
    fig.colorbar(img, ax=axes[1, :], format="%+.0f dB", pad=0.01)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"noisy_example.{ext}", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Experiment
# ---------------------------------------------------------------------------
def main():
    rows = [r for r in read_splits() if r["split"] == "test"]
    words = json.loads((OUT / "features.json").read_text())["words"]
    y = np.array([words.index(r["word"]) for r in rows])
    clips = np.stack([load_clip(ROOT / r["path"]) for r in rows])

    checkpoint = torch.load(OUT / "model.pt", map_location=DEVICE)
    model = SpeechCNN().to(DEVICE)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    mean, std = checkpoint["mean"], checkpoint["std"]

    rng = np.random.default_rng(SEED)
    segments = noise_segments(len(clips), rng)

    results = {"clean": summarize(y, predict(model, clips, mean, std), words)}
    print(f"clean: {results['clean']['accuracy']:.4f}")
    snr_errors = []
    for noise in NOISES:
        for snr in SNRS_DB:
            noisy = np.stack(
                [add_noise(x, n, snr) for x, n in zip(clips, segments[noise])]
            )
            # Check the achieved SNR on the clips (noise = noisy - clean).
            achieved = [
                10 * np.log10(power(x) / power(z - x))
                for x, z in zip(clips, noisy)
                if power(x) > 0
            ]
            snr_errors.append(float(np.max(np.abs(np.array(achieved) - snr))))
            key = f"{noise}_{snr}dB"
            results[key] = summarize(y, predict(model, noisy, mean, std), words)
            print(f"{key}: {results[key]['accuracy']:.4f}")

    # Pooled over the four real noise types: the predictions of all four
    # conditions at one SNR, i.e. 4 x the test set.
    for snr in SNRS_DB:
        cm = sum(
            np.array(results[f"{n}_{snr}dB"]["confusion_matrix"]) for n in REAL_NOISES
        )
        yy = np.repeat(np.arange(len(words)), cm.sum(1))
        pp = np.concatenate([np.repeat(np.arange(len(words)), row) for row in cm])
        results[f"real_mean_{snr}dB"] = summarize(yy, pp, words)

    summary = {
        "test_recordings": len(rows),
        "snrs_db": SNRS_DB,
        "noises": NOISES,
        "words": words,
        "max_snr_error_db": max(snr_errors),
        "silent_test_clips": int(sum(power(x) == 0 for x in clips)),
        "accuracy_table": {
            noise: {str(s): results[f"{noise}_{s}dB"]["accuracy"] for s in SNRS_DB}
            for noise in NOISES + ["real_mean"]
        },
        "clean_accuracy": results["clean"]["accuracy"],
        "conditions": results,
    }
    (OUT / "results.json").write_text(json.dumps(summary, indent=2) + "\n")

    plot_accuracy(results)
    plot_per_word(results, words)
    plot_confusions(results, words)
    example = json.loads((OUT / "features.json").read_text())["example_files"][0]
    index = [r["path"] for r in rows].index(example)
    plot_noisy_example(clips[index], segments, index, example.split("/")[0])
    print(f"Max deviation of the achieved SNR: {max(snr_errors):.2e} dB")
    print(f"Wrote {OUT / 'results.json'} and the figures in {OUT}/")


if __name__ == "__main__":
    main()
