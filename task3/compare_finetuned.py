# vim: set ft=python tw=88 nu ai et ts=4 sw=4:

"""Task 3, additional task: compare Lithuanian speech before and after fine-tuning.

Synthesises the Lithuanian test sentence with the fine-tuned YourTTS model in
the voice of reference_lt.wav, as before adaptation (outputs/synth_lt.wav),
and once more in the voice of the EMO training speaker. Then plots the
training and validation losses, and compares the signals before and after
adaptation: waveforms, spectrograms and F0 contours.

Usage:
    uv run python compare_finetuned.py

Inputs:  outputs/finetune.json (written by finetune.py), outputs/synth_lt.wav,
         recordings/reference_lt.wav
Outputs: outputs/synth_lt_finetuned.wav, outputs/synth_lt_finetuned_emo.wav,
         outputs/finetune_loss.pdf/.png, outputs/before_after.pdf/.png,
         outputs/before_after.json
"""

import json
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from TTS.api import TTS

from analyze import HOP, N_FFT, SR, analyse
from prepare_dataset import to_model_text

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SENTENCE = "Tai yra šnekos sintezės sistemos testas."
LANGUAGE = "en"  # as in finetune.py
LOSSES = [
    ("avg_loss_1", "Generator loss (total)"),
    ("avg_loss_mel", "Mel-spectrogram loss"),
    ("avg_loss_0", "Discriminator loss"),
]

REC = Path("recordings")
OUT = Path("outputs")
# Synthesis of two short sentences is fast on the CPU. On the GPU, Coqui TTS
# 0.28 keeps the speaker encoder's input on the CPU while its weights are on
# the GPU, and cloning a voice from speaker_wav fails.
DEVICE = "cpu"


def load_finetuned(run_dir):
    tts = TTS(
        model_path=str(run_dir / "best_model.pth"),
        config_path=str(run_dir / "config.json"),
    ).to(DEVICE)
    # With a single training speaker, Coqui TTS 0.28 treats the model as having
    # one speaker ID and ignores d-vectors. Emptying the ID table makes it use
    # d-vectors: from the speaker encoder for speaker_wav, or from the training
    # embeddings for the speaker name.
    tts.synthesizer.tts_model.speaker_manager.name_to_id = {}
    return tts


def plot_losses(run_dir, path):
    # All event files of the run: one from the first process and one more per
    # --continue. A resume restarts from the last checkpoint, so the values
    # the earlier process logged after that checkpoint are dropped.
    resumes = json.loads((OUT / "finetune.json").read_text())["resumed_from_steps"]
    files = []
    for events in sorted(run_dir.glob("events.out.tfevents*")):
        ea = EventAccumulator(str(events), size_guidance={"scalars": 0})
        ea.Reload()
        tags = ea.Tags()["scalars"]
        files.append({t: {e.step: e.value for e in ea.Scalars(t)} for t in tags})

    def series(tag):
        values = {}
        for i, scalars in enumerate(files):
            if i > 0:
                values = {k: v for k, v in values.items() if k <= resumes[i - 1]}
            values.update(scalars.get(tag, {}))
        return [values[k] for k in sorted(values)]

    fig, axes = plt.subplots(1, len(LOSSES), figsize=(11, 3.3))
    evals = series("EvalStats/avg_loss_1")
    best = min(range(len(evals)), key=lambda i: evals[i])
    # Epoch of the weights used for synthesis (best_model.pth). The trainer
    # keeps the lowest mean of the generator and discriminator validation
    # losses, and this record starts again with each --continue.
    checkpoint = torch.load(
        run_dir / "best_model.pth", map_location="cpu", weights_only=False
    )
    model_epoch = checkpoint["epoch"] + 1
    curves = {
        "epochs_completed": len(evals),
        # sum of the epoch training times, without validation or pauses
        "training_time_min": round(sum(series("TrainEpochStats/epoch_time")) / 60, 1),
        "model_epoch": model_epoch,
        "model_val_loss_1": round(evals[model_epoch - 1], 3),
        "lowest_val_loss_1_epoch": best + 1,
        "lowest_val_loss_1": round(evals[best], 3),
    }
    for ax, (tag, title) in zip(axes, LOSSES):
        for prefix, label in [
            ("TrainEpochStats", "training"),
            ("EvalStats", "validation"),
        ]:
            values = series(f"{prefix}/{tag}")
            epochs = np.arange(1, len(values) + 1)
            ax.plot(epochs, values, label=label)
            curves[f"{label}_{tag}"] = [round(v, 3) for v in values]
        ax.axvline(model_epoch, color="gray", ls="--", lw=0.8, label="model used")
        ax.set(title=title, xlabel="Epoch", ylabel="Loss")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=150)
    plt.close(fig)
    return curves


def plot_before_after(before, after, path):
    fig = plt.figure(figsize=(10, 8.5), layout="constrained")
    grid = fig.add_gridspec(3, 2)
    for col, (c, title) in enumerate(
        [(before, "Before adaptation"), (after, "After adaptation")]
    ):
        t = np.arange(len(c["y"])) / SR
        ax = fig.add_subplot(grid[0, col])
        ax.plot(t, c["y"], lw=0.4, color=f"C{col}")
        ax.set(title=f"{title}: waveform", xlabel="Time (s)", ylabel="Amplitude")
        ax.set_ylim(-1, 1)

        ax = fig.add_subplot(grid[1, col])
        spec = librosa.amplitude_to_db(
            np.abs(librosa.stft(c["y"], n_fft=N_FFT, hop_length=HOP)), ref=np.max
        )
        img = librosa.display.specshow(
            spec, sr=SR, hop_length=HOP, x_axis="time", y_axis="hz", ax=ax, vmin=-80
        )
        ax.set(title=f"{title}: spectrogram", xlabel="Time (s)", ylabel="Hz")
    fig.colorbar(img, ax=fig.axes[1::2], format="%+2.0f dB")

    ax = fig.add_subplot(grid[2, :])
    for c, label in [(before, "Before adaptation"), (after, "After adaptation")]:
        ax.plot(c["f0_times"] - c["speech_start_s"], c["f0"], ".", ms=2.5, label=label)
    ax.set(
        title="F0 contour (pYIN), aligned at speech onset",
        xlabel="Time from speech onset (s)",
        ylabel="F0 (Hz)",
    )
    ax.legend(markerscale=4)
    fig.suptitle("Lithuanian test sentence before and after fine-tuning")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    import librosa.display  # noqa: F401, registers specshow

    info = json.loads((OUT / "finetune.json").read_text())
    run_dir = Path(info["run_dir"])

    tts = load_finetuned(run_dir)
    text = to_model_text(SENTENCE)
    after_path = OUT / "synth_lt_finetuned.wav"
    tts.tts_to_file(
        text=text,
        speaker_wav=str(REC / "reference_lt.wav"),
        language=LANGUAGE,
        file_path=str(after_path),
    )
    tts.tts_to_file(
        text=text,
        speaker="ljspeech",  # the EMO training speaker (LJSpeech formatter name)
        language=LANGUAGE,
        file_path=str(OUT / "synth_lt_finetuned_emo.wav"),
    )

    curves = plot_losses(run_dir, OUT / "finetune_loss")
    before_stats, before = analyse(OUT / "synth_lt.wav")
    after_stats, after = analyse(after_path)
    plot_before_after(before, after, OUT / "before_after")

    results = {
        "training": info,
        "before": before_stats,
        "after": after_stats,
        "losses": curves,
    }
    (OUT / "before_after.json").write_text(json.dumps(results, indent=2) + "\n")
    print({k: curves[k] for k in list(curves)[:6]})
    print(f"{'':24}{'before':>12}{'after':>12}")
    for key in before_stats:
        print(f"{key:24}{before_stats[key]:>12}{after_stats[key]:>12}")


if __name__ == "__main__":
    main()
