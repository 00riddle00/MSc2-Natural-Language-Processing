# vim: set ft=python tw=88 nu ai et ts=4 sw=4:

"""Task 3, parts 1-2: compare natural and synthesised speech.

For each language, compares the reference recording with the YourTTS output:
waveforms, long-term average magnitude spectra and F0 contours (pYIN), plus the
numbers the report quotes (durations, F0 statistics, spectral centroid).

Both signals are resampled to 16 kHz for the analysis, the sampling rate of the
YourTTS output, so that spectra and F0 are computed in the same way. The
audio parameters of the files themselves are reported as recorded.

Usage:
    uv run python analyze.py

Inputs:  recordings/reference_{en,lt}.wav, outputs/synth_{en,lt}.wav
Outputs: outputs/analysis.json, outputs/analysis_{en,lt}.pdf/.png
"""

import json
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
LANGUAGES = ["en", "lt"]
SR = 16000  # analysis sampling rate (YourTTS output rate)
N_FFT = 1024  # 64 ms frames at 16 kHz
HOP = 160  # 10 ms hop
TOP_DB = 30  # silence threshold for trimming leading/trailing silence
F0_MIN, F0_MAX = 60.0, 400.0  # pYIN search range (Hz), covers adult voices
SPEC_MAX_HZ = 8000  # Nyquist frequency at 16 kHz

REC = Path("recordings")
OUT = Path("outputs")


def file_info(path):
    """Audio parameters of the file as stored (before any resampling)."""
    info = sf.info(path)
    return {
        "path": str(path),
        "format": f"{info.format} ({info.subtype})",
        "sampling_rate_hz": info.samplerate,
        "channels": info.channels,
        "duration_s": round(info.frames / info.samplerate, 3),
    }


def analyse(path):
    """Waveform, spectrum, F0 contour and summary statistics of one signal."""
    y, _ = librosa.load(path, sr=SR, mono=True)
    _, (start, end) = librosa.effects.trim(y, top_db=TOP_DB)
    speech = y[start:end]

    mag = np.abs(librosa.stft(speech, n_fft=N_FFT, hop_length=HOP))
    ltas = mag.mean(axis=1)
    ltas_db = 20 * np.log10(ltas / ltas.max() + 1e-10)
    freqs = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
    centroid = librosa.feature.spectral_centroid(S=mag, sr=SR).mean()
    rolloff = librosa.feature.spectral_rolloff(S=mag, sr=SR, roll_percent=0.85).mean()

    f0, voiced, _ = librosa.pyin(
        y, fmin=F0_MIN, fmax=F0_MAX, sr=SR, frame_length=N_FFT, hop_length=HOP
    )
    times = librosa.times_like(f0, sr=SR, hop_length=HOP)
    # Only voiced frames inside the trimmed speech region count, and none at
    # the bottom of the search range: in the silence around speech, low-
    # frequency room noise is tracked there as F0 = F0_MIN.
    in_speech = np.zeros(len(f0), dtype=bool)
    in_speech[start // HOP : end // HOP] = True
    f0 = np.where(voiced & in_speech & (f0 > F0_MIN), f0, np.nan)
    f0_voiced = f0[~np.isnan(f0)]

    stats = {
        "duration_s": round(len(y) / SR, 3),
        "speech_duration_s": round((end - start) / SR, 3),
        "f0_mean_hz": round(float(np.mean(f0_voiced)), 1),
        "f0_median_hz": round(float(np.median(f0_voiced)), 1),
        "f0_std_hz": round(float(np.std(f0_voiced)), 1),
        "f0_min_hz": round(float(np.min(f0_voiced)), 1),
        "f0_max_hz": round(float(np.max(f0_voiced)), 1),
        "voiced_share": round(float(voiced[start // HOP : end // HOP].mean()), 3),
        "spectral_centroid_hz": round(float(centroid), 1),
        "spectral_rolloff85_hz": round(float(rolloff), 1),
    }
    curves = {
        "y": y,
        "speech_start_s": start / SR,
        "freqs": freqs,
        "ltas_db": ltas_db,
        "f0_times": times,
        "f0": f0,
    }
    return stats, curves


def plot(lang, nat, syn, path):
    """Four panels: both waveforms, overlaid spectra, overlaid F0 contours."""
    fig, ax = plt.subplots(2, 2, figsize=(10, 6.2))
    for a, c, title in [
        (ax[0, 0], nat, "Natural (reference)"),
        (ax[0, 1], syn, "Synthesised (YourTTS)"),
    ]:
        t = np.arange(len(c["y"])) / SR
        a.plot(t, c["y"], lw=0.4, color="C0" if a is ax[0, 0] else "C1")
        a.set(title=f"{title}: waveform", xlabel="Time (s)", ylabel="Amplitude")
        a.set_ylim(-1, 1)

    a = ax[1, 0]
    a.plot(nat["freqs"], nat["ltas_db"], lw=0.8, label="Natural")
    a.plot(syn["freqs"], syn["ltas_db"], lw=0.8, label="Synthesised")
    a.set(
        title="Long-term average magnitude spectrum",
        xlabel="Frequency (Hz)",
        ylabel="Magnitude (dB re max)",
        xlim=(0, SPEC_MAX_HZ),
        ylim=(-80, 3),
    )
    a.legend()

    a = ax[1, 1]
    for c, label in [(nat, "Natural"), (syn, "Synthesised")]:
        a.plot(c["f0_times"] - c["speech_start_s"], c["f0"], ".", ms=2.5, label=label)
    a.set(
        title="F0 contour (pYIN), aligned at speech onset",
        xlabel="Time from speech onset (s)",
        ylabel="F0 (Hz)",
    )
    a.legend(markerscale=4)

    fig.suptitle(f"Natural vs synthesised speech ({lang.upper()})")
    fig.tight_layout()
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    results = {}
    for lang in LANGUAGES:
        ref, syn = REC / f"reference_{lang}.wav", OUT / f"synth_{lang}.wav"
        nat_stats, nat_curves = analyse(ref)
        syn_stats, syn_curves = analyse(syn)
        results[lang] = {
            "natural": {"file": file_info(ref), **nat_stats},
            "synthesised": {"file": file_info(syn), **syn_stats},
        }
        plot(lang, nat_curves, syn_curves, OUT / f"analysis_{lang}")

        print(f"\n=== {lang.upper()} ===")
        print(f"{'':24}{'natural':>12}{'synthesised':>14}")
        for key in nat_stats:
            print(f"{key:24}{nat_stats[key]:>12}{syn_stats[key]:>14}")

    (OUT / "analysis.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nWrote {OUT / 'analysis.json'} and the figures in {OUT}/")


if __name__ == "__main__":
    main()
