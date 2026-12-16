<!-- vim: set ft=markdown tw=88 nu ai et ts=2 sw=2: -->
<!-- markdownlint-disable-file MD041 -->

**Task 2:** 10-word speech recognition under noise (CNN)

**Graded:** Yes (report and defence)

A small CNN, written in PyTorch, recognises 10 spoken words from log-mel spectrograms of
the Google Speech Commands dataset. It is trained on clean speech only and tested on the
same test recordings with white Gaussian noise and four real background noises at 30,
20, 10 and 0 dB SNR. The feature settings follow Jurafsky and Martin, _Speech and
Language Processing_ (3rd ed. draft, §15.5), and Virtanen et al., _Techniques for Noise
Robustness in Automatic Speech Recognition_ (Wiley, 2012), which also gives the additive
noise model and the SNR definition.

## Table of contents

<!--toc:start-->
- [Table of contents](#table-of-contents)
- [Method and results](#method-and-results)
- [Data](#data)
- [Quick start](#quick-start)
- [Outputs](#outputs)
- [Report](#report)
- [Layout](#layout)
<!--toc:end-->

## Method and results

- **Data:** the words yes, no, up, down, left, right, on, off, stop and go: 38,546
  recordings by 2,492 speakers, 16 kHz, 16-bit, mono. The split follows the dataset's
  speaker-hash lists: 30,769 training, 3,703 validation and 4,074 test recordings, with
  no speaker in two sets (checked by the script).
- **Features:** each recording zero-padded to 1 s; log-mel spectrogram with 25 ms
  Hamming-windowed frames every 10 ms, a 512-point FFT and 80 mel filters, giving 80 x
  101 per recording.
- **Model:** three blocks of 3 x 3 convolution, ReLU and 2 x 2 max pooling (16, 32 and
  64 filters), a dense layer of 128 units and 10 outputs (1,007,754 parameters);
  cross-entropy, Adam (learning rate 0.001), batch size 64, 20 epochs, the best
  validation epoch kept.
- **Noise:** white Gaussian noise and the dataset's recordings _doing the dishes_, _dude
  miaowing_, _exercise bike_ and _running tap_, added as y = s + g n with g set for the
  target SNR, which is computed over the whole 1 s clip.
- **Result:** 93.42% accuracy on clean speech, falling at an increasing rate with the
  SNR to 41-53% at 0 dB. The noise types differ by at most 2.3 points down to 10 dB.
  Under strong noise the errors collapse onto a few words (_go_, _off_), and _up_,
  _left_ and _no_ suffer most.

## Data

`make data` downloads Speech Commands v0.02 (Warden 2018, CC BY 4.0, 2.3 GB) from
<http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz> into `data/` (not
committed). It verifies the archive's SHA-256 checksum before extracting and extracts
only the 10 words, the background noise recordings and the split lists.

## Quick start

```sh
make setup        # install the Python dependencies (Python 3.14)
make data         # download Speech Commands, split by speaker
make features     # log-mel features of all recordings
make smoke-test   # train for one epoch to check the setup
make train        # train the CNN on clean speech
make evaluate     # test it on clean and noisy speech, results in outputs/
make assets       # copy the code and figures into report/
make report       # compile the LaTeX report
```

`make all` runs setup, data, features, train and evaluate. Training takes about a
minute on a GPU. Run `make help` for all targets, including the Overleaf import and
export.

## Outputs

The scripts write to `outputs/`:

- `dataset.json`: recordings per word and set, speakers, overlap check, audio format,
  and the spectrum and level statistics of the noise recordings.
- `features.json`, `feature_example.pdf/.png`: feature parameters and shapes, and the
  waveforms and log-mel spectrograms of _yes_ and _no_.
- `train.json`, `history.csv`, `training.pdf/.png`, `model_summary.txt`: training
  summary, loss and accuracy per epoch, and the model with its parameter counts.
- `results.json`: accuracy, per-word accuracy, top confusions and confusion matrices
  for every condition.
- `accuracy_vs_snr.pdf/.png`, `per_word.pdf/.png`, `confusion.pdf/.png`,
  `noisy_example.pdf/.png`: the figures of the report.
- `model.pt`: the trained weights (not committed).

## Report

The report source is `report/task2_report.tex`, with references in
`report/bibliography.bib`. `make assets` copies the scripts and figures into `report/`,
so that the folder also compiles on Overleaf. The report is written in Overleaf:
`make overleaf-zip` packs `report/` for upload, and `make overleaf-import ZIP=...`
brings an Overleaf export back.

## Layout

```text
task2/
├── prepare_data.py      # download, speaker-independent split, dataset statistics
├── features.py          # padding and log-mel features
├── train.py             # CNN and training on clean speech
├── evaluate.py          # noise mixing at given SNRs, accuracy, confusions, figures
├── Makefile
├── pyproject.toml
├── uv.lock
├── outputs/             # statistics, training history, results, figures
└── report/
    ├── task2_report.tex
    ├── bibliography.bib
    ├── plots/           # filled by make assets
    └── task2_report.pdf
```
