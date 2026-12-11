<!-- vim: set ft=markdown tw=88 nu ai et ts=2 sw=2: -->
<!-- markdownlint-disable-file MD041 -->

**Task 6:** Character-based text generation with an LSTM

**Graded:** Yes (report and defence)

A character-level LSTM, written in PyTorch, is trained on Jane Austen's _Persuasion_
from the NLTK Gutenberg corpus. It reads 40 characters and predicts the next one, and
repeated predictions generate new text in the style of the novel. The architecture
follows the character-level text generator in Chapter 9 of Hapke et al., _Natural
Language Processing in Action_ (Manning, 2019).

## Table of contents

<!--toc:start-->
- [Table of contents](#table-of-contents)
- [Method and results](#method-and-results)
- [Quick start](#quick-start)
- [Outputs](#outputs)
- [Report](#report)
- [Layout](#layout)
<!--toc:end-->

## Method and results

- **Data:** 466,292 characters, lower-cased to 53 distinct characters; 155,418
  overlapping 40-character sequences (step 3), the last 5% held out for validation.
- **Model:** one-hot input, one LSTM layer with 128 units, a linear layer and softmax
  over the 53 characters (100,533 parameters), trained with RMSprop (learning rate 0.01)
  for 30 epochs.
- **Result:** the lowest validation loss, 1.388 nats per character, is reached at epoch
  12; the model overfits after that. The weights from that epoch generate the samples.
- **Generation:** 400-character samples from the same seed at temperatures 0.2, 0.7 and
  1.2 show the trade-off between correct but repetitive text and varied text full of
  invented words.

## Quick start

```sh
make setup        # install the Python dependencies (Python 3.14)
make smoke-test   # train for one epoch to check the setup
make train        # full training run and text generation, results in outputs/
make assets       # copy the code, plot and samples into report/
make report       # compile the LaTeX report
```

Training takes about 1.5 minutes on a GPU and about 12 minutes on a CPU. Run
`make help` for all targets, including the Overleaf import and export.

## Outputs

`make train` writes to `outputs/`:

- `stats.json`: corpus statistics, training summary and word statistics of the samples.
- `history.csv`: training and validation loss per epoch.
- `loss.pdf`, `loss.png`: the loss curves.
- `model_summary.txt`: the model and its parameter counts.
- `progress_samples.txt`: a sample every 5 epochs (temperature 0.7).
- `samples.txt`: the three final samples at temperatures 0.2, 0.7 and 1.2.
- `best.pt`: the weights with the lowest validation loss (not committed).

## Report

The report source is `report/task6_report.tex`, with references in
`report/bibliography.bib`. `make assets` copies the script, the loss plot and the
samples into `report/`, so that the folder also compiles on Overleaf. The report is written in
Overleaf: `make overleaf-zip` packs `report/` for upload, and
`make overleaf-import ZIP=...` brings an Overleaf export back.

## Layout

```text
task6/
├── char_lstm.py         # data preparation, model, training, text generation
├── Makefile
├── pyproject.toml
├── uv.lock
├── outputs/             # training history, loss plot, samples, statistics
└── report/
    ├── task6_report.tex
    ├── bibliography.bib
    ├── plots/           # filled by make assets
    └── task6_report.pdf
```
