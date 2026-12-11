<!-- vim: set ft=markdown tw=88 nu ai et ts=2 sw=2: -->
<!-- markdownlint-disable-file MD041 -->

**Task 3:** Speech synthesis with YourTTS

**Graded:** Yes (report and defence), with the optional fine-tuning task

The pretrained YourTTS model (Coqui TTS) synthesises an English and a Lithuanian
sentence in the author's voice from one reference recording each (zero-shot voice
cloning), and the synthesised speech is compared with the natural recordings. A
Lithuanian single-speaker dataset is then prepared from the EMO corpus, and, as the
additional task, YourTTS is fine-tuned on it and the Lithuanian sentence is compared
before and after fine-tuning.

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

- **Model:** YourTTS supports English, French and Brazilian Portuguese, not
  Lithuanian. It reads characters, and its character set lacks č, ė, į, š, ų and ž, so
  š and ė are discarded from the Lithuanian test sentence.
- **Zero-shot synthesis:** in English the cloned voice is fairly similar to the author's
  and all words but one are intelligible. In Lithuanian, synthesised with the English
  language setting, the voice is unrecognisable, the pronunciation is English, and the
  words with the discarded letters are unintelligible. Waveforms, spectra and F0 (pYIN)
  of natural and synthesised speech are compared for both languages.
- **Dataset:** speaker 45 (female, 18-60 years), emotion N (surprise) from one 10 GiB
  part of the EMO corpus: 2,784 recordings, 136.3 minutes, 96 kHz, 24-bit, mono, split
  90/10 into 2,506 training and 278 validation recordings.
- **Fine-tuning:** the missing letters are mapped to unused characters of the YourTTS
  character set, so that all pretrained weights load. 350 epochs (15.6 hours of
  training on an RTX 3060, batch size 12, learning rate 1e-4). The Lithuanian sentence
  becomes largely intelligible and sounds Lithuanian, but in the voice and intonation
  of the training speaker rather than the author's.

## Data

The EMO corpus (Vilnius University, CC BY 4.0) is available from CLARIN-LT:
<https://hdl.handle.net/20.500.11821/100>. Only one archive part and the metadata are
needed, placed in `data/` (not committed):

- `data/emo-wavs.zip.009`: one part of the split WAV archive. A single part cannot be
  opened with `unzip`; `zip_part.py` reads the recordings directly from it.
- `data/metadata.csv`: file paths, speakers and transcriptions.

The reference recordings are in `recordings/` (`reference_en.wav`,
`reference_lt.wav`).

## Quick start

```sh
make setup              # install the Python dependencies (Python 3.14)
make synthesize         # list the languages and synthesise both sentences
make analyze            # compare natural and synthesised speech
make dataset            # build the EMO dataset in dataset/
make finetune           # fine-tune; Ctrl+C stops, make finetune-continue resumes
make compare            # synthesise with the fine-tuned model and compare
make assets             # copy the code and figures into report/
make report             # compile the LaTeX report
```

Zero-shot synthesis takes seconds on a CPU. Fine-tuning takes about 3 minutes per epoch
on an RTX 3060; `make finetune-smoke-test` trains for one epoch to check the setup.
Run `make help` for all targets, including `make dataset-list` and the Overleaf import
and export.

## Outputs

`outputs/` holds the results:

- `languages.json`: supported languages and the characters missing from the model.
- `synth_en.wav`, `synth_lt.wav`: zero-shot synthesis.
- `analysis.json`, `analysis_en.pdf/.png`, `analysis_lt.pdf/.png`: comparison of
  natural and synthesised speech.
- `dataset.json`, `durations.pdf/.png`: dataset statistics and the duration histogram.
- `finetune.json`: data and training parameters of the fine-tuning run.
- `finetune_loss.pdf/.png`: training and validation losses.
- `synth_lt_finetuned.wav`, `synth_lt_finetuned_emo.wav`: the Lithuanian sentence from
  the fine-tuned model, in the author's and in the training speaker's voice.
- `before_after.json`, `before_after.pdf/.png`: comparison before and after
  fine-tuning.

Not committed: `dataset/`, `dataset_16k/` and `training/` (checkpoints of about 1 GB).

## Report

The report source is `report/task3_report.tex`, with references in
`report/bibliography.bib`. `make assets` copies the scripts and the figures into
`report/`, so that the folder also compiles on Overleaf. `make overleaf-zip` packs
`report/` for upload, and `make overleaf-import ZIP=...` brings an Overleaf export
back.

## Layout

```text
task3/
├── synthesize.py          # parts 0-2: languages, zero-shot synthesis
├── analyze.py             # parts 1-2: natural vs synthesised speech
├── prepare_dataset.py     # part 3: EMO dataset, split, statistics
├── zip_part.py            # reads WAVs from one part of a split ZIP archive
├── finetune.py            # additional task: fine-tuning
├── compare_finetuned.py   # additional task: before/after comparison
├── Makefile
├── pyproject.toml
├── uv.lock
├── recordings/            # reference recordings
├── outputs/               # results, figures, synthesised speech
└── report/
    ├── task3_report.tex
    ├── bibliography.bib
    ├── plots/             # filled by make assets
    └── task3_report.pdf
```
