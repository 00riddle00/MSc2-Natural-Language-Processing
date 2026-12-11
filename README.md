<!-- vim: set ft=markdown tw=88 nu ai et ts=2 sw=2: -->
<!-- markdownlint-disable-file MD041 -->

**Course:** Natural Language and Speech Signal Processing (5 ECTS), VU MIF, Autumn 2026

**Study program:** MSc Data Science

**Lecturer:** prof. Gražina Korvel

This repository contains my laboratory works for the course, which covers speech
processing (signal analysis, speech recognition, speech synthesis) and text processing
(text representations, classification, text generation). Each task lives in its own
folder, with its own README, Python environment managed by
[uv](https://docs.astral.sh/uv/), Makefile and, for graded tasks, a LaTeX report.

## Tasks

The course has six tasks. Tasks 2, 3, 5 and 6 are graded laboratory works; Tasks 1 and 4
are preparatory exercises.

| Task | Topic                                        | Graded | Folder             |
| ---- | -------------------------------------------- | ------ | ------------------ |
| 1    | Introduction to digital speech processing    | No     | -                  |
| 2    | 10-word speech recognition under noise (CNN) | Yes    | planned            |
| 3    | Speech synthesis with YourTTS                | Yes    | [`task3/`](task3/) |
| 4    | Introduction to text processing with spaCy   | No     | -                  |
| 5    | Emotion classification of Lithuanian texts   | Yes    | planned            |
| 6    | Character-based text generation with an LSTM | Yes    | [`task6/`](task6/) |

## System prerequisites

- [uv](https://docs.astral.sh/uv/) for the Python environments.
- GNU Make.
- A LaTeX distribution with `latexmk` and `pdflatex` for the reports.
- Optional: an NVIDIA GPU with CUDA for the tasks that train neural networks; they also
  run on a CPU, only slower.

## Working with a task

Each task folder is self-contained. Change into it and list its Makefile targets:

```sh
cd task6
make help
```

The task's README describes its data, method, results and the order in which to run
the targets.

## Course materials

The lecture slides, task descriptions and datasets belong to the course and are not
included in this repository.
