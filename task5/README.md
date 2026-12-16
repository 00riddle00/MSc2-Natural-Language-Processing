<!-- vim: set ft=markdown tw=88 nu ai et ts=2 sw=2: -->
<!-- markdownlint-disable-file MD041 -->

**Task 5:** Emotion classification of Lithuanian texts

**Graded:** Yes (report and defence)

A text emotion dataset is built from the transcriptions of the Lithuanian Emotional
Speech Corpus (EMO), the five emotion classes are compared by text length, vocabulary
and parts of speech, and three text representations (TF-IDF, fastText word embeddings
and multilingual Sentence-BERT embeddings) are compared with the same logistic
regression classifier on the same stratified train/test split.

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

- **Dataset:** 349,696 recordings in the metadata; 263 texts read with more than one
  emotion (3,548 samples) are excluded, and duplicates are removed, which leaves
  134,951 unique texts: joy 24,997, sadness 26,687, surprise 24,228, anger 28,057,
  neutral 30,982.
- **Text analysis:** spaCy `lt_core_news_lg` lemmas, POS tags and stop words. The
  classes have almost the same length (7.2 words on average), but different vocabulary
  (word clouds, most frequent and most class-specific lemmas) and parts of speech:
  anger has the most pronouns, neutral the most nouns, joy the most adjectives.
- **Representations:** TF-IDF of lemma unigrams and bigrams (111,172 dimensions,
  sparsity 0.9999), the mean of pretrained fastText word vectors (300 dimensions) and
  Sentence-BERT `paraphrase-multilingual-mpnet-base-v2` sentence vectors (768
  dimensions). Everything data-dependent is fitted on the training set only.
- **Classification:** logistic regression, regularisation chosen by 3-fold
  cross-validation on the training set (80/20 stratified split). Test accuracy: TF-IDF
  0.931, Sentence-BERT 0.675, fastText 0.626 (majority baseline 0.230). The most
  frequent errors are sadness and surprise predicted as anger.
- **Near-duplicates:** the corpus texts are phrases of a limited set of source
  sentences, so 66.6% of the test texts have a training text with cosine similarity 0.8
  or more, and copying the label of the most similar training text alone gives 0.954
  accuracy. On the 590 test texts without a similar training text, the accuracies are
  0.631 (TF-IDF), 0.559 (Sentence-BERT) and 0.539 (fastText).

## Data

The EMO corpus (Vilnius University, CC BY 4.0) is available from CLARIN-LT:
<https://hdl.handle.net/20.500.11821/100>. Only its metadata file is needed, placed at
`data/metadata.csv` (not committed). Another location can be passed as
`make dataset METADATA=path/to/metadata.csv`.

## Quick start

```sh
make setup        # install the Python dependencies (Python 3.14, incl. the spaCy model)
make dataset      # part 1: build outputs/dataset.csv
make preprocess   # spaCy lemmas, POS tags, stop words and fastText vectors (cache/)
make analyze      # part 2: text length, vocabulary, word clouds, POS
make embed        # Sentence-BERT embeddings (cache/; GPU if available)
make classify     # parts 3-4: three representations + logistic regression
make assets       # copy the code and figures into report/
make report       # compile the LaTeX report
```

On a 16-core CPU with an RTX 3060, the spaCy pass takes about 1.5 minutes, the
Sentence-BERT embeddings about 1.5 minutes (plus the model download on the first run)
and the classification about 10 minutes. Run `make help` for all targets, including
the Overleaf import and export.

## Outputs

`outputs/` holds the results:

- `dataset.json`, `multi_label_texts.csv`: dataset statistics and the excluded texts.
- `preprocess.json`, `embed.json`: spaCy and Sentence-BERT run statistics.
- `analysis.json`, `top_words.csv`: length statistics, most frequent and most
  class-specific lemmas, POS shares per class.
- `lengths.pdf/.png`, `wordclouds.pdf/.png`, `pos.pdf/.png`: the analysis figures.
- `results.json`: dimensionality and sparsity of the representations, cross-validation
  scores, test metrics, confusion matrices and the near-duplicate check.
- `confusion_matrices.pdf/.png`: confusion matrices of the three classifiers.

Not committed: `dataset.csv` and `predictions.csv` (rewritten in seconds by `make
dataset` and `make classify`) and `cache/` (spaCy annotations and embeddings, about
0.6 GB).

## Report

The report source is `report/task5_report.tex`, with references in
`report/bibliography.bib`. `make assets` copies the scripts and the figures into
`report/`, so that the folder also compiles on Overleaf. `make overleaf-zip` packs
`report/` for upload, and `make overleaf-import ZIP=...` brings an Overleaf export
back.

## Layout

```text
task5/
├── prepare_dataset.py   # part 1: dataset from the EMO metadata
├── preprocess.py        # spaCy pass: lemmas, POS, stop words, fastText vectors
├── analyze_text.py      # part 2: length, vocabulary, word clouds, POS
├── embed.py             # Sentence-BERT sentence embeddings
├── classify.py          # parts 3-4: representations, logistic regression, evaluation
├── Makefile
├── pyproject.toml
├── uv.lock
├── outputs/             # statistics, figures, results
└── report/
    ├── task5_report.tex
    ├── bibliography.bib
    ├── plots/           # filled by make assets
    └── task5_report.pdf
```
