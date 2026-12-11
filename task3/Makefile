# vim: set ft=make tw=99 nu noet ts=8 sw=8:
# =============================================================================
# NLP Task 3 -- Work with YourTTS -- Makefile
#
# Prerequisites:
#   All platforms: uv
#   Linux/macOS:   GNU Make and standard Unix utilities (including find, zip and unzip)
#   Windows:       GNU Make and Unix utilities via MSYS2, Git Bash, or WSL
#
# Optional development tools:
#   Python:      ruff and black (installed via uv)
#   Shell:       shellcheck and shfmt
#   Report:      latexmk and a LaTeX distribution (including pdflatex and BibTeX)
# =============================================================================

# --- Configuration ------------------------------------------------------------
LATEXMK := latexmk
OUT_DIR := outputs
REPORT_DIR := report
REPORT_TEX := $(REPORT_DIR)/task3_report.tex
REPORT_PDF := $(REPORT_DIR)/task3_report.pdf
PY := uv run --no-sync python -B
# Files the report includes; copied into report/ (the figures into
# report/plots/) so that Overleaf has them too.
REPORT_CODE := synthesize.py analyze.py prepare_dataset.py zip_part.py finetune.py \
	compare_finetuned.py
REPORT_PLOTS := $(addprefix $(OUT_DIR)/,analysis_en.pdf analysis_lt.pdf durations.pdf \
	finetune_loss.pdf before_after.pdf)
# Upper bound for fine-tuning; the run is meant to be stopped with Ctrl+C.
EPOCHS := 1000

# --- Phony targets --------------------------------------------------------------
.PHONY: all help setup synthesize analyze dataset dataset-list
.PHONY: finetune finetune-continue finetune-smoke-test compare assets
.PHONY: pylint shlint lint
.PHONY: overleaf-zip overleaf-import report clean-report-aux clean-report
.PHONY: clean

# --- Default ------------------------------------------------------------------
.DEFAULT_GOAL := help

all: setup synthesize analyze dataset
	@echo ""
	@echo "=== Full pipeline complete. ==="

help:
	@echo ""
	@echo "  make all                      Run setup, synthesis, analysis and dataset"
	@echo "  make setup                    Install Python dependencies"
	@echo "  make synthesize               List YourTTS languages and synthesise EN and LT"
	@echo "  make analyze                  Plot and compare natural and synthesised speech"
	@echo "  make dataset                  Build the Lithuanian EMO dataset in dataset/"
	@echo "  make dataset-list             List speaker-emotion pairs in the archive part"
	@echo "  make finetune                 Fine-tune YourTTS on dataset/ (additional task)"
	@echo "  make finetune-continue        Resume a stopped fine-tuning run"
	@echo "  make finetune-smoke-test      Fine-tune for one epoch to check the setup"
	@echo "  make compare                  Synthesise with the fine-tuned model and compare"
	@echo "  make assets                   Copy the code and figures into report/"
	@echo "  make pylint                   Lint & format Python code"
	@echo "  make shlint                   Lint & format shell scripts"
	@echo "  make lint                     Run pylint & shlint"
	@echo "  make overleaf-zip             Zip report/ for upload to Overleaf"
	@echo "  make overleaf-import ZIP=...  Replace report/ with an Overleaf export," \
		"keeping the PDF"
	@echo "  make report                   Compile the LaTeX report"
	@echo "  make clean-report-aux         Remove LaTeX temporary files, keeping the PDF"
	@echo "  make clean-report             Remove all generated LaTeX files, including the PDF"
	@echo "  make clean                    Remove generated caches and LaTeX temporary files"
	@echo "  make help                     Show this message"
	@echo ""

# --- Setup --------------------------------------------------------------------
setup:
	uv sync

# --- Synthesis and analysis ---------------------------------------------------
synthesize:
	$(PY) synthesize.py

analyze:
	$(PY) analyze.py

# --- Dataset ------------------------------------------------------------------
dataset:
	$(PY) prepare_dataset.py

dataset-list:
	$(PY) prepare_dataset.py --list

# --- Fine-tuning (additional task) --------------------------------------------
# Stop with Ctrl+C at any time; resume with make finetune-continue.
finetune:
	$(PY) finetune.py --epochs $(EPOCHS)

finetune-continue:
	$(PY) finetune.py --continue

finetune-smoke-test:
	$(PY) finetune.py --epochs 1

compare:
	$(PY) compare_finetuned.py

# --- Report assets ------------------------------------------------------------
# Figures not produced yet are skipped with a warning, so that the report
# can be built step by step.
assets:
	mkdir -p $(REPORT_DIR)/plots
	cp $(REPORT_CODE) $(REPORT_DIR)/
	@for f in $(REPORT_PLOTS); do \
		if test -f "$$f"; then cp "$$f" $(REPORT_DIR)/plots/; \
		else echo "Skipping $$f (not produced yet)" >&2; fi; \
	done
	@echo "==> Copied report assets into $(REPORT_DIR)/"

# --- Lint & format Python -----------------------------------------------------
pylint:
	@echo "==> Linting & formatting Python code"
	@uv run ruff check --select I --fix .
	@uv run black --line-length=88 --preview --enable-unstable-feature=string_processing .
	@uv run ruff check . --fix

# --- Lint & format shell scripts ----------------------------------------------
shlint:
	@echo "==> Linting & formatting shell scripts"
	@find . \( -path './.venv' -o -path './.git' \) -prune -o \
		-type f -name '*.sh' -exec shellcheck {} +
	@find . \( -path './.venv' -o -path './.git' \) -prune -o \
		-type f -name '*.sh' \
		-exec shfmt -ln=bash -s -i 2 -bn -ci -sr -w {} +

# Lint and also format (!) all supported languages (modifies files).
lint: pylint shlint
	@echo "==> Linting and formatting complete"

# --- Overleaf -----------------------------------------------------------------
# The report is written in Overleaf. Its Git sync needs a paid plan, so the
# sources go up as a zip (New Project > Upload Project) and come back as a zip
# export (Menu > Download > Source). Files deleted in Overleaf are deleted here
# too; the compiled PDF is kept.
overleaf-zip: assets
	rm -f task3_report_overleaf.zip
	cd $(REPORT_DIR) && zip -q -r ../task3_report_overleaf.zip . \
		-x '*.aux' '*.log' '*.out' '*.fls' '*.fdb_latexmk' '*.toc' '*.bbl' '*.blg' \
		'$(notdir $(REPORT_PDF))'
	@echo "==> Wrote task3_report_overleaf.zip"

overleaf-import:
	@test -n "$(ZIP)" || { echo "Usage: make overleaf-import ZIP=path/to/export.zip"; exit 1; }
	@test -f "$(ZIP)" || { echo "No such file: $(ZIP)"; exit 1; }
	@echo "==> Importing $(ZIP) into $(REPORT_DIR)/"
	mkdir -p $(REPORT_DIR)
	find $(REPORT_DIR) -mindepth 1 ! -name '$(notdir $(REPORT_PDF))' -delete
	unzip -q -o "$(ZIP)" -d $(REPORT_DIR)
	@echo "==> Imported. Review the changes with: git status $(REPORT_DIR)"

# --- Report -------------------------------------------------------------------
report:
	$(LATEXMK) -pdf -cd -interaction=nonstopmode -halt-on-error $(REPORT_TEX)
	@echo "==> Report compiled: $(REPORT_PDF)"

clean-report-aux:
	$(LATEXMK) -c -cd $(REPORT_TEX)

clean-report:
	$(LATEXMK) -C -cd $(REPORT_TEX)

# --- Clean -------------------------------------------------------------------
# Remove disposable caches and LaTeX temporary files without deleting the
# environment, the outputs, the dataset or the report PDF.
clean: clean-report-aux
	@echo "==> Cleaning generated caches"
	@find . -name .venv -prune -o \
		-type d \( \
			-name __pycache__ -o \
			-name .pytest_cache -o \
			-name .mypy_cache -o \
			-name .ruff_cache -o \
			-name .ipynb_checkpoints \
		\) -prune -exec rm -rf -- {} +
	@rm -rf htmlcov .coverage .coverage.*
	@echo "==> Cleanup complete"
