# vim: set ft=make tw=99 nu noet ts=8 sw=8:
# =============================================================================
# NLP Task 2 -- 10-Word Speech Recognition under Noise -- Makefile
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
REPORT_TEX := $(REPORT_DIR)/task2_report.tex
REPORT_PDF := $(REPORT_DIR)/task2_report.pdf
PY := uv run --no-sync python -B
# Files the report includes; copied into report/ (the figures into
# report/plots/) so that Overleaf has them too.
REPORT_CODE := prepare_data.py features.py train.py evaluate.py
REPORT_PLOTS := $(addprefix $(OUT_DIR)/,feature_example.pdf training.pdf noisy_example.pdf \
	accuracy_vs_snr.pdf per_word.pdf confusion.pdf)

# --- Phony targets --------------------------------------------------------------
.PHONY: all help setup data features smoke-test train evaluate assets
.PHONY: pylint shlint lint
.PHONY: overleaf-zip overleaf-import report clean-report-aux clean-report
.PHONY: clean

# --- Default ------------------------------------------------------------------
.DEFAULT_GOAL := help

all: setup data features train evaluate
	@echo ""
	@echo "=== Full pipeline complete. ==="

help:
	@echo ""
	@echo "  make all                      Run setup, data, features, train and evaluate"
	@echo "  make setup                    Install Python dependencies"
	@echo "  make data                     Download Speech Commands, split by speaker (data/)"
	@echo "  make features                 Compute log-mel features of all recordings"
	@echo "  make smoke-test               Train for one epoch to check the setup"
	@echo "  make train                    Train the CNN on clean speech (outputs/)"
	@echo "  make evaluate                 Test the CNN on clean and noisy speech"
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

# --- Pipeline -----------------------------------------------------------------
# The download (2.3 GB) and extraction are skipped when already done.
data:
	$(PY) prepare_data.py

features:
	$(PY) features.py

smoke-test:
	$(PY) train.py --epochs 1

train:
	$(PY) train.py

evaluate:
	$(PY) evaluate.py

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
	rm -f task2_report_overleaf.zip
	cd $(REPORT_DIR) && zip -q -r ../task2_report_overleaf.zip . \
		-x '*.aux' '*.log' '*.out' '*.fls' '*.fdb_latexmk' '*.toc' '*.bbl' '*.blg' \
		'$(notdir $(REPORT_PDF))'
	@echo "==> Wrote task2_report_overleaf.zip"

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
