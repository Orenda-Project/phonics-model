#!/usr/bin/env bash
# Build main.pdf. Needs python3 + matplotlib and one LaTeX engine.
# Tectonic (no sudo): download the static binary from
#   https://github.com/tectonic-typesetting/tectonic/releases  into ~/.local/bin
set -euo pipefail
cd "$(dirname "$0")"
python3 make_figures.py
if command -v tectonic >/dev/null 2>&1; then
  tectonic --keep-logs main.tex
elif [ -x "$HOME/.local/bin/tectonic" ]; then
  "$HOME/.local/bin/tectonic" --keep-logs main.tex
elif command -v latexmk >/dev/null 2>&1; then
  latexmk -pdf -interaction=nonstopmode main.tex
else
  pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex
fi
pdfinfo main.pdf | grep Pages
