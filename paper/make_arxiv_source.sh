#!/usr/bin/env bash
# Writes arxiv_src/ : the upload bundle for arXiv with every TeX comment removed.
# arXiv publishes the source, so the "% src:" notes (internal paths, log entries)
# must not be in the uploaded main.tex. The commented main.tex stays in this repo.
set -euo pipefail
cd "$(dirname "$0")"
./build.sh >/dev/null
rm -rf arxiv_src && mkdir -p arxiv_src/figures
python3 - <<'PY'
import re
src = open("main.tex").read().split("\n")
out = []
for line in src:
    line = re.sub(r"(?<!\\)%.*$", "", line)   # keep \% , drop comments
    if line.strip() == "" and out and out[-1].strip() == "" :
        continue
    out.append(line.rstrip())
open("arxiv_src/main.tex", "w").write("\n".join(out) + "\n")
bib = [l for l in open("refs.bib").read().split("\n") if not l.lstrip().startswith("%")]
open("arxiv_src/refs.bib", "w").write("\n".join(bib))
PY
cp figures/*.pdf arxiv_src/figures/
cp main.bbl arxiv_src/ 2>/dev/null || true
if grep -n "%" arxiv_src/main.tex | grep -v '\\%' ; then echo "comment left in arxiv_src/main.tex" >&2; exit 1; fi
echo "arxiv_src/ ready: $(ls arxiv_src | tr '\n' ' ')"
