#!/usr/bin/env bash
# Build report.pdf from REPORT.md (needs pandoc + tectonic: brew install pandoc tectonic).
set -euo pipefail
cd "$(dirname "$0")"
pandoc REPORT.md --citeproc --pdf-engine=tectonic -H header.tex \
  -V geometry:margin=1in -V fontsize=11pt -V colorlinks=true -o report.pdf
echo "wrote report/report.pdf"
