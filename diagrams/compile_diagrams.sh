#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${SCRIPT_DIR}/../media/diagrams"
mkdir -p "${OUT_DIR}"

PDFLATEX="${PDFLATEX:-pdflatex}"
if ! command -v "${PDFLATEX}" >/dev/null 2>&1 && [ -x /Library/TeX/texbin/pdflatex ]; then
    PDFLATEX="/Library/TeX/texbin/pdflatex"
fi

for tex in surgical_cbf_deepc_architecture surgical_field_cbf_geometry adaptive_lasso_hankel; do
    echo "Compiling ${tex}.tex..."
    (
        cd "${SCRIPT_DIR}"
        "${PDFLATEX}" -interaction=nonstopmode -halt-on-error "${tex}.tex" >/dev/null
        pdftoppm -png -r 260 -singlefile "${tex}.pdf" "${OUT_DIR}/${tex}"
        rm -f "${tex}.aux" "${tex}.log" "${tex}.pdf"
    )
done

echo "Compiled all surgical TikZ diagrams into ${OUT_DIR}"
