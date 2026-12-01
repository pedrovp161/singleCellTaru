#!/usr/bin/env bash
# Converte um .py (jupytext percent) em .ipynb e o executa, gravando as saídas.
# Uso: ./build_notebook.sh <caminho/sem/extensao> [timeout_seg]
#   ./build_notebook.sh 01A_auditoria_estrutural
#   ./build_notebook.sh reanalise/R01_base_corrigida 7200
set -euo pipefail
CLAUDE_DIR="/mnt/SATA/singleCellTaru/src/scripts/claude"
VENV="/mnt/SATA/singleCellTaru/.venv/bin"
NAME="$1"
TIMEOUT="${2:-3600}"

cd "$CLAUDE_DIR"
"$VENV/jupytext" --to notebook --output "${NAME}.ipynb" "${NAME}.py"
"$VENV/jupyter" nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout="$TIMEOUT" \
    --ExecutePreprocessor.kernel_name=python3 \
    "${NAME}.ipynb"
echo "OK: ${NAME}.ipynb"
