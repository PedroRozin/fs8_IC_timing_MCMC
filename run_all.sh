#!/usr/bin/env bash
# Corre la comparación completa: primero la red (rápida), después CLASS, y arma la tabla.
#   PYTHON=/ruta/a/python NCORES=20 ./run_all.sh
# Para dejarlo corriendo sin la terminal abierta:
#   nohup ./run_all.sh > outputs/run_all.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")"
PYTHON=${PYTHON:-python}
NCORES=${NCORES:-20}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p outputs
echo "[$(date -Is)] smoke test"
"$PYTHON" tests/smoke_test.py
echo "[$(date -Is)] cadenas con la red"
"$PYTHON" scripts/run_comparison.py --ic nn --ncores "$NCORES"
echo "[$(date -Is)] cadenas con CLASS"
"$PYTHON" scripts/run_comparison.py --ic class --ncores "$NCORES"
echo "[$(date -Is)] resumen"
"$PYTHON" scripts/summarize_comparison.py
echo "[$(date -Is)] listo"
