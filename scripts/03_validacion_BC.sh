#!/usr/bin/env bash
# Evaluación adicional de robustez (Sección 9.4): la configuración final de cada red se reentrena, sin cambiar sus
# hiperparámetros, en los conjuntos B (proteína no medida) y C (ráfagas). Semilla 1; ~1-1.7 GB por proceso.
#   uso:  scripts/03_validacion_BC.sh <lstm|mlp|ambos> [hilos=4]
source "$(dirname "$0")/comun.sh"
correr train/validacion_$1.log "${2:-4}" --modo validacion --modelo "$1"
