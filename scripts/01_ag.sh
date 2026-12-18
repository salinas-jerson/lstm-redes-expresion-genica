#!/usr/bin/env bash
# Algoritmo genético de hiperparámetros (Sección 9.2.1; 8 individuos por generación; se detiene tras 8 generaciones sin mejorar
# el mejor skill de validación en 0.0005, o a las 100). Si se interrumpe, el mismo comando lo reanuda: las
# generaciones registradas se conservan y los individuos en curso siguen desde su último punto (cada 20 épocas).
# Memoria: ~1 GB por proceso + ~0.5 GB por individuo simultáneo (picos de ~2.3 GB con 2 y ~3.4 GB con 3).
#   uso:  scripts/01_ag.sh <lstm|mlp|ambos> [hilos=4] [individuos_a_la_vez=2]
source "$(dirname "$0")/comun.sh"
correr train/ag_$1.log "${2:-4}" --modo ag --modelo "$1" --paralelo "${3:-2}"
