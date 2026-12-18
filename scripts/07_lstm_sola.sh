#!/usr/bin/env bash
# LSTM sin la base VARSigmoide (Sección 9.5, tabla «LSTM sin la base»): predicción directa y sobre la persistencia,
# con el individuo de referencia (128 unidades, 3 pasos), parada temprana (máximo 1500 épocas) y la tasa de
# aprendizaje a la mitad tras 10 épocas sin mejora.
#   uso:  scripts/07_lstm_sola.sh [hilos=4]
source "$(dirname "$0")/comun.sh"
correr train/lstm_sola.log "${1:-4}" --modo lstm_sola
