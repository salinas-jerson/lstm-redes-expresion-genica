#!/usr/bin/env bash
# Prueba complementaria (Sección 9.2.3): la configuración de LSTM de una etapa previa de la búsqueda reentrenada
# con la tasa de aprendizaje a la mitad tras 5 épocas sin mejora (ReduceLROnPlateau), semillas 1 y 2.
#   uso:  scripts/08_programador.sh [hilos=4]
source "$(dirname "$0")/comun.sh"
correr train/programador.log "${1:-4}" --modo programador --semillas 1,2
