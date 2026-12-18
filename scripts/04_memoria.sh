#!/usr/bin/env bash
# Longitud de la historia (Sección 9.5, tabla «Longitud de la historia»): ventana de datos de 80 instantes,
# semilla 1, máximo 300 épocas.
#   1) LSTM con la configuración final y todas las ventanas de entrenamiento: 2, 20, 40 y 80 pasos
#      (2 a la vez en un proceso, compartiendo los datos; ~1-1.8 GB).
#   2) LSTM con la configuración de una etapa previa de la búsqueda y MLP con su configuración final, con 1 de
#      cada 4 ventanas de entrenamiento: 2, 20, 40 y 80 pasos.
# Requiere las semillas de las configuraciones finales (scripts/02_semillas.sh tesis).
#   uso:  scripts/04_memoria.sh [hilos=4]
source "$(dirname "$0")/comun.sh"
H=${1:-4}
correr train/memoria.log "$H" --modo memoria --config final --sufijo _g09i1 --pasos 80,2,20,40 --paralelo 2
correr train/memoria.log "$H" --modo memoria --config previa --recorte 4 --arqs lstm,mlp --pasos 2,20,40,80
