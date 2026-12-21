#!/usr/bin/env bash
# Longitud de la historia (Sección 9.5, tabla «Longitud de la historia»): configuración final de cada red con
# todas las ventanas de entrenamiento, ventana de datos de 80 instantes, semilla 1, máximo 300 épocas y 2, 20, 40
# y 80 pasos (varias historias a la vez en un proceso, compartiendo los datos: 2 de la LSTM, 4 del MLP; ~1-1.8 GB).
# Requiere las semillas de las configuraciones finales (scripts/02_semillas.sh tesis).
#   uso:  scripts/04_memoria.sh [hilos=4]
source "$(dirname "$0")/comun.sh"
H=${1:-4}
correr train/memoria.log "$H" --modo memoria --config final --sufijo _g09i1 --arqs lstm --pasos 2,20,40,80 --paralelo 2
correr train/memoria.log "$H" --modo memoria --sufijo _g16i6 --arqs mlp --pasos 2,20,40,80 --paralelo 4
