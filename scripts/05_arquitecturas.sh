#!/usr/bin/env bash
# Arquitecturas de la corrección sobre VARSigmoide (Sección 9.5, tabla «Arquitecturas de la corrección LSTM»):
# LSTM simple, LSTM bidireccional, LSTM + LSTM bidireccional, ramas sobre el tiempo y los genes (las variantes
# recurrentes) e interacciones multiplicativas, con el individuo de referencia, 2 y 20 pasos, 1 de cada 4 ventanas
# de entrenamiento y ventana de datos de 80 instantes. Después, la corrección que supera a la LSTM simple de 2 pasos
# por más de 0.001 en validación (interacciones) se compara con ella con todas las ventanas y las semillas 1 y 2.
#   uso:  scripts/05_arquitecturas.sh [hilos=4]
source "$(dirname "$0")/comun.sh"
H=${1:-4}
correr train/arquitecturas.log "$H" --modo memoria --config referencia --recorte 4 --sufijo _ref \
    --arqs lstm,bilstm,apilada,inter,ejes --pasos 2,20 --paralelo 2
correr train/arquitecturas.log "$H" --modo confirmar --arqs lstm,inter --semillas 1,2 --pasos 2 --paralelo 4
