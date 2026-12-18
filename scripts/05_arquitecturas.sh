#!/usr/bin/env bash
# Arquitecturas de la corrección sobre VARSigmoide (Sección 9.5, tabla «Arquitecturas de la corrección LSTM»):
# LSTM bidireccional, LSTM + LSTM bidireccional, ramas sobre el tiempo y los genes, e interacciones
# multiplicativas, con 2 y 20 pasos y 1 de cada 4 ventanas de entrenamiento, con la configuración de LSTM de una
# etapa previa de la búsqueda (la fila de la LSTM simple es la de scripts/04_memoria.sh). Después, confirmación de
# la LSTM + LSTM bidireccional frente a la LSTM simple con todas las ventanas y las semillas 1 y 2.
#   uso:  scripts/05_arquitecturas.sh [hilos=4]
source "$(dirname "$0")/comun.sh"
H=${1:-4}
correr train/arquitecturas.log "$H" --modo memoria --config previa --recorte 4 --arqs bilstm,apilada,inter,ejes --pasos 2,20
correr train/arquitecturas.log "$H" --modo confirmar --arqs lstm,apilada --semillas 1,2
