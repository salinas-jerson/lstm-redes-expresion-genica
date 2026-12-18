#!/usr/bin/env bash
# Curva de aprendizaje (Sección 9.5): la configuración final de cada red (LSTM y MLP) con los últimos 5 000, 20 000, 40 000 y 60 000 registros
# del tramo de entrenamiento (normalización y base ajustadas con esos registros; validación y prueba fijas).
# El punto de 80 000 registros es la semilla 1 del modo semillas. Varias corridas a la vez en hilos del mismo
# proceso (con 60 000 registros, ~1.6 GB).
#   uso:  scripts/06_curva.sh [hilos=4] [a_la_vez=2]
source "$(dirname "$0")/comun.sh"
correr train/curva.log "${1:-4}" --modo curva --modelo ambos --registros 5000,20000,40000,60000 --paralelo "${2:-2}"
