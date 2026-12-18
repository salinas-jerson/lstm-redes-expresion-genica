#!/usr/bin/env bash
# Reentrena hasta la parada temprana (20 épocas sin mejora, máximo 1500) el individuo de referencia y el mejor
# del AG con las semillas 1 a 5: base de la diferencia pareada (Sección 9.2.2, hipótesis específica 2) y del modelo final (Sección 9.2.3).
# Se reanuda: omite las semillas ya entrenadas.
#   uso:  scripts/02_semillas.sh <lstm|mlp|ambos> [hilos=4]
#         Referencia y mejor del AG propio (carpetas referencia_s<k> y mejor_s<k>), un entrenamiento a la vez
#         (reproducible); ~1 GB de memoria.
#   uso:  scripts/02_semillas.sh tesis [hilos=3]
#         Las configuraciones exactas de la tesis, sin repetir el AG: la referencia de cada red y los mejores
#         individuos de sus AG, LSTM g09i1 (2 semillas a la vez) y MLP g16i6 (3 a la vez), como se entrenaron.
#         Con varias semillas a la vez en un proceso el resultado no es reproducible bit a bit (generador
#         aleatorio de PyTorch común a los hilos); ~2.5-3.5 GB de memoria.
# Vectores (orden de los genes en MANUAL.md, sección 5):
#   referencia  [3, 5, 32, 0.001, 0.9, 0.999, 1e-05, 0, 256, 0, 1.0]
#   LSTM g09i1  [3, 5, 48, 0.0007541, 0.8438524589439403, 0.9276, 1.616e-05, 0, 157, 0, 0.500001]
#   MLP g16i6   [6, 5, 61, 0.0005488899592229376, 0.8471641077416868, 0.9691084426287511, 1.830073859990557e-05, 1, 471, 1, 0.9739778658122881]
source "$(dirname "$0")/comun.sh"
if [ "$1" = "tesis" ]; then
    H=${2:-3}
    correr train/semillas_tesis.log "$H" --modo semillas --modelo ambos --individuo "[3, 5, 32, 0.001, 0.9, 0.999, 1e-05, 0, 256, 0, 1.0]" \
        --nombre referencia --semillas 1,2,3,4,5
    correr train/semillas_tesis.log "$H" --modo semillas --modelo lstm --paralelo 2 --nombre g09i1 --semillas 1,2,3,4,5 \
        --individuo "[3, 5, 48, 0.0007541, 0.8438524589439403, 0.9276, 1.616e-05, 0, 157, 0, 0.500001]"
    correr train/semillas_tesis.log "$H" --modo semillas --modelo mlp --paralelo 3 --nombre g16i6 --semillas 1,2,3,4,5 \
        --individuo "[6, 5, 61, 0.0005488899592229376, 0.8471641077416868, 0.9691084426287511, 1.830073859990557e-05, 1, 471, 1, 0.9739778658122881]"
else
    correr train/semillas_$1.log "${2:-4}" --modo semillas --modelo "$1"
fi
