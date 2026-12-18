#!/usr/bin/env bash
# Genera los conjuntos A, B y C con la extensión de SysGenSIM (GNU Octave + paquete statistics; probado con
# Octave 10.3.0 y statistics 1.8.2, con los que los conjuntos de la tesis se reproducen byte a byte).
# Usa la extensión de SysGenSIM de la carpeta sysgensim/ del repositorio (o la indicada en SYSGENSIM).
# Único archivo de entrada: sysgensim/entradas/p_candA.mat (parámetros base de SysGenSIM), que resim_densa.m
# carga solo. La red, la lógica de regulación y la serie se generan con la semilla 1.
# Los tres comparten la red; B agrega una proteína no medida y C ráfagas transcripcionales.
# Cada conjunto: una serie de 100 000 registros temporales x 200 genes (~170-330 MB en datos/), unos 4-5 minutos.
#   uso:  scripts/00_generar_datos.sh [A|B|C ...]   (sin argumentos: los tres)
source "$(dirname "$0")/comun.sh"
SYSGENSIM=${SYSGENSIM:-$PWD/sysgensim}   # comun.sh deja la raíz del repositorio como carpeta actual
declare -A ARGS=(
    [A]="'datos/densa20_g200_t100k', 1, 20, [], [], 200"
    [B]="'datos/prot20_g200_t100k', 1, 20, [], [], 200, [0.05 0.3]"
    [C]="'datos/burst20_g200_t100k', 1, 20, [], [], 200, [], [1 4 0.5 2]"
)
for c in ${@:-A B C}; do
    octave --no-gui --eval "pkg load statistics; addpath('$SYSGENSIM'); resim_densa(1, 0.02, 100000, ${ARGS[$c]})"
done
