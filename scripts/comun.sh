# Configuración común de los scripts (se incluye con `source`). Variables de entorno opcionales:
#   PYTHON     intérprete con las dependencias de requirements.txt (por defecto: python)
#   HILOS      hilos de cálculo por proceso (OMP_NUM_THREADS); por defecto, el argumento de cada script
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
PY=${PYTHON:-python}
mkdir -p train
# Si la memoria se agota, el sistema termina primero estos entrenamientos y no otros programas
# (todos los modos se reanudan desde su último punto guardado).
echo 1000 > /proc/self/oom_score_adj 2>/dev/null || true
correr() {   # correr <log> <hilos> <argumentos de run_regrs.py...>
    local log=$1 hilos=$2; shift 2
    echo "##### $(date '+%F %T') run_regrs.py $*" >> "$log"
    OMP_NUM_THREADS=$hilos nice -n 10 "$PY" -u run_regrs.py "$@" >> "$log" 2>&1 < /dev/null
    echo "##### $(date '+%F %T') fin (código $?)" >> "$log"
}
