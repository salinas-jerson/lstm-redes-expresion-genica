# VARSigmoide + corrección neuronal del residuo (LSTM o MLP) sobre una red simulada de 200 genes, con
# hiperparámetros elegidos por un algoritmo genético (AG). Cada modo corresponde a un experimento de la tesis;
# los scripts de scripts/ lo ejecutan con los argumentos usados. Correr desde la carpeta del código; ver MANUAL.md.
#
# Modos (--modo), con la sección de la tesis que reporta su resultado:
#   "ag"          AG de hiperparámetros (Sección 9.2.1)            -> train/ag_<modelo>_todos_todos200_densa20/
#   "semillas"    referencia y mejor del AG reentrenados con 5 semillas, parada temprana (Secciones 9.2.2 y 9.2.3)
#                 -> train/semillas_<modelo>_todos_todos200_densa20/<nombre>_s<k>/
#   "validacion"  configuración final reentrenada sin cambiar hiperparámetros en los conjuntos B y C (Sección 9.4)
#                 -> train/validacion_<modelo>_<B|C>/
#   "memoria"     longitud de la historia y arquitecturas de la corrección, ventana de 80 instantes (Sección 9.5)
#                 -> train/memoria_densa20<sufijo>/<arq>_p<pasos>/
#   "confirmar"   LSTM + LSTM bidireccional frente a la LSTM simple, todas las ventanas, semillas 1 y 2 (Sección 9.5)
#                 -> train/confirmar_densa20/<arq>_s<semilla>/
#   "lstm_sola"   LSTM sin la base VARSigmoide, directa y sobre la persistencia (Sección 9.5) -> train/lstm_sola_densa20/
#   "curva"       configuración final con los últimos N registros de entrenamiento (Sección 9.5)
#                 -> train/curva_densa20/<modelo>_n<N>/
#   "programador" tasa de aprendizaje a la mitad tras 5 épocas sin mejora (Sección 9.2.3)
#                 -> train/programador_densa20/lstm_s<semilla>/
MODO = "ag"
MODELO = "ambos"      # (modo ag) "lstm": VARSigmoideLSTM | "mlp": VARSigmoideMLP | "ambos": los dos AG a la vez,
                     # cada uno con su población y su carpeta, compartiendo el df, las ventanas y la base VARSigmoide
N_PARALELO = None     # (modo ag) individuos a la vez POR AG; None: 2 con un modelo, 1 por AG con "ambos"
                     # (en total 2 entrenamientos a la vez: ~3.9 GB de pico; 3 a la vez no entra en 5.8 GB)
SEMILLAS = (1, 2, 3, 4, 5)         # (modo semillas) repeticiones del individuo de referencia y del mejor del AG
EPOCAS_AG = 300                    # presupuesto de búsqueda del AG (evaluación aproximada de cada individuo)
EPOCAS_FINAL = 1500                # (modos semillas y validacion) reentrenamiento con parada temprana (20 épocas sin mejora) o hasta este máximo
CONJUNTOS_VAL = {"B": "datos/prot20_g200_t100k",    # (modo validacion) misma red que A + proteína no medida
                 "C": "datos/burst20_g200_t100k"}   #                    misma red que A + ráfagas ON/OFF
GENERACIONES_MAX = 100   # (modo ag) tope de generaciones de 8 individuos
PACIENCIA_AG = 8         # (modo ag) se detiene tras 8 generaciones seguidas sin mejorar el mejor skill val...
MEJORA_MIN = 5e-4        # ...en al menos 0.0005. Si se corta (Ctrl+C, apagado), al volver a correr el mismo
                         # comando se REANUDA desde la última generación registrada en historial.csv
ENTRADA = "todos"        # los 200 genes son entrada y salida (nombre de las carpetas de train/)

import argparse
_p = argparse.ArgumentParser(description="VARSigmoide + LSTM|MLP con AG de hiperparámetros")
_p.add_argument("--modo", choices=("ag", "semillas", "validacion", "memoria", "confirmar", "lstm_sola", "curva",
                                   "programador"), default=MODO)
_p.add_argument("--modelo", choices=("lstm", "mlp", "ambos"), default=MODELO)
_p.add_argument("--paralelo", type=int, default=N_PARALELO, help="entrenamientos a la vez (hilos de un mismo proceso)")
_p.add_argument("--generaciones", type=int, default=GENERACIONES_MAX)
_p.add_argument("--paciencia-ag", type=int, default=PACIENCIA_AG)
_p.add_argument("--epocas-final", type=int, default=EPOCAS_FINAL, help="épocas máximas al reentrenar con parada temprana")
_p.add_argument("--individuo", default=None, help='(modo semillas) entrena solo este vector, p. ej. "[3, 5, 48, ...]", '
                                                 'con --semillas, en carpetas <--nombre>_s<semilla>')
_p.add_argument("--nombre", default="mejor", help="(modo semillas con --individuo) prefijo de las carpetas")
_p.add_argument("--semillas", default="1,2", help='(modos semillas con --individuo, confirmar y programador) p. ej. "1,2"')
_p.add_argument("--config", choices=("final", "previa"), default="final",
                help="(modo memoria) configuración de la LSTM: la final o la de una etapa previa de la búsqueda")
_p.add_argument("--arqs", default="lstm", help="(modos memoria y confirmar) correcciones: lstm,mlp,bilstm,apilada,ejes,inter")
_p.add_argument("--pasos", default=None, help='(modo memoria) pasos de historia, p. ej. "2,20,40,80"')
_p.add_argument("--recorte", type=int, default=1, help="(modo memoria) usa 1 de cada n ventanas de entrenamiento")
_p.add_argument("--sufijo", default="", help='(modo memoria) sufijo de la carpeta de resultados, p. ej. "_g09i1"')
_p.add_argument("--registros", default="5000,20000,40000,60000", help="(modo curva) registros de entrenamiento")
_a = _p.parse_args()
MODO, MODELO, N_PARALELO = _a.modo, _a.modelo, _a.paralelo
MODELOS_SEL = ("lstm", "mlp") if MODELO == "ambos" else (MODELO,)
if N_PARALELO is None:
    N_PARALELO = 1 if len(MODELOS_SEL) > 1 else 2
GENERACIONES_MAX, PACIENCIA_AG = _a.generaciones, _a.paciencia_ag
EPOCAS_FINAL = _a.epocas_final

from modulos.librerias import *
from modulos import geneticA as AG
from modulos import preparaDatos as leer
from arquitecturas.varsigmoide import VARSigmoideLSTM, VARSigmoideMLP
from arquitecturas.variantes import (VARSigmoideLSTMInter, VARSigmoideBiLSTM, VARSigmoideLSTMApilada,
                                        VARSigmoideLSTMEjes)
from arquitecturas.lstm_sola import LSTMDirecta, LSTMPersistencia

import warnings
warnings.filterwarnings("ignore", category=UserWarning, message=".*cu.*")
has_mps = torch.backends.mps.is_built()
device = "mps" if has_mps else "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
# hilos: OMP_NUM_THREADS si está definido (p. ej. pruebas de baja prioridad junto a otros procesos); si no, todos
torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]) if os.environ.get("OMP_NUM_THREADS") else
                      max(1, os.cpu_count() // (N_PARALELO * len(MODELOS_SEL) if MODO == "ag" else 1)))

# ------------------------------------------------------------------------------------------ datos
# Conjunto A: red libre de escala de 200 genes (grado 20, ~10 reguladores por gen, lógica AND/OR), 1 serie de
# 100 000 tiempos, generada con resim_densa.m de la extensión de SysGenSIM (ver CAMBIOS_TESIS.md del simulador).
# Los conjuntos B y C (misma red con una variable no medida) se usan solo en el modo validacion (CONJUNTOS_VAL).
DATOS = "datos/densa20_g200_t100k"
# Las carpetas de train/ llevan el nombre del conjunto (p. ej. _densa20).
SUF_DATOS = "_" + os.path.basename(DATOS).split("_")[0]
VENTANA = 20          # ventana de datos fija; la red ve los últimos `pasos` (gen 0 del cromosoma)
PASOS_MEMORIA = (2, 20, 40, 80)   # (modo memoria) historia de la LSTM, con la ventana de datos de 80 tiempos
if MODO == "memoria":
    VENTANA = max(PASOS_MEMORIA)  # 80 instantes, para que quepa la historia más larga
HORIZONTE = 5
N_TEST = 10_000       # últimos 10 000 tiempos: test; antes, 10 % val y el resto train (80 000)
ts_tamano = N_TEST - VENTANA - HORIZONTE + 1       # en ventanas
MODELOS = {"lstm": VARSigmoideLSTM, "mlp": VARSigmoideMLP}
# (modo lstm_sola) LSTM sin base: (variante, gen 2 del cromosoma = unidades / 4, pasos de historia); el resto del
# cromosoma es el del individuo de referencia (128 unidades, 3 pasos)
LSTM_SOLA = {"directa": LSTMDirecta, "persistencia": LSTMPersistencia}
GRILLA_SOLA = [("directa", 32, 3), ("persistencia", 32, 3)]

df_crudo = pd.read_csv(f"{DATOS}/IND_r1.csv", header=None)
N_TRAIN = len(df_crudo) - N_TEST - int(0.1 * len(df_crudo))          # 80 000
no_hk, ETIQ_OBJ = list(range(df_crudo.shape[1])), f"todos{df_crudo.shape[1]}"     # los 200 genes
print(f"modo {MODO} | modelo {MODELO} | {len(no_hk)} genes | paralelo {N_PARALELO}")

def datos_entrada(entrada):
    """(df, genes objetivo en columnas del df): los 200 genes son entrada y salida."""
    return df_crudo, list(no_hk)


# -------------------------------------------------------------------------------------- cromosoma
geneSegment = [
    (2, 20),          # 0: pasos que ve la red (historia)
    (5, 5),           # 1: horizonte FIJO (cambiarlo cambia la tarea y el fitness deja de ser comparable)
    (8, 64),          # 2: tamaño oculto / multiple (x4 -> 32..256)
    (0.0001, 0.0015), # 3: tasa de aprendizaje
    (0.8, 0.99),      # 4: beta1
    (0.9, 0.9999),    # 5: beta2
    (1e-6, 1e-4),     # 6: decaimiento de pesos
    (0, 1),           # 7: loss (0: MSE, 1: SmoothL1)
    (64, 512),        # 8: batch size
    (0, 1),           # 9: SmoothL1 con beta por defecto (0) o con el beta del gen 10 (1)
    (0.5, 1.5),       # 10: beta de SmoothL1
]
# Tasa de aprendizaje y decaimiento de pesos se muestrean uniformes en log10 entre sus límites. Los límites
# se acotaron tras una ejecución preliminar (Sección 8.3 de la tesis): con valores mayores la red no aprende.
GENES_LOG = (3, 6)
# Individuo de referencia: la mejor configuración de las pruebas exploratorias (3 pasos, 128 unidades, tasa 1e-3).
individuo_ref = [3, 5, 32, 0.001, 0.9, 0.999, 1e-5, 0, 256, 0, 1.0]
# Configuración de la LSTM seleccionada en una etapa previa de la búsqueda (2 pasos, 256 unidades): la usan, como
# indica la tesis, las arquitecturas de la corrección, su confirmación, la historia con 1 de cada 4 ventanas y el
# programador de la tasa de aprendizaje.
INDIVIDUO_PREVIO = [2, 5, 64, 0.0013826979149698716, 0.804601128535291, 0.9023142423392487,
                    1.0041547454981512e-05, 0, 329, 0, 0.500001]


def _ocupada(ruta):
    """(semillas, validacion) True si otro proceso vivo está entrenando esa carpeta (permite varios procesos a la vez)."""
    try:
        pid = int(open(f"{ruta}/.en_curso").read())
        os.kill(pid, 0)
        return pid != os.getpid()
    except (OSError, ValueError):
        return False


def _tomar(ruta):
    os.makedirs(ruta, exist_ok=True)
    with open(f"{ruta}/.en_curso", "w") as fh:
        fh.write(str(os.getpid()))


def _soltar(ruta):
    try:
        os.remove(f"{ruta}/.en_curso")
    except OSError:
        pass



PACIENCIA_ENT = 20
# Carpeta (train/semillas_.../<carpeta>_s<k>) con las semillas del mejor individuo del AG de cada red. En la tesis
# los mejores individuos (LSTM g09i1: generación 9, individuo 1; MLP g16i6) se reentrenaron con
# scripts/02_semillas.sh tesis. Con un AG propio y el modo semillas sin --individuo, la carpeta es "mejor".
CARPETA_MEJOR = {"lstm": "g09i1", "mlp": "g16i6"}


def _semillas_de(modelo, carpeta):
    import glob as _g
    return sorted(_g.glob(f"train/semillas_{modelo}_{ENTRADA}_{ETIQ_OBJ}{SUF_DATOS}/{carpeta}_s*/historial.csv"))


def individuo_final(modelo):
    """Configuración del modelo final (Sección 9.2.3): entre el individuo de referencia y el mejor del AG, la de
    mayor skill medio en validación al reentrenarlas con 5 semillas (modo semillas)."""
    mejor = next((c for c in (CARPETA_MEJOR[modelo], "mejor") if _semillas_de(modelo, c)), None)
    ref = _semillas_de(modelo, "referencia")
    if mejor is None or not ref:
        raise SystemExit(f"{modelo.upper()}: faltan las semillas de la referencia y del mejor del AG "
                         "(scripts/02_semillas.sh tesis)")
    media = lambda hs: float(np.mean([pd.read_csv(h).skill_val.iloc[0] for h in hs]))
    if media(ref) >= media(_semillas_de(modelo, mejor)):
        return list(individuo_ref)
    return eval(pd.read_csv(_semillas_de(modelo, mejor)[0]).individuo.iloc[0])


def crear_ga(entrada, modelo, ruta, generaciones, individuos, seleccion, iniciales, n_paralelo, paciencia_ag=None,
             pasos_h=None, etiqueta="", epocas=EPOCAS_AG):
    df, genes = datos_entrada(entrada)
    VARSigmoideLSTM.TARGET_IDX = genes          # VARSigmoideMLP hereda el atributo
    print(f"\n##### {modelo.upper()} | entrada {entrada}: df {df.shape} -> {len(genes)} genes objetivo | {ruta}")
    return AG.GA_LSTM(
        geneSegment, generaciones, individuos, seleccion,
        df,                     # la serie (se prepara en float32)
        N_TEST - VENTANA - (max(pasos_h) if pasos_h else HORIZONTE) + 1,   # ventanas de test (10 000 tiempos)
        epocas,                 # épocas máximas (con early stopping): EPOCAS_AG en el AG, EPOCAS_FINAL al reentrenar
        ruta,
        [MODELOS[modelo]],
        None,                   # límites de discretización: se calculan en train
        genes_objetivo=genes, numClases=3, multiple=4,
        paciencia=PACIENCIA_ENT,  # épocas sin mejora del skill en val
        ventana_fija=VENTANA,   # datos con ventana 20 una sola vez; el gen 0 = pasos que ve la red
        eps_cero=1e-3,          # pseudoconteo log2 (ceros exactos en genes reprimidos)
        vl_size=0.1,
        individuos_iniciales=iniciales,
        n_paralelo=n_paralelo,
        paciencia_ag=paciencia_ag, mejora_min=MEJORA_MIN,
        pasos_h=pasos_h,
        genes_log=GENES_LOG,
        etiqueta_modelo=etiqueta,
    )


if MODO == "validacion":
    # Un entrenamiento a la vez (semilla 1). Cada conjunto reemplaza df_crudo (lo usa datos_entrada) y su base
    # VARSigmoide se ajusta con su propio entrenamiento. Se reanuda: las carpetas con historial.csv se saltan.
    import gc, random
    leer.VENTANAS_VISTA = True      # ventanas sin copia: menos memoria (mismos valores)
    for conj, ruta_datos in CONJUNTOS_VAL.items():
        df_crudo = pd.read_csv(f"{ruta_datos}/IND_r1.csv", header=None)
        VARSigmoideLSTM._cache_base = {}
        ga0 = None
        for MODELO in MODELOS_SEL:
            mejor = individuo_final(MODELO)
            ruta = f"train/validacion_{MODELO}_{conj}"
            if os.path.exists(f"{ruta}/historial.csv"):
                print(f"{MODELO.upper()} en {conj}: ya entrenado, se omite")
                continue
            if _ocupada(ruta):
                print(f"{MODELO.upper()} en {conj}: lo entrena otro proceso, se omite")
                continue
            _tomar(ruta)
            print(f"{MODELO.upper()} en el conjunto {conj} ({ruta_datos}) con la configuración final {mejor}")
            random.seed(1); np.random.seed(1); torch.manual_seed(1)
            ga = crear_ga(ENTRADA, MODELO, ruta, 1, 1, 1, None, 1, epocas=EPOCAS_FINAL)
            if ga0 is None:
                ga0 = ga
            else:
                ga.compartir_datos(ga0)
            ga.evaluar([list(mejor)])
            _soltar(ruta)
        ga0 = None; gc.collect()
    print("\nlisto.")
elif MODO == "memoria":
    import gc, random, glob
    leer.VENTANAS_VISTA = True      # con ventana 80 las ventanas copiadas ocuparían ~5 GB
    leer.PASO_TRAIN = _a.recorte    # >1: prueba barata con 1 de cada n ventanas de entrenamiento
    if _a.pasos:
        PASOS_MEMORIA = tuple(int(v) for v in _a.pasos.split(","))
    raiz = f"train/memoria{SUF_DATOS}" + (f"_recorte{_a.recorte}" if _a.recorte > 1 else "") + _a.sufijo
    mejor = list(INDIVIDUO_PREVIO) if _a.config == "previa" else individuo_final("lstm")
    print(f"memoria: ventana de datos {VENTANA}; mejor individuo {mejor}; pasos {PASOS_MEMORIA} -> {raiz}")
    ARQ_MEM = {"lstm": VARSigmoideLSTM, "bilstm": VARSigmoideBiLSTM, "apilada": VARSigmoideLSTMApilada,
               "ejes": VARSigmoideLSTMEjes, "inter": VARSigmoideLSTMInter}
    MODELOS.update(ARQ_MEM)
    ga0 = None
    # MLP: el individuo de su modelo final (el mismo en todas las historias)
    ind_mlp = individuo_final("mlp") if "mlp" in _a.arqs.split(",") else None
    if _a.paralelo and _a.paralelo > 1:
        # varias historias a la vez en hilos del MISMO proceso: comparten el df, las ventanas de 80 tiempos y la base
        # VARSigmoide; solo cambia cuántos pasos de cada ventana usa la red. El generador aleatorio de torch es común a
        # los hilos, así que cada corrida no es reproducible bit a bit.
        from concurrent.futures import ThreadPoolExecutor
        trabajos = []
        for arq, pasos in [(a_, p_) for a_ in _a.arqs.split(",") for p_ in PASOS_MEMORIA]:
            ruta = f"{raiz}/{arq}_p{pasos}"
            if os.path.exists(f"{ruta}/historial.csv") or _ocupada(ruta):
                print(f"  {arq} {pasos} pasos: ya entrenado o en curso, se omite")
                continue
            _tomar(ruta)
            ga = crear_ga(ENTRADA, arq, ruta, 1, 1, 1, None, 1, epocas=EPOCAS_AG, etiqueta=f"{arq.upper()} p{pasos} ")
            if ga0 is None:
                ga0 = ga
            else:
                ga.compartir_datos(ga0)
            ind = list(ind_mlp if arq == "mlp" else mejor); ind[0] = pasos
            trabajos.append((ruta, ga, ind))
        def _una(t_):
            ruta, ga, ind = t_
            torch.manual_seed(1)
            try:
                ga.evaluar([ind])
            except Exception:
                import traceback
                print(f"{ruta}: ERROR\n{traceback.format_exc()}", flush=True)
            _soltar(ruta)
        random.seed(1); np.random.seed(1)
        print(f"{len(trabajos)} historias por entrenar, {_a.paralelo} a la vez, {torch.get_num_threads()} hilos")
        with ThreadPoolExecutor(max_workers=_a.paralelo) as ex:
            list(ex.map(_una, trabajos))
    for arq, pasos in [(a_, p_) for a_ in _a.arqs.split(",") for p_ in PASOS_MEMORIA]:
        ruta = f"{raiz}/{arq}_p{pasos}"
        if os.path.exists(f"{ruta}/historial.csv"):
            print(f"  {arq} {pasos} pasos: ya entrenado, se omite")
            continue
        if _ocupada(ruta):
            print(f"  {arq} {pasos} pasos: lo entrena otro proceso, se omite")
            continue
        _tomar(ruta)
        ind = list(ind_mlp if arq == "mlp" else mejor); ind[0] = pasos
        random.seed(1); np.random.seed(1); torch.manual_seed(1)
        ga = crear_ga(ENTRADA, arq, ruta, 1, 1, 1, None, 1, epocas=EPOCAS_AG)
        if ga0 is None:
            ga0 = ga
        else:
            ga.compartir_datos(ga0)
        ga.evaluar([ind])
        _soltar(ruta)
        if ga is not ga0:
            del ga
        gc.collect()
    print(f"\nlisto -> {raiz}.")
elif MODO == "curva":
    # Curva de aprendizaje: la configuración final de cada red se reentrena con parada temprana (semilla 1) con solo
    # los últimos N registros del tramo de entrenamiento; la normalización y la base VARSigmoide se ajustan con esos N.
    # Validación y prueba no cambian. El punto con los 80 000 registros es la semilla 1 del modo semillas.
    # Varias corridas a la vez en hilos del mismo proceso (--paralelo); con N chico ocupan poca memoria.
    import gc, random, glob
    from concurrent.futures import ThreadPoolExecutor
    leer.VENTANAS_VISTA = True
    VARSigmoideLSTM.CACHE_VARIAS = True      # una base por tamaño de datos, a la vez
    raiz = f"train/curva{SUF_DATOS}"
    inds = {}
    for m in MODELOS_SEL:
        inds[m] = individuo_final(m)
        print(f"curva: {m} configuración final {inds[m]}")
    trabajos = []
    for n in [int(v) for v in _a.registros.split(",")]:
        for m in MODELOS_SEL:
            ruta = f"{raiz}/{m}_n{n}"
            if os.path.exists(f"{ruta}/historial.csv") or _ocupada(ruta):
                print(f"  {m} {n} registros: ya entrenado o en curso, se omite")
                continue
            _tomar(ruta)
            ga = crear_ga(ENTRADA, m, ruta, 1, 1, 1, None, 1, epocas=EPOCAS_FINAL, etiqueta=f"{m.upper()} n{n} ")
            ga.n_train = n
            trabajos.append((ruta, ga, list(inds[m])))
    def _una(t_):
        ruta, ga, ind = t_
        torch.manual_seed(1)
        try:
            ga.evaluar([ind])
        except Exception:
            import traceback
            print(f"{ruta}: ERROR\n{traceback.format_exc()}", flush=True)
        _soltar(ruta)
        ga._cache_prep.clear(); gc.collect()
    random.seed(1); np.random.seed(1)
    print(f"{len(trabajos)} corridas por entrenar, {N_PARALELO} a la vez, {torch.get_num_threads()} hilos")
    with ThreadPoolExecutor(max_workers=N_PARALELO) as ex:
        list(ex.map(_una, trabajos))
    print(f"\nlisto -> {raiz}.")
elif MODO == "confirmar":
    import gc, random
    leer.VENTANAS_VISTA = True      # ventanas sin copia: menos memoria (mismos valores)
    raiz = f"train/confirmar{SUF_DATOS}"
    mejor = list(INDIVIDUO_PREVIO)
    ARQ_C = {"lstm": VARSigmoideLSTM, "bilstm": VARSigmoideBiLSTM, "apilada": VARSigmoideLSTMApilada,
             "ejes": VARSigmoideLSTMEjes, "inter": VARSigmoideLSTMInter}
    MODELOS.update(ARQ_C)
    sems = [int(v) for v in _a.semillas.split(",")]
    print(f"confirmar: {_a.arqs} | semillas {sems} | individuo {mejor} -> {raiz}")
    ga0 = None
    for sem in sems:                      # por semilla: cada par se completa antes de pasar a la siguiente
        for arq in _a.arqs.split(","):
            ruta = f"{raiz}/{arq}_s{sem}"
            if os.path.exists(f"{ruta}/historial.csv"):
                print(f"  {arq} semilla {sem}: ya entrenado, se omite")
                continue
            random.seed(sem); np.random.seed(sem); torch.manual_seed(sem)
            ga = crear_ga(ENTRADA, arq, ruta, 1, 1, 1, None, 1, epocas=EPOCAS_AG)
            if ga0 is None:
                ga0 = ga
            else:
                ga.compartir_datos(ga0)
            ga.evaluar([list(mejor)])
            if ga is not ga0:
                del ga
            gc.collect()
    print(f"\nlisto -> {raiz}.")
elif MODO == "lstm_sola":
    import gc, random
    leer.VENTANAS_VISTA = True      # ventanas sin copia: puede correr junto a otros procesos
    raiz = f"train/lstm_sola{SUF_DATOS}"
    # parada temprana con el máximo de EPOCAS_FINAL y la tasa a la mitad tras 10 épocas sin mejora (mínimo 1/32)
    from modulos import modules as tra
    tra.PLATEAU_LR = (0.5, 10, 1 / 32)
    epocas_sola = EPOCAS_FINAL
    print(f"lstm_sola: {GRILLA_SOLA} | épocas {epocas_sola}")
    ga0 = None
    for nombre, t, pasos in GRILLA_SOLA:
        clase = LSTM_SOLA[nombre]
        MODELOS[f"sola_{nombre}"] = clase
        ruta = f"{raiz}/{nombre}_h{t * 4}_p{pasos}"
        if os.path.exists(f"{ruta}/historial.csv"):
            print(f"  {nombre} h{t * 4} p{pasos}: ya entrenado, se omite")
            continue
        if _ocupada(ruta):
            print(f"  {nombre} h{t * 4} p{pasos}: lo entrena otro proceso, se omite")
            continue
        _tomar(ruta)
        ind = list(individuo_ref); ind[2] = t; ind[0] = pasos
        random.seed(1); np.random.seed(1); torch.manual_seed(1)
        ga = crear_ga(ENTRADA, f"sola_{nombre}", ruta, 1, 1, 1, None, 1, epocas=epocas_sola)
        clase.TARGET_IDX = VARSigmoideLSTM.TARGET_IDX
        if ga0 is None:
            ga0 = ga
        else:
            ga.compartir_datos(ga0)
        ga.evaluar([ind])
        _soltar(ruta)
        if ga is not ga0:
            del ga
        gc.collect()
    print(f"\nlisto -> {raiz}.")

elif MODO == "programador":
    import gc, random
    from modulos import modules as tra
    leer.VENTANAS_VISTA = True      # ventanas sin copia: menos memoria (mismos valores)
    tra.PLATEAU_LR = (0.5, 5)       # mitad de la tasa tras 5 épocas sin mejora (la parada sigue a las 20)
    sems = [int(v) for v in _a.semillas.split(",")]
    raiz = f"train/{MODO}{SUF_DATOS}"
    for MODELO in ("lstm",):              # la tesis reporta la LSTM, con la configuración de una etapa previa
        ga0 = None
        mejor = list(INDIVIDUO_PREVIO)
        print(f"{MODELO.upper()}: {MODO} {tra.PLATEAU_LR} | individuo {mejor} | semillas {sems} -> {raiz}")
        for sem in sems:
            ruta = f"{raiz}/{MODELO}_s{sem}"
            if os.path.exists(f"{ruta}/historial.csv"):
                print(f"  {MODELO} semilla {sem}: ya entrenado, se omite")
                continue
            if _ocupada(ruta):
                print(f"  {MODELO} semilla {sem}: lo entrena otro proceso, se omite")
                continue
            _tomar(ruta)
            random.seed(sem); np.random.seed(sem); torch.manual_seed(sem)
            ga = crear_ga(ENTRADA, MODELO, ruta, 1, 1, 1, None, 1, epocas=EPOCAS_FINAL)
            if ga0 is None:
                ga0 = ga
            else:
                ga.compartir_datos(ga0)
            ga.evaluar([list(mejor)])
            _soltar(ruta)
            if ga is not ga0:
                del ga
            gc.collect()
        ga0 = None; gc.collect()
    print(f"\nlisto {MODO}")
elif MODO == "semillas":
    # Cada (individuo, semilla) en su propia carpeta: se reanuda si se corta (las carpetas con historial.csv
    # se saltan). Un entrenamiento a la vez para que la semilla fije la inicialización y el orden de los lotes.
    # Todas las corridas comparten los datos preparados y la base VARSigmoide (se calculan una sola vez).
    import gc, random
    leer.VENTANAS_VISTA = True      # ventanas sin copia: menos memoria (mismos valores)
    ga0 = None
    for MODELO in MODELOS_SEL:
        ruta_ag = f"train/ag_{MODELO}_{ENTRADA}_{ETIQ_OBJ}{SUF_DATOS}/Res_regrs.txt"
        if _a.individuo is not None:
            mejor = eval(_a.individuo)
        elif not os.path.exists(ruta_ag):
            print(f"{MODELO.upper()}: no hay AG terminado en {ruta_ag}; se omite")
            continue
        else:
            with open(ruta_ag) as fh:
                mejor = eval(fh.readline().split(":")[1])
        raiz = f"train/semillas_{MODELO}_{ENTRADA}_{ETIQ_OBJ}{SUF_DATOS}"
        print(f"{MODELO.upper()}: referencia {list(individuo_ref)} | mejor del AG {mejor} | semillas {SEMILLAS} -> {raiz}")
        pares = ((("referencia", list(individuo_ref)), ("mejor", list(mejor))) if _a.individuo is None else
                 ((_a.nombre, list(eval(_a.individuo))),))     # p. ej. un mejor individuo nuevo del AG
        sems = SEMILLAS if _a.individuo is None else tuple(int(x) for x in _a.semillas.split(","))
        if _a.individuo is not None and N_PARALELO > 1:
            # varias semillas a la vez en hilos del MISMO proceso: comparten los datos preparados y la base
            # VARSigmoide. El generador aleatorio de torch es común a los hilos: cada repetición es una
            # corrida independiente, pero la semilla no la hace reproducible.
            from concurrent.futures import ThreadPoolExecutor
            nombre, ind = pares[0]
            trabajos = []
            for sem in sems:
                ruta = f"{raiz}/{nombre}_s{sem}"
                if os.path.exists(f"{ruta}/historial.csv"):
                    print(f"  {nombre} semilla {sem}: ya entrenado, se omite")
                    continue
                ga = crear_ga(ENTRADA, MODELO, ruta, 1, 1, 1, None, 1, epocas=EPOCAS_FINAL,
                              etiqueta=f"{nombre.upper()} s{sem} ")
                if ga0 is None:
                    ga0 = ga
                else:
                    ga.compartir_datos(ga0)
                trabajos.append((sem, ga))
            def _una(sem_ga):
                sem, ga = sem_ga
                torch.manual_seed(sem)
                try:
                    ga.evaluar([list(ind)])
                except Exception:
                    import traceback
                    print(f"{nombre} s{sem}: ERROR\n{traceback.format_exc()}", flush=True)
            print(f"{len(trabajos)} repeticiones por entrenar, {N_PARALELO} a la vez, {torch.get_num_threads()} hilos")
            with ThreadPoolExecutor(max_workers=N_PARALELO) as ex:
                list(ex.map(_una, trabajos))
            pares = ()
        for nombre, ind in pares:
            for sem in sems:
                ruta = f"{raiz}/{nombre}_s{sem}"
                if os.path.exists(f"{ruta}/historial.csv"):
                    print(f"  {nombre} semilla {sem}: ya entrenado, se omite")
                    continue
                if _ocupada(ruta):
                    print(f"  {nombre} semilla {sem}: lo entrena otro proceso, se omite")
                    continue
                _tomar(ruta)
                random.seed(sem); np.random.seed(sem); torch.manual_seed(sem)
                ga = crear_ga(ENTRADA, MODELO, ruta, 1, 1, 1, None, 1, epocas=EPOCAS_FINAL)
                if ga0 is None:
                    ga0 = ga
                else:
                    ga.compartir_datos(ga0)
                ga.evaluar([ind])
                _soltar(ruta)
                if ga is not ga0:
                    del ga
                gc.collect()
    print("\nlisto.")
else:
    # un AG por modelo, cada uno con su población, su carpeta y su criterio de parada (presupuesto igual:
    # comparación justa LSTM vs MLP, cada red con sus mejores hiperparámetros). Con "ambos" corren a la vez
    # en hilos y comparten el df, las ventanas preparadas y la base VARSigmoide (se calculan una sola vez).
    import threading, traceback
    gas = []
    for m in MODELOS_SEL:
        ga = crear_ga(ENTRADA, m, f"train/ag_{m}_{ENTRADA}_{ETIQ_OBJ}{SUF_DATOS}",
                      GENERACIONES_MAX,  # tope de generaciones
                      8,                 # individuos por generación
                      3,                 # mejores (de todas las generaciones) elegidos como padres
                      [list(individuo_ref)], N_PARALELO, PACIENCIA_AG,
                      etiqueta=f"{m.upper()} " if len(MODELOS_SEL) > 1 else "")
        if gas:
            ga.compartir_datos(gas[0])
        gas.append(ga)
    if len(gas) == 1:
        gas[0].runAG()
    else:
        def correr(ga):
            try:
                ga.runAG()
            except Exception:
                print(f"{ga.tag}ERROR: este AG se detuvo (el otro sigue)\n{traceback.format_exc()}", flush=True)
        hilos = [threading.Thread(target=correr, args=(ga,), daemon=True) for ga in gas]
        for h in hilos:
            h.start()
        while any(h.is_alive() for h in hilos):   # join con espera corta: Ctrl+C corta los dos
            for h in hilos:
                h.join(1)
        print("\nlisto.")
