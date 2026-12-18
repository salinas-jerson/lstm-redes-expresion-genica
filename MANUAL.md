# Manual de ejecución y replicación

Todos los comandos se corren desde la carpeta del código. Los scripts de `scripts/` envuelven a
`run_regrs.py` con los argumentos usados en la tesis; cada uno indica en su cabecera qué produce y cuánta
memoria necesita. Si un experimento se interrumpe (apagado, falta de memoria), volver a correr el mismo script lo
reanuda: lo ya registrado se omite y los entrenamientos en curso siguen desde su último punto guardado.

## 1. Requisitos

- Python 3.13 con `requirements.txt` (PyTorch en CPU). Variable `PYTHON` para usar otro intérprete:
  `PYTHON=.env/bin/python scripts/01_ag.sh lstm`.
- GNU Octave con el paquete `statistics`, solo para generar los datos (probado con Octave 10.3.0 y `statistics` 1.8.2;
  con esas versiones los conjuntos se reproducen byte a byte).
- Equipo de la tesis: AMD Ryzen 5 5500U (12 hilos) y 5.8 GB de RAM. Con esa memoria conviene correr a la vez
  como máximo dos procesos de entrenamiento con todos los datos (ver la sección 6).

## 2. Datos (`scripts/00_generar_datos.sh`)

Se generan con la extensión temporal de SysGenSIM 1.2 (`resim_densa.m`, GNU Octave). SysGenSIM y su extensión están en `sysgensim/` (licencia GPL v2; detalle de los cambios y manual original en `sysgensim/README.md` y `sysgensim/doc/`). Otra copia del simulador se indica con la variable `SYSGENSIM`:

| Conjunto | Carpeta | Mecanismo |
|---|---|---|
| A | `datos/densa20_g200_t100k` | expresión medida de toda la regulación; entrena y evalúa el modelo |
| B | `datos/prot20_g200_t100k` | misma red + proteína no medida (solo evaluación de robustez) |
| C | `datos/burst20_g200_t100k` | misma red + ráfagas transcripcionales (solo evaluación de robustez) |

Red libre de escala de 200 genes, grado medio 20, regulación cooperativa AND/OR, Hill h = 3, retardos de 0.5 a
2 u.t., ruido intrínseco y de medición (N(1, 0.02)); una serie de 100 000 registros temporales (dt 0.25), semilla 1.
Los mismos conjuntos se pueden generar desde la interfaz de SysGenSIM en Octave, pestaña «Temporal expression»
(pasos en `sysgensim/README.md`, sección «Desde la interfaz»).

**Partición y preprocesamiento (sin fuga):** entrenamiento = primeros 80 000 registros temporales, validación = 10 000
siguientes, prueba = últimos 10 000. log2 (pseudoconteo 1e-3), z-score y min-max por gen, con parámetros
calculados solo en entrenamiento; los umbrales de los tres estados de expresión (l = media de los z negativos,
h = media de los z positivos) también. Ventanas: 20 instantes de entrada × 200 genes; salida: 5 pasos × 200 genes.

## 3. Modelo

```
ŷ(t+h) = x(t)                                         persistencia
       + VAR ridge sobre los últimos L instantes       L ∈ {1, 2, 3, 5, 10} y α elegidos en validación
       + Σ w · σ(k (x_g(t−l) − c_g,m))                 sigmoides tipo Hill: 5 centros por gen, retardos 0..2, h 1.83
       + r · Red(x(t−p+1 … t))                         corrección del residuo: LSTM (o MLP en el control)
```

- La base VARSigmoide se ajusta una vez en forma cerrada con el entrenamiento y queda congelada.
- La red recibe los últimos `p` instantes estandarizados; su salida se multiplica por r (desviación del residuo de
  la base en entrenamiento) y su capa de salida arranca en cero: al iniciar, el modelo es VARSigmoide.
- Se conserva la época con mejor skill en validación; la prueba no interviene en ninguna selección.
- Métrica principal: skill = 1 − MSE_modelo / MSE_persistencia, promedio sobre genes y horizontes.

## 4. Orden de ejecución

Cada script corresponde a un experimento de la tesis; la última columna indica dónde se reporta.

| Paso | Script | Modo de `run_regrs.py` | Resultado en `train/` | Sección de la tesis |
|---|---|---|---|---|
| 1 | `01_ag.sh lstm` y `01_ag.sh mlp` | `ag` | `ag_<red>_todos_todos200_densa20/` | 9.2.1 Evolución del algoritmo genético |
| 2 | `02_semillas.sh tesis` | `semillas` | `semillas_<red>_.../<nombre>_s1..s5/` | 9.2.2 Análisis estadístico; 9.2.3 Modelo final |
| 3 | `03_validacion_BC.sh ambos` | `validacion` | `validacion_<red>_<B\|C>/` | 9.4 Robustez ante mecanismos no observados |
| 4 | `04_memoria.sh` | `memoria` | `memoria_densa20_g09i1/`, `memoria_densa20_recorte4/` | 9.5 Longitud de la historia |
| 5 | `05_arquitecturas.sh` | `memoria`, `confirmar` | `memoria_densa20_recorte4/`, `confirmar_densa20/` | 9.5 Arquitecturas de la corrección LSTM |
| 6 | `06_curva.sh` | `curva` | `curva_densa20/{lstm,mlp}_n<N>/` | 9.5 Cantidad de datos de entrenamiento |
| 7 | `07_lstm_sola.sh` | `lstm_sola` | `lstm_sola_densa20/` | 9.5 LSTM sin la base |
| 8 | `08_programador.sh` | `programador` | `programador_densa20/lstm_s1, lstm_s2` | 9.2.3 prueba complementaria |

Los pasos 3, 4 y 6 usan la configuración final de cada red (la de mayor skill medio en validación entre la
referencia y el mejor del AG), así que van después del paso 2. Los pasos 4 (con 1 de cada 4 ventanas), 5 y 8 usan,
como indica la tesis, la configuración de LSTM de una etapa previa de la búsqueda (`INDIVIDUO_PREVIO` en
`run_regrs.py`: 2 pasos y 256 unidades ocultas).

**Configuraciones de la tesis.** Para reentrenar los modelos de la tesis sin repetir el AG (el AG con varios
individuos a la vez no es reproducible bit a bit, así que otra corrida puede encontrar otro mejor individuo):

```
scripts/02_semillas.sh tesis
```

| Configuración | Vector (genes 0 a 10, orden de la sección 5) |
|---|---|
| Referencia (ambas redes) | `[3, 5, 32, 0.001, 0.9, 0.999, 1e-05, 0, 256, 0, 1.0]` |
| LSTM, mejor del AG (g09i1: generación 9, individuo 1) | `[3, 5, 48, 0.0007541, 0.8438524589439403, 0.9276, 1.616e-05, 0, 157, 0, 0.500001]` |
| MLP, mejor del AG (g16i6: generación 16, individuo 6) | `[6, 5, 61, 0.0005488899592229376, 0.8471641077416868, 0.9691084426287511, 1.830073859990557e-05, 1, 471, 1, 0.9739778658122881]` |

Lectura de g09i1: 3 pasos de historia, horizonte 5, 48 × 4 = 192 unidades ocultas, tasa de aprendizaje
7.541e-4, β1 0.844, β2 0.928, decaimiento de pesos 1.616e-5, pérdida MSE, lote 157 (los genes 9 y 10 no se usan con MSE).
Comandos equivalentes a `02_semillas.sh tesis` (además, la referencia con `--nombre referencia`):

```
python run_regrs.py --modo semillas --modelo lstm --paralelo 2 --nombre g09i1 --semillas 1,2,3,4,5 \
    --individuo "[3, 5, 48, 0.0007541, 0.8438524589439403, 0.9276, 1.616e-05, 0, 157, 0, 0.500001]"
python run_regrs.py --modo semillas --modelo mlp --paralelo 3 --nombre g16i6 --semillas 1,2,3,4,5 \
    --individuo "[6, 5, 61, 0.0005488899592229376, 0.8471641077416868, 0.9691084426287511, 1.830073859990557e-05, 1, 471, 1, 0.9739778658122881]"
```

El modelo final de cada red es, entre la referencia y su mejor del AG, la configuración con mayor skill medio en
validación sobre las 5 semillas (`individuo_final` en `run_regrs.py`). Las carpetas de las semillas del mejor
individuo se indican en `CARPETA_MEJOR` (`run_regrs.py`). Si se usa el modo
`semillas` sin `--individuo` (mejor del AG propio), la carpeta es `mejor`.

## 5. Algoritmo genético

Cromosoma (`run_regrs.py:geneSegment`):

| Gen | Hiperparámetro | Rango |
|---|---|---|
| 0 | pasos de historia que ve la red | 2–20 |
| 1 | horizonte (fijo) | 5 |
| 2 | unidades ocultas / 4 | 8–64 (32–256 unidades) |
| 3 | tasa de aprendizaje (Adam) | 1e-4 – 1.5e-3 (log-uniforme) |
| 4, 5 | β1, β2 de Adam | 0.8–0.99, 0.9–0.9999 |
| 6 | decaimiento de pesos | 1e-6 – 1e-4 (log-uniforme) |
| 7 | pérdida | MSE / Smooth L1 |
| 8 | tamaño de lote | 64–512 |
| 9, 10 | β propio de Smooth L1 (sí/no, valor) | 0.5–1.5 |

- Aptitud: skill medio en validación. 8 individuos por generación; la primera incluye el individuo de referencia
  (3 pasos, 128 unidades, tasa 1e-3, lote 256, MSE).
- Padres: los 3 mejores de todas las generaciones (elitismo). Hijos por cruce multipunto, mezcla de valores,
  mutación del 25 al 100 % de los genes o individuo nuevo; no se repite un individuo ya evaluado.
- Cada individuo: máximo 300 épocas, parada tras 20 sin mejora en validación.
- Parada: 8 generaciones seguidas sin mejorar el mejor skill en al menos 0.0005, o 100 generaciones.
- Reentrenamiento de las configuraciones seleccionadas: semillas 1 a 5, máximo 1500 épocas, la misma parada.

## 6. Recursos y ejecución en paralelo

| Proceso | Memoria aproximada |
|---|---|
| AG con 1 / 2 / 3 individuos a la vez | ~1.3 / ~2.3 / ~3.4 GB en el pico de cada generación |
| Semillas, validación, programador (1 entrenamiento) | ~1 GB (hasta 1.7 GB al ajustar la base en B y C) |
| Memoria (ventana de 80 instantes), 2 historias a la vez | ~1–1.8 GB |
| Curva de aprendizaje, 3 tamaños a la vez | ~0.5–1.6 GB según el tamaño |

- Los individuos o corridas «a la vez» son hilos de un mismo proceso: comparten los datos y la base VARSigmoide.
  Procesos distintos no comparten memoria.
- Con varios hilos en el mismo proceso, el generador aleatorio de PyTorch es común: los resultados no son
  reproducibles bit a bit. El modo `semillas` sin `--paralelo` entrena de a una y es reproducible; en la tesis,
  las semillas de la configuración final de la LSTM (g09i1) se entrenaron de a dos (`--paralelo 2`).
- Los scripts dan prioridad baja (`nice 10`) y marcan el proceso para que, si falta memoria, el sistema lo
  termine a él antes que a otros programas; al volver a correrlo se reanuda.
- Hilos de cálculo: argumento de cada script (`OMP_NUM_THREADS`).

## 7. Archivos de cada corrida

| Archivo | Contenido |
|---|---|
| `historial.csv` | una fila por individuo: hiperparámetros, skill y R² en validación y prueba (global y por horizonte), skill antes de entrenar, exactitud y F1 de los estados, mejor época, minutos |
| `referencias.json` | persistencia + VAR y VARSigmoide sin red, con los mismos datos |
| `Res_regrs.txt` | (AG) ranking de los individuos; la primera línea es el mejor |
| `checkpoints/` | pesos de la mejor época |
| `V_<n>_g<gen>_i<ind>_.../` | registro de TensorBoard (`tensorboard --logdir <carpeta>`) |
| `en_curso/` | punto de reanudación de los entrenamientos interrumpidos |

## 8. Evaluación de los modelos finales

Sin reentrenar, a partir del checkpoint de la mejor época de cada modelo final:

```
python evaluar_modelo_final.py --modelo lstm --ckpt <checkpoint.pth> --pasos 3 --json estados_lstm.json \
    --perdidas perdidas_lstm.npz --png serie_predicha.png
                                          # estados de expresión, pérdida por ventana de prueba, interacciones AND
                                          # y figura de la serie real frente a la predicha
python evaluar_rollout.py --modelo lstm --ckpt <checkpoint.pth> --pasos 3 --json rollout_lstm.json
                                          # predicción a largo plazo por alimentación recursiva
```

Pruebas usadas en la tesis sobre estos resultados:

- AG frente a la referencia: diferencia pareada por semilla del skill en prueba (`historial.csv` de cada semilla),
  con intervalo de confianza t al 95 %.
- LSTM frente a MLP y frente a VARSigmoide: prueba de Diebold-Mariano sobre la pérdida por ventana de prueba
  (`--perdidas`), con la corrección de Harvey-Leybourne-Newbold y varianza de Newey-West.
