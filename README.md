# Modelado de redes de expresión génica con LSTM

Código de la parte experimental de la tesis «Modelado de redes de expresión genética usando la red recurrente
LSTM» (Escuela Profesional de Ingeniería Informática y de Sistemas, UNSAAC).

El modelo predice la expresión de los 200 genes de una red de regulación simulada en los 5 pasos siguientes.
Combina una base cerrada con estructura biológica (VARSigmoide: autorregresivo vectorial más funciones sigmoides
tipo Hill) con una red LSTM que corrige su residuo. Los hiperparámetros de la LSTM se eligen con un algoritmo
genético (AG). Como control sin recurrencia se usa la misma corrección con un perceptrón multicapa (MLP).

## Contenido

| Carpeta / archivo | Qué contiene |
|---|---|
| `run_regrs.py` | Punto de entrada de todos los experimentos (`--modo ag`, `semillas`, `validacion`, `memoria`, `curva`, ...). |
| `modulos/` | Preparación de datos sin fuga (`preparaDatos.py`), AG (`geneticA.py`), entrenamiento y métricas (`modules.py`), base lineal y sigmoides (`lineal.py`). |
| `arquitecturas/` | Modelos: `varsigmoide.py` (VARSigmoide + LSTM y VARSigmoide + MLP), `variantes.py` (otras correcciones recurrentes), `lstm_sola.py` (LSTM sin la base). |
| `evaluar_modelo_final.py`, `evaluar_rollout.py` | Evaluación en prueba de un modelo guardado: estados de expresión, pérdida por ventana (Diebold-Mariano) y predicción recursiva. |
| `scripts/` | Un script por experimento de la tesis, en el orden de ejecución, con la sección donde se reporta y su consumo de memoria. |
| `sysgensim/` | SysGenSIM 1.2 (Pinna et al., 2011; GPL v2 o posterior) con su manual, cambios mínimos para GNU Octave y la extensión temporal que genera los datos simulados (ver `sysgensim/README.md`). |
| `MANUAL.md` | Manual de ejecución y replicación. |

Los datos simulados (`datos/`) y los resultados (`train/`) no se incluyen: se regeneran con los scripts. Los datos
se generan con la extensión temporal de SysGenSIM 1.2 incluida en `sysgensim/` (GNU Octave).

## Inicio rápido

```bash
python3 -m venv .env && source .env/bin/activate
pip install -r requirements.txt
scripts/00_generar_datos.sh                                  # conjuntos A, B y C (GNU Octave)
scripts/01_ag.sh lstm                                        # AG de la LSTM (y: scripts/01_ag.sh mlp)
scripts/02_semillas.sh tesis                                 # configuraciones de la tesis, semillas 1 a 5
scripts/03_validacion_BC.sh ambos                            # luego 04 a 07 (ver MANUAL.md)
```

El detalle de cada paso, los experimentos complementarios y los recursos necesarios están en `MANUAL.md`.
