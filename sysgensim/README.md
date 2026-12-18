# Extensión de SysGenSIM 1.2 usada en la tesis

Base: SysGenSIM 1.2 (CRS4, GPL v2 o posterior; Pinna et al., 2011; http://sysgensim.sourceforge.net/). Esta carpeta
contiene el simulador completo, tal como lo distribuyen sus autores, más lo que se agregó para la tesis. En la
historia del repositorio, el primer commit trae SysGenSIM 1.2 original sin cambios, y el siguiente, todo lo
agregado o modificado, de modo que el diff muestra exactamente qué se cambió.

| Archivo | Origen |
|---|---|
| `doc/sysgensim_manual.pdf`, `doc/AUTHORS`, `doc/Changelog`, `doc/TODO`, `doc/README_original` | Documentación de SysGenSIM 1.2 sin cambios (`README_original` es el `README` de la distribución). |
| `doc/COPYING` | Licencia GNU GPL v2 de SysGenSIM, que se aplica a toda esta carpeta (extensión incluida). |
| `*.m` de esta carpeta, salvo los tres de la extensión | Originales de SysGenSIM 1.2; 5 llevan cambios mínimos para GNU Octave (sección «Compatibilidad con GNU Octave»), y `sysgensim_gui.m`, además, la pestaña «Temporal expression» (sección «Desde la interfaz»). |
| `resim_densa.m`, `logica_cooperativa.m`, `temporal_expression_logic.m`, `entradas/` | Extensión desarrollada para la tesis. |

Entorno probado: GNU Octave 10.3.0 con el paquete `statistics` 1.8.2.

## Archivos de la extensión

| Archivo | Qué hace |
|---|---|
| `resim_densa.m` | Genera un conjunto de datos: red libre de escala, lógica AND/OR, umbrales K calibrados con dos simulaciones piloto (K ≈ mediana de la expresión del regulador), capa de proteína opcional, ráfagas opcionales, ruido de medición, y escribe los archivos de salida. |
| `logica_cooperativa.m` | Asigna a cada gen su arquitectura cis-reguladora: módulos activadores de 1 a 3 entradas, combinados por AND (complejo cooperativo) u OR; represores como compuerta AND NOT o como módulos represores; expresión basal α y máxima κ por gen. |
| `temporal_expression_logic.m` | Integración temporal de la expresión (Langevin químico con Euler-Maruyama, retardos por arista, entradas de Ornstein-Uhlenbeck), con (1) regulación cooperativa AND/OR por módulos en lugar del producto de factores de Hill independientes, (2) capa de proteína opcional no medida (`p.prot_delta`) y (3) ráfagas transcripcionales opcionales (`p.burst_kon`, `p.burst_koff`: promotor ON/OFF telegráfico no medido). |
| `entradas/p_candA.mat` | Parámetros base obtenidos con SysGenSIM 1.2 (configuración «candA», 100 genes). `resim_densa.m` toma de aquí las distribuciones de los parámetros de nodo (V, λ, variabilidad biológica, fracciones de Z) y del ruido de medición; con 200 genes los valores de cada gen se sortean de nuevo. |

Funciones originales de SysGenSIM que usa la extensión: `random_in_power_out_network` (red: grado de entrada
aleatorio, grado de salida en ley de potencia) con `find_gamma` y `power_law_distribution`; `sign_assignment`
(activador o represor); y `generate_parameters` con `truncated_randn` (ruido de medición).

## Compatibilidad con GNU Octave

SysGenSIM 1.2 está escrito para MATLAB. Para ejecutar en GNU Octave la interfaz y la simulación con las que se
obtuvo `entradas/p_candA.mat` se modificaron 5 archivos originales, cada uno marcado con «Modificado para la tesis».
El código original se conserva para MATLAB y se agrega solo la rama para Octave (`exist('OCTAVE_VERSION', 'builtin')`);
el modelo y los cálculos no cambian:

| Archivo | Cambio |
|---|---|
| `intersect_wr.m`, `ismember_wr.m` | En Octave se llama a la función sin la opción `'legacy'` ni `verLessThan('matlab', ...)`, que no existen allí. |
| `eq_simplified_model.m` | `^` por `.^` en los factores de Hill: Octave no eleva matrices con `^` cuando `ode45` evalúa varios estados a la vez. Mismo resultado para escalares. |
| `network_condensation.m` | `graphisdag`, `graphconncomp` y `graphtopoorder` (Bioinformatics Toolbox de MATLAB) se sustituyen en Octave por componentes fuertemente conexas con `dmperm` y orden topológico de Kahn (subfunciones al final del archivo). |
| `sysgensim_gui.m` | Generador aleatorio con `rand('state')`/`randn('state')` en lugar de `RandStream`, y unidades `'pixels'` en la interfaz. Además (no es de compatibilidad) la pestaña «Temporal expression» de la extensión. |

Se probaron en Octave, desde la interfaz, los siete tipos de red generados, la genética de sistemas y las
perturbaciones experimentales (KO, KD, OE y mixtas). Tres opciones de la interfaz siguen sin funcionar en Octave,
porque usan funciones de MATLAB que no se adaptaron (no se usaron en la tesis): la salida «Topological Properties»
(`graphconncomp`, `graphallshortestpaths`), las figuras de salida (`legend(..., 'Location', 'NE')`) y cargar una red
o un mapa genético propios (`textscan` de Octave lee una fila vacía al final del archivo).

Con la interfaz de SysGenSIM en Octave se obtuvo `entradas/p_candA.mat`, que se incluye ya generado: la interfaz
inicializa el generador aleatorio con el reloj, como el original, así que una nueva ejecución da otros valores.

## Modelo de cada gen i

```
dG_i/dt = V_i · F_i(θ) − λ_i G_i + ruido intrínseco          (ARNm; se mide con ruido multiplicativo N(1, mn_sd))
dP_i/dt = δ_i (G_i − P_i) + ruido                             (proteína, NO medida; opcional)
B_i ∈ {0,1}: OFF→ON con tasa kon_i·F_i, ON→OFF con koff_i     (promotor, NO medido; opcional)
   con ráfagas la síntesis es V_i·s_i·B_i, s_i = (kon_i + koff_i)/kon_i, en lugar de V_i·F_i
θ_e     = R_j^h / (R_j^h + K_e^h),  R_j = P_j (o G_j sin proteína) con el retardo τ_e de la arista
F_i     = (α_i + (κ_i − α_i)·A_i) · Π_rep (1 − ρ_m q_m)
A_i     = 1 − Π_act (1 − q_m)              (potenciadores combinados por OR)
q_m     = Π θ (AND)  |  1 − Π (1 − θ) (OR),  × Π_compuertas (1 − θ_r)
```

## Conjuntos de la tesis

Los tres comparten la red (semilla 1): 200 genes, grado medio 20 (~10 reguladores por gen), lógica AND/OR
(p_and 0.8, p_gate 0.5, módulos de 2-3 entradas), Hill h = 3, retardos 0.5-2 u.t., ruido de medición 0.02,
una serie de 100 000 registros temporales (dt 0.25). Las tasas de la proteína y del promotor se sortean después de la red,
la lógica y el ruido de K, por lo que la red es la misma en los tres.

Desde la raíz del repositorio, con `scripts/00_generar_datos.sh` (equivale a los comandos siguientes; requiere GNU Octave con el paquete `statistics`):

```
# A: expresión medida de toda la regulación
octave --no-gui --eval "pkg load statistics; addpath('sysgensim'); resim_densa(1, 0.02, 100000, 'datos/densa20_g200_t100k', 1, 20, [], [], 200)"
# B: + proteína no medida, δ ~ U(0.05, 0.3)
octave --no-gui --eval "pkg load statistics; addpath('sysgensim'); resim_densa(1, 0.02, 100000, 'datos/prot20_g200_t100k', 1, 20, [], [], 200, [0.05 0.3])"
# C: + ráfagas transcripcionales, kon ~ U-log(1, 4) (modulada por F_i), koff ~ U-log(0.5, 2)
octave --no-gui --eval "pkg load statistics; addpath('sysgensim'); resim_densa(1, 0.02, 100000, 'datos/burst20_g200_t100k', 1, 20, [], [], 200, [], [1 4 0.5 2])"
```

Con Octave 10.3.0 y `statistics` 1.8.2, estos comandos reproducen byte a byte los tres conjuntos usados en la
tesis (comprobado con `cmp` sobre todos los archivos CSV, incluidos `PROT_r1.csv` y `PROM_r1.csv`). `p.mat` solo
difiere en la cabecera, que lleva la fecha de creación: su contenido es idéntico. La longitud
de la serie forma parte del resultado: una serie más corta con la misma semilla no coincide con el inicio de la
de 100 000 registros temporales.

### Desde la interfaz

`sysgensim_gui.m` tiene una pestaña más, «Temporal expression», que llama a `resim_densa.m` con los valores de
la interfaz. Desde la raíz del repositorio:

```
octave --eval "pkg load statistics; addpath('sysgensim'); sysgensim_gui"
```

1. *Gene network*: Scale-Free, 200 genes, grado medio 20. *Model parameters*: Cooperativity Constant 3 y
   Expression Measurement Noise Gaussian con desviación 0.02.
2. *Temporal expression*: marcar «Generate temporal expression». Los demás campos traen los valores de la tesis
   (100 000 registros temporales, semilla 1, parámetros temporales de `entradas/p_candA.mat`). Para B, marcar
   además «Unmeasured protein» y cambiar la carpeta a `datos/prot20_g200_t100k`; para C, «Transcriptional
   bursts» y `datos/burst20_g200_t100k`.
3. *Run!*

Así se obtienen los mismos archivos, byte a byte, que con los comandos anteriores (comprobado con `cmp` en A, B y
C). La pestaña usa solo la red, la cooperatividad, el ruido de medición y el número de réplicas; el resto de la
configuración de SysGenSIM se toma de `entradas/p_candA.mat`, y la lógica AND/OR y la calibración de K no se
configuran en la interfaz.

Archivos de salida: `IND_r1.csv` (expresión medida, 100 000 registros temporales × 200 genes), `edges.csv`
(origen, destino, signo, K efectiva, h, retardo), `edges_logica.csv`, `modulos.csv`, `genes_logica.csv`, `p.mat`;
en B además `PROT_r1.csv` y `prot_delta.csv`; en C, `PROM_r1.csv` (estado del promotor) y `burst.csv`.
Las series de proteína y de promotor no se usan para entrenar: son las variables no observadas.

## Notas

- Con kon·F alto (hasta ~12), la probabilidad de conmutar del promotor en un subpaso (dt 0.05) llega a ~0.45; se
  usa la probabilidad exacta 1 − exp(−tasa·dt), pero se pierden las dobles conmutaciones dentro de un subpaso.
- Prueba de 3000 tiempos del conjunto C: promotor ON el 43 % del tiempo, ráfagas de ~1.4 u.t., 7.5-9 % de ceros
  exactos.
