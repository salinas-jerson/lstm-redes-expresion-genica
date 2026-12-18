from modulos.librerias import *

# Partición temporal: los últimos registros para prueba (ts_tamano ventanas), antes vl_size para validación
def train_val_test_split(dataframe, ventana, output, vl_size, ts_tamano):
    N = len(dataframe)        # Obtener el número total de datos
    Nval = int(vl_size*N)     # Número de datos de validación
    Ntst = ts_tamano+ventana+output-1 # Número de datos de prueba
    Ntrain = N - Ntst -Nval       # Número de datos de entrenamiento
    # Realizar partición
    train = dataframe[0:Ntrain]
    val = dataframe[Ntrain:Ntrain+Nval]
    test = dataframe[Ntrain+Nval:]       # Número de datos de prueba
    return train, val, test

# True: las ventanas son vistas de la serie (sin copia; no modificarlas en el lugar). Lo activa run_regrs.py en
# los modos de reentrenamiento (semillas, validacion, memoria, curva, ...); el AG usa ventanas copiadas (False).
VENTANAS_VISTA = False
# >1: solo una de cada PASO_TRAIN ventanas de entrenamiento (recorte para pruebas baratas; val y test completos).
PASO_TRAIN = 1


def crear_dataset_supervisado(array, input_length, output_length, genes_objetivo, pasos_h=None, dtype=None):
    """Ventanas supervisadas: X (n, input_length, genes), Y (n, output_length o len(pasos_h), objetivo).
    pasos_h: lista opcional de pasos futuros (1..output_length) a guardar en Y; None = todos.
    dtype: tipo de salida (p. ej. np.float32); se convierte ANTES de armar las ventanas, sin copia
    intermedia en float64 (con 80 000 ventanas x 20 pasos x 200 genes evita ~2.5 GB de pico)."""
    from numpy.lib.stride_tricks import sliding_window_view
    array = np.asarray(array) if dtype is None else np.asarray(array, dtype=dtype)
    n = array.shape[0] - input_length - output_length + 1
    if VENTANAS_VISTA:   # vistas de la serie sin copiar (mismos valores; ~20 veces menos memoria)
        X = sliding_window_view(np.ascontiguousarray(array), input_length, axis=0, writeable=True)[:n].transpose(0, 2, 1)
        obj = np.ascontiguousarray(array[:, genes_objetivo])
        Yfull = sliding_window_view(obj[input_length:], output_length, axis=0, writeable=True)[:n].transpose(0, 2, 1)
        return X, (Yfull if pasos_h is None else np.ascontiguousarray(Yfull[:, np.asarray(pasos_h) - 1, :]))
    X = np.ascontiguousarray(sliding_window_view(array, input_length, axis=0)[:n].transpose(0, 2, 1))
    obj = array[:, genes_objetivo]
    Yfull = sliding_window_view(obj[input_length:], output_length, axis=0)[:n].transpose(0, 2, 1)   # (n, H, G)
    Y = np.ascontiguousarray(Yfull if pasos_h is None else Yfull[:, np.asarray(pasos_h) - 1, :])
    return X, Y


def discretize_outputs(outputs, limitesClass): # modulo para discretizar las expresiones genicas a -1,0 y 1
    discretized = torch.zeros_like(outputs)
    for i, (l, h) in enumerate(limitesClass):
        discretized[:, :, i][outputs[:, :, i] < l] = -1
        discretized[:, :, i][outputs[:, :, i] > h] = 1
    return discretized

def preparar_datos(df, ventana, horizonte, ts_tamano, genes_objetivo, vl_size, eps_cero, dtype, pasos_h=None,
                   n_train=None, eps_std=1e-8):
    """
    Parte la serie por tiempo en train / val / test y arma las ventanas supervisadas.
    log2 + z-score + min-max a [0, 1] ajustados SOLO en train, y umbrales de los tres estados en z de train.
    pasos_h: pasos futuros a guardar en y (p. ej. [1, 5, 10, 20, 40]); None = 1..horizonte.
    n_train: (curva de aprendizaje) solo los últimos n_train registros de entrenamiento; val y test sin cambios.
    """
    corte = train_val_test_split(df, ventana, horizonte, vl_size, ts_tamano)
    if n_train:
        corte = (corte[0].iloc[-n_train:], corte[1], corte[2])

    def _log2(a):
        v = a.astype(np.float64)
        return np.log2(np.where(v == 0, eps_cero, np.maximum(v, eps_cero)))

    log_tr = _log2(corte[0].values)
    mu = log_tr.mean(axis=0)
    sd = np.where(log_tr.std(axis=0) < eps_std, 1.0, log_tr.std(axis=0))
    z_tr = (log_tr - mu) / sd
    z_min, z_max = z_tr.min(axis=0), z_tr.max(axis=0)
    rango_z = np.where((z_max - z_min) < eps_std, 1.0, (z_max - z_min))

    def _escalar(a):
        return ((_log2(a) - mu) / sd - z_min) / rango_z

    umbrales = []
    for g in range(z_tr.shape[1]):
        col = z_tr[:, g]
        l_z = float(col[col < 0].mean()) if np.any(col < 0) else -np.inf
        h_z = float(col[col > 0].mean()) if np.any(col > 0) else np.inf
        def _u(v, fb):
            if not np.isfinite(v):
                return fb
            return float((v - z_min[g]) / rango_z[g])
        umbrales.append((_u(l_z, 0.0), _u(h_z, 1.0)))

    datasets = []
    for k in range(3):
        xw, yw = crear_dataset_supervisado(_escalar(corte[k].values), ventana, horizonte, genes_objetivo, pasos_h, dtype)
        if k == 0 and PASO_TRAIN > 1:
            xw, yw = xw[::PASO_TRAIN], yw[::PASO_TRAIN]
        datasets.append((xw, yw))
    return {"datasets": datasets, "limites_objetivo": [umbrales[g] for g in genes_objetivo],
            "params_train": {"mu": mu, "sd": sd, "z_min": z_min, "z_max": z_max}}
