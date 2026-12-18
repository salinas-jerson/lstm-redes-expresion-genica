"""
VAR ridge (lineal multivariado) y sigmoides tipo Hill en forma cerrada: base VARSigmoide de VARSigmoideLSTM.

Entrada : nivel actual de TODOS los genes + incrementos de los L-1 pasos previos respecto al último valor.
Salida  : incremento de cada gen objetivo en cada horizonte respecto a su último valor (N, H*G), en un solo
          ajuste multi-salida (equivale a una regresión ridge independiente por salida con el mismo alpha).
"""
import numpy as np

from modulos.modules import _detalle_persistencia

ALPHAS = np.logspace(-4, 3, 15)
REZAGOS = (1, 2, 3, 5, 10, 20, 45)


def feats_var(x, L):
    """x: (N, ventana, genes) -> (N, genes * L). (orden: nivel actual, luego incrementos de los pasos previos)."""
    nivel = x[:, -1, :]
    if L == 1:
        return nivel
    inc = (x[:, -L:-1, :] - x[:, -1:, :]).reshape(len(x), -1)
    return np.hstack([nivel, inc])


def delta_obj(x, y, genes):
    return (y - x[:, -1, genes][:, None, :]).reshape(len(x), -1)


def ridge_svd(Xtr, Ytr):
    """Devuelve una función alpha -> (W, b) con una sola descomposición (X y Y centrados).
    N <= F: SVD de X.  N > F: autovalores de X'X (mismo resultado, memoria O(F^2) en vez de O(N*F))."""
    mx, my = Xtr.mean(0), Ytr.mean(0)
    Xc = Xtr - mx
    if Xc.shape[0] <= Xc.shape[1]:
        U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
        UtY = U.T @ (Ytr - my)
        def ajustar(alpha):
            W = Vt.T @ ((s / (s ** 2 + alpha))[:, None] * UtY)
            return W, my - mx @ W
        return ajustar
    e, V = np.linalg.eigh(Xc.T @ Xc)
    VtC = V.T @ (Xc.T @ (Ytr - my))
    del Xc
    def ajustar(alpha):
        W = V @ (VtC / (np.maximum(e, 0.0) + alpha)[:, None])
        return W, my - mx @ W
    return ajustar


def evaluar_delta(pred_delta, x, y, genes):
    H, G = y.shape[1], len(genes)
    base = x[:, -1, genes]
    pred = base[:, None, :] + pred_delta.reshape(len(x), H, G)
    return _detalle_persistencia(pred, y, base)


def ajustar_var(xtr, ytr, xvl, yvl, genes, rezagos=REZAGOS, alphas=ALPHAS):
    """Ajusta en train y elige (L, alpha) por skill medio vs persistencia en val."""
    genes = list(genes)
    rezagos = [L for L in rezagos if L <= xtr.shape[1]]
    mejor = None
    for L in rezagos:
        aj = ridge_svd(feats_var(xtr, L), delta_obj(xtr, ytr, genes))
        Fvl = feats_var(xvl, L)
        for a in alphas:
            W, b = aj(a)
            sk = evaluar_delta(Fvl @ W + b, xvl, yvl, genes)["skill_medio"]
            if mejor is None or sk > mejor["skill_val"]:
                mejor = {"skill_val": sk, "L": L, "alpha": float(a), "W": W, "b": b}
    return mejor


# ----------------------------------------------------------------- base no lineal tipo Hill
LAGS_SIG = list(range(0, 8))     # retardos del generador: 2-8 muestras; con horizonte directo -> 0..7


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def pendiente_hill(params_train, h=3.0):
    """Pendiente de una Hill de coeficiente h llevada a la escala del modelo:
    x = (z - zmin)/rango, z = (log2 G - mu)/sd  ->  d lnG / dx = ln2 * sd * rango."""
    rango = np.where(params_train["z_max"] - params_train["z_min"] < 1e-8, 1.0,
                     params_train["z_max"] - params_train["z_min"])
    return h * np.log(2) * params_train["sd"] * rango


def centros_cuantiles(xtr, q=(0.25, 0.5, 0.75)):
    return np.stack([np.quantile(xtr[:, -1, j], q) for j in range(xtr.shape[2])])   # (n, C)


def feats_sigmoides(x, centros, pend, lags=LAGS_SIG):
    """x: (N, ventana, n) -> (N, n * C * len(lags)); orden: gen, centro, lag."""
    xs = x[:, [-1 - l for l in lags], :]                                   # (N, nl, n)
    z = np.asarray(pend).reshape(1, 1, -1, 1) * (xs[..., None] - centros[None, None])  # (N, nl, n, C)
    return sig(z).transpose(0, 2, 3, 1).reshape(len(x), -1)


def ajustar_residuo_ridge_bloques(ffeat, xtr, R, xvl, pred_var_vl, yvl, genes, alphas=np.logspace(-1, 5, 19),
                                  bloque=5000):
    """Ridge sobre el residuo del VAR con features estandarizadas y alpha elegido por skill en val, sin
    materializar la matriz de features de train: acumula X'X y X'R por bloques (para series largas y muchos
    genes). ffeat: x (n, ventana, genes) -> features (n, F). Devuelve pesos en escala ORIGINAL."""
    N = len(xtr)
    s = SS = SR = None
    for i in range(0, N, bloque):
        f = ffeat(xtr[i:i + bloque]).astype(np.float64)
        r = R[i:i + bloque].astype(np.float64)
        if s is None:
            s, SS, SR = np.zeros(f.shape[1]), np.zeros((f.shape[1],) * 2), np.zeros((f.shape[1], R.shape[1]))
        s += f.sum(0); SS += f.T @ f; SR += f.T @ r
    mu, mr = s / N, R.astype(np.float64).mean(0)
    Cxx = SS - N * np.outer(mu, mu); Cxr = SR - N * np.outer(mu, mr)
    del SS, SR
    D = 1.0 / (np.sqrt(np.maximum(np.diag(Cxx) / N, 0.0)) + 1e-9)
    e, V = np.linalg.eigh(Cxx * D[:, None] * D[None, :])
    VtC = V.T @ (Cxr * D[:, None])
    Fv = np.vstack([ffeat(xvl[i:i + bloque]) for i in range(0, len(xvl), bloque)])
    def pesos(a):
        W = (V @ (VtC / (np.maximum(e, 0.0) + a)[:, None])) * D[:, None]
        return W, mr - mu @ W
    def sk(a):
        W, b = pesos(a); return evaluar_delta(pred_var_vl + Fv @ W + b, xvl, yvl, genes)["skill_medio"]
    a = max(alphas, key=sk)
    W, b = pesos(a)
    sk_a = sk(a)
    sk_0 = evaluar_delta(pred_var_vl, xvl, yvl, genes)["skill_medio"]
    if sk_a <= sk_0:   # las features no mejoran a la base en val: se anulan (nunca peor que la base)
        return {"alpha": float("inf"), "W": np.zeros_like(W), "b": np.zeros_like(b), "skill_val": sk_0}
    return {"alpha": float(a), "W": W, "b": b, "skill_val": sk_a}
