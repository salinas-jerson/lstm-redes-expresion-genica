# Evalúa en el conjunto de prueba un modelo guardado por el AG (VARSigmoide + LSTM o + MLP) sin reentrenar:
# reconstruye el modelo desde su checkpoint (la base VAR + sigmoides está en el state_dict) y prepara las ventanas
# igual que run_regrs.py. Calcula estados de expresión (matriz de confusión, exactitud, Precisión/Recall/F1 por
# clase) de la persistencia, de VARSigmoide y del modelo, y la figura de serie real vs predicha.
#   .env/bin/python evaluar_modelo_final.py --modelo lstm --ckpt <checkpoint.pth> --pasos 9 \
#       [--datos datos/densa20_g200_t100k] [--png serie_predicha.png] [--json salida.json]
# Se corre por separado, sobre el checkpoint del modelo final.
import argparse, json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gc

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
# torch y el modelo se importan DESPUÉS de preparar los datos: así el pico de memoria es menor y la evaluación
# se puede correr con el AG en marcha.

ap = argparse.ArgumentParser()
ap.add_argument("--modelo", choices=("lstm", "mlp"), required=True)
ap.add_argument("--ckpt", required=True)
ap.add_argument("--pasos", type=int, required=True)
ap.add_argument("--datos", default="datos/densa20_g200_t100k")
ap.add_argument("--png", default=None, help="figura de serie real vs predicha (opcional)")
ap.add_argument("--json", default=None, help="métricas de estados y genes graficados (opcional)")
ap.add_argument("--perdidas", default=None,
                help="npz con la pérdida por ventana de prueba del modelo y de VARSigmoide (prueba de Diebold-Mariano)")
ap.add_argument("--sin-interacciones", action="store_true",
                help="no hacer el análisis de compuertas AND (se hace si --datos tiene modulos.csv)")
a = ap.parse_args()
VENTANA, H, N_TEST, TRAMO = 20, 5, 10_000, 400

# ---- datos: misma preparación que run_regrs.py (log2, z-score y min-max ajustados solo en train)
# Bajo consumo de memoria (se puede correr con el AG en marcha): mismas cuentas que preparaDatos.preparar_datos
# con una serie (estadísticas en train, umbrales l, h en z de train), pero solo se arman las ventanas de prueba.
df = pd.read_csv(f"{a.datos}/IND_r1.csv", header=None, dtype=np.float32)
n = df.shape[1]
# misma partición que preparaDatos.train_val_test_split(ts_tamano = N_TEST - VENTANA - H + 1, vl_size = 0.1)
N = len(df); n_ts = (N_TEST - VENTANA - H + 1) + VENTANA + H - 1; n_vl = int(0.1 * N); n_tr = N - n_ts - n_vl
tr, ts = df.iloc[:n_tr], df.iloc[n_tr + n_vl:]
log2 = lambda v: np.log2(np.where(v == 0, 1e-3, np.maximum(v, 1e-3)))
ltr = log2(tr.values.astype(np.float64)); mu = ltr.mean(0); sdv = ltr.std(0); sdv = np.where(sdv < 1e-8, 1.0, sdv)
ztr = (ltr - mu) / sdv; del ltr
zmin, zmax = ztr.min(0), ztr.max(0); rz = np.where(zmax - zmin < 1e-8, 1.0, zmax - zmin)
limites = [(float((ztr[ztr[:, g] < 0, g].mean() - zmin[g]) / rz[g]), float((ztr[ztr[:, g] > 0, g].mean() - zmin[g]) / rz[g]))
           for g in range(n)]
del ztr, tr
# ventanas como preparaDatos.crear_dataset_supervisado (entrada 20 tiempos, salida los 5 siguientes)
esc = (((log2(ts.values.astype(np.float64)) - mu) / sdv - zmin) / rz).astype(np.float32)
nv = len(esc) - VENTANA - H + 1
x_ts = np.ascontiguousarray(sliding_window_view(esc, VENTANA, axis=0)[:nv].transpose(0, 2, 1))
y_ts = np.ascontiguousarray(sliding_window_view(esc[VENTANA:], H, axis=0)[:nv].transpose(0, 2, 1))
del df, ts, esc; gc.collect()
lo = np.array([l for l, _ in limites], dtype=np.float32); hi = np.array([h for _, h in limites], dtype=np.float32)

import torch
import torch.nn as nn
from arquitecturas.varsigmoide import VARSigmoideLSTM, VARSigmoideMLP

# ---- modelo desde el checkpoint
sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)["model_state_dict"]
VARSigmoideLSTM.TARGET_IDX = list(range(n))
if a.modelo == "lstm":
    clase, oculto = VARSigmoideLSTM, sd["lstm.weight_hh_l0"].shape[1]
else:
    clase, oculto = VARSigmoideMLP, sd["mlp.1.weight"].shape[0]
m = clase(input_size=n, hidden_size=oculto, output_timesteps=H, num_features=n, critLoss=0, numClases=3,
          ventana=VENTANA, batch_size=256, ruta=None, pasos=a.pasos)
m.var_L = sd["var.weight"].shape[1] // n
m.lags = list(range(sd["nl.weight"].shape[1] // (n * sd["centros"].shape[1])))
m.var = nn.Linear(*sd["var.weight"].shape[::-1]); m.nl = nn.Linear(*sd["nl.weight"].shape[::-1])
for k in ("centros", "pend", "rs", "mu", "sd"):
    m.register_buffer(k, torch.zeros_like(sd[k]))
m.load_state_dict(sd); m.eval()

def predecir(componentes):
    m.componentes = componentes
    with torch.no_grad():
        return np.concatenate([m(torch.tensor(x_ts[i:i + 500])).numpy() for i in range(0, len(x_ts), 500)])

p_mod, p_base = predecir("completo"), predecir("varsig")
pers = np.broadcast_to(x_ts[:, -1:, :], y_ts.shape)      # persistencia: vista, sin copia

def skill(p, h):
    return 1 - ((p[:, h] - y_ts[:, h]) ** 2).mean(0) / ((pers[:, h] - y_ts[:, h]) ** 2).mean(0)

# ---- estados de expresión (umbrales l, h de cada gen calculados en train)
def estados(p):
    # como preparaDatos.discretize_outputs: < l -> -1, > h -> 1, el resto 0 (umbrales por gen); por bloques
    cm = np.zeros(9)
    for i in range(0, len(p), 1000):
        r = (y_ts[i:i + 1000] > hi).astype(np.int8) - (y_ts[i:i + 1000] < lo).astype(np.int8)
        q = (p[i:i + 1000] > hi).astype(np.int8) - (p[i:i + 1000] < lo).astype(np.int8)
        cm += np.bincount(((r + 1) * 3 + (q + 1)).ravel(), minlength=9)
    cm = cm.reshape(3, 3)
    prec, rec = np.diag(cm) / cm.sum(0), np.diag(cm) / cm.sum(1)
    f1 = 2 * prec * rec / (prec + rec)
    return {"exactitud": float(np.trace(cm) / cm.sum()), "f1_macro": float(f1.mean()),
            "precision": prec.tolist(), "recall": rec.tolist(), "f1": f1.tolist(),
            "cm_pct": (100 * cm / cm.sum(1, keepdims=True)).tolist(),
            "proporcion_real": (cm.sum(1) / cm.sum()).tolist()}

# ---- pérdida por ventana de prueba, para la prueba de Diebold-Mariano: L_t = media sobre genes y horizontes del
# error cuadrático dividido por el MSE de la persistencia de ese gen y horizonte. Su media es 1 - skill macro, de modo
# que la diferencia de pérdidas entre dos modelos es la diferencia de skill. Todos los modelos usan los mismos pesos
# (las mismas ventanas de prueba y la misma persistencia), por lo que las series de distintos modelos son comparables.
if a.perdidas:
    w = 1 / np.stack([((pers[:, h] - y_ts[:, h]) ** 2).mean(0) for h in range(H)]).astype(np.float64)   # (H, genes)
    perd = lambda p: np.concatenate([(((p[i:i + 1000] - y_ts[i:i + 1000]).astype(np.float64) ** 2) * w).mean((1, 2))
                                     for i in range(0, len(p), 1000)])
    np.savez_compressed(a.perdidas, modelo=perd(p_mod), varsigmoide=perd(p_base), persistencia=perd(pers))

res = {"modelo": a.modelo, "ckpt": a.ckpt,
       "skill_test": float(np.mean([skill(p_mod, h).mean() for h in range(H)])),
       "skill_test_base": float(np.mean([skill(p_base, h).mean() for h in range(H)])),
       "estados": {"persistencia": estados(pers), "varsigmoide": estados(p_base), "modelo": estados(p_mod)}}
print(f"{a.modelo}: skill test {res['skill_test']:.4f} (base {res['skill_test_base']:.4f}) | exactitud estados "
      f"persistencia {res['estados']['persistencia']['exactitud']:.3f}, base "
      f"{res['estados']['varsigmoide']['exactitud']:.3f}, modelo {res['estados']['modelo']['exactitud']:.3f}")

# ---- figura: el gen de mayor ganancia sobre la base, uno de ganancia mediana y el de mayor skill (h = 5)
if a.png:
    s_mod, s_base = skill(p_mod, H - 1), skill(p_base, H - 1)
    gan = s_mod - s_base
    genes = list(dict.fromkeys([int(np.argmax(gan)), int(np.argsort(gan)[len(gan) // 2]), int(np.argmax(s_mod))]))
    nombre = "VARSigmoide + LSTM" if a.modelo == "lstm" else "VARSigmoide + MLP"
    AZUL, GRIS, TEXTO = ("#257de0" if a.modelo == "lstm" else "#f47230"), "#8a8a8a", "#191919"
    plt.rcParams.update({"font.size": 9, "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif"], "mathtext.fontset": "stix", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#ececec", "legend.frameon": False})
    fig, ax = plt.subplots(len(genes), 2, figsize=(11, 2.4 * len(genes)), sharex=True, squeeze=False)
    t = np.arange(TRAMO)
    for i, g in enumerate(genes):
        for j, h in enumerate((0, H - 1)):
            x = ax[i, j]
            x.plot(t, y_ts[:TRAMO, h, g], color=TEXTO, lw=1.2, label="real")
            x.plot(t, p_base[:TRAMO, h, g], color=GRIS, lw=1, ls="--", label="VARSigmoide")
            x.plot(t, p_mod[:TRAMO, h, g], color=AZUL, lw=1.2, label=nombre)
            x.set_title(f"gen {g + 1}, h = {h + 1}: skill {skill(p_mod, h)[g]:.3f} (base {skill(p_base, h)[g]:.3f})",
                        fontsize=9)
            if j == 0:
                x.set_ylabel("expresión\nnormalizada")
    ax[-1, 0].set_xlabel("tiempo de prueba"); ax[-1, 1].set_xlabel("tiempo de prueba")
    hs, ls = ax[0, 0].get_legend_handles_labels()
    fig.legend(hs, ls, loc="upper center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(a.png, dpi=200, bbox_inches="tight")
    res["genes_figura"] = [{"gen": g + 1, "skill_h1": float(skill(p_mod, 0)[g]), "base_h1": float(skill(p_base, 0)[g]),
                            "skill_h5": float(s_mod[g]), "base_h5": float(s_base[g])} for g in genes]
    print(f"figura: genes {[g + 1 for g in genes]} -> {a.png}")

# ---- interacciones multiplicativas (compuertas AND del simulador): ¿la corrección las capta?
# Para cada par de activadores de un mismo gen se mide la correlación parcial entre el producto z_j·z_k
# (media de los últimos 8 tiempos de la ventana, ~ los retardos de 0.5-2 u.t.) y (i) el residuo de VARSigmoide
# en h = 1, (ii) la corrección de la red (modelo - base), controlando z_j, z_k y el propio gen. En un par AND
# (complejo cooperativo, q = θj·θk) la interacción es positiva y la base aditiva no la puede representar; en
# pares de potenciadores distintos (combinados por OR) es nula o negativa. Comparación pareada dentro de cada gen.
import os
if not a.sin_interacciones and os.path.exists(f"{a.datos}/modulos.csv"):
    import itertools
    from scipy import stats
    mods = pd.read_csv(f"{a.datos}/modulos.csv", header=None, names=["modulo", "gen", "signo", "es_and", "rho"])
    ed = pd.read_csv(f"{a.datos}/edges_logica.csv", header=None, names=["src", "dst", "signo", "modulo", "rol"])
    ed = ed.merge(mods[["modulo", "es_and"]], on="modulo")
    zx = x_ts[:, -8:, :].mean(1); zx = (zx - zx.mean(0)) / zx.std(0)
    resid, corr_ = y_ts[:, 0, :] - p_base[:, 0, :], p_mod[:, 0, :] - p_base[:, 0, :]

    def parcial(t, X):   # correlación parcial de t con la última columna de X dadas las demás
        Xo = np.column_stack([np.ones(len(t))] + X[:-1])
        ri = X[-1] - Xo @ np.linalg.lstsq(Xo, X[-1], rcond=None)[0]
        ry = t - Xo @ np.linalg.lstsq(Xo, t, rcond=None)[0]
        return float(np.corrcoef(ri, ry)[0, 1])

    filas = []
    for g, e in ed[ed.rol == 1].groupby("dst"):
        for (_, u), (_, v) in itertools.combinations(e.iterrows(), 2):
            if u.modulo == v.modulo and not u.es_and:
                continue                                  # mismo módulo OR: se excluye
            j, k, gi = int(u.src) - 1, int(v.src) - 1, int(g) - 1
            X = [zx[:, j], zx[:, k], zx[:, gi], zx[:, j] * zx[:, k]]
            filas.append((gi, "AND" if u.modulo == v.modulo else "OR", parcial(resid[:, gi], X), parcial(corr_[:, gi], X)))
    P = pd.DataFrame(filas, columns=["gen", "tipo", "residuo", "correccion"])
    w = P.groupby(["gen", "tipo"]).mean().unstack().dropna()
    d_r = w["residuo"]["AND"] - w["residuo"]["OR"]; d_c = w["correccion"]["AND"] - w["correccion"]["OR"]
    pa = P[P.tipo == "AND"]
    # asociación por gen: ganancia de skill frente a la fracción de módulos activadores/represores AND,
    # controlando el skill de la base y el número de reguladores (correlación parcial de rangos, permutación)
    gan = np.mean([skill(p_mod, h) - skill(p_base, h) for h in range(H)], 0)
    base = np.mean([skill(p_base, h) for h in range(H)], 0)
    fr = mods.groupby("gen").es_and.mean().reindex(range(1, n + 1)).fillna(0).values
    ind = ed.groupby("dst").src.nunique().reindex(range(1, n + 1)).fillna(0).values
    rk = lambda v: stats.rankdata(v)
    def resid_rk(v):
        X = np.column_stack([np.ones(n), rk(base), rk(ind)])
        return rk(v) - X @ np.linalg.lstsq(X, rk(v), rcond=None)[0]
    ex, ey = resid_rk(fr), resid_rk(gan); r_obs = float(np.corrcoef(ex, ey)[0, 1])
    rng = np.random.default_rng(0)
    perm = np.array([np.corrcoef(rng.permutation(ex), ey)[0, 1] for _ in range(20000)])
    res["interacciones"] = {
        "n_pares_and": int((P.tipo == "AND").sum()), "n_pares_or": int((P.tipo == "OR").sum()), "n_genes": int(len(w)),
        "pct_genes_residuo": float(100 * (d_r > 0).mean()), "p_residuo": float(stats.wilcoxon(d_r).pvalue),
        "pct_genes_correccion": float(100 * (d_c > 0).mean()), "p_correccion": float(stats.wilcoxon(d_c).pvalue),
        "rho_residuo_correccion_and": float(stats.spearmanr(pa.residuo, pa.correccion)[0]),
        "p_rho_and": float(stats.spearmanr(pa.residuo, pa.correccion)[1]),
        "rho_parcial_frac_and": r_obs, "p_frac_and": float((np.abs(perm) >= abs(r_obs)).mean())}
    print("interacciones AND:", {k: round(v, 4) for k, v in res["interacciones"].items()})

if a.json:
    with open(a.json, "w") as fh:
        json.dump(res, fh, indent=1)
