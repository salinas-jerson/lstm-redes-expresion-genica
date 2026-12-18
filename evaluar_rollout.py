# Predicción a largo plazo por alimentación recursiva (rollout), sin reentrenar.
# El modelo predice 5 pasos; esas predicciones se agregan a la ventana de entrada como si fueran datos observados
# y se vuelve a predecir, hasta hmax pasos. Se compara con la persistencia (último valor observado de la ventana
# inicial) y con VARSigmoide alimentado de la misma forma.
#   .env/bin/python evaluar_rollout.py --modelo lstm --ckpt <checkpoint.pth> --pasos 3 --json salida.json \
#       [--datos datos/densa20_g200_t100k] [--hmax 100] [--cada 5]
# Bajo consumo de memoria (~1 GB): se puede correr con el AG en marcha.
import argparse, gc, json

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--modelo", choices=("lstm", "mlp"), required=True)
ap.add_argument("--ckpt", required=True)
ap.add_argument("--pasos", type=int, required=True)
ap.add_argument("--datos", default="datos/densa20_g200_t100k")
ap.add_argument("--hmax", type=int, default=100, help="pasos futuros (múltiplo de 5)")
ap.add_argument("--cada", type=int, default=5, help="separación entre los inicios de las ventanas de prueba")
ap.add_argument("--json", required=True)
a = ap.parse_args()
VENTANA, H, N_TEST = 20, 5, 10_000
assert a.hmax % H == 0

# ---- datos: misma partición y transformación que run_regrs.py (estadísticas solo de entrenamiento)
df = pd.read_csv(f"{a.datos}/IND_r1.csv", header=None, dtype=np.float32)
n = df.shape[1]
N = len(df); n_ts = (N_TEST - VENTANA - H + 1) + VENTANA + H - 1; n_vl = int(0.1 * N); n_tr = N - n_ts - n_vl
log2 = lambda v: np.log2(np.where(v == 0, 1e-3, np.maximum(v, 1e-3)))
ltr = log2(df.iloc[:n_tr].values.astype(np.float64)); mu = ltr.mean(0); sdv = ltr.std(0); sdv = np.where(sdv < 1e-8, 1.0, sdv)
ztr = (ltr - mu) / sdv; del ltr
zmin, zmax = ztr.min(0), ztr.max(0); rz = np.where(zmax - zmin < 1e-8, 1.0, zmax - zmin); del ztr
esc = (((log2(df.iloc[n_tr + n_vl:].values.astype(np.float64)) - mu) / sdv - zmin) / rz).astype(np.float32)
del df; gc.collect()
inicios = np.arange(0, len(esc) - VENTANA - a.hmax + 1, a.cada)
X0 = np.stack([esc[s:s + VENTANA] for s in inicios])                         # (N, 20, n)
Y = np.stack([esc[s + VENTANA:s + VENTANA + a.hmax] for s in inicios])        # (N, hmax, n)
pers = X0[:, -1, :]                                                           # (N, n)

import torch
import torch.nn as nn
from arquitecturas.varsigmoide import VARSigmoideLSTM, VARSigmoideMLP

sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)["model_state_dict"]
VARSigmoideLSTM.TARGET_IDX = list(range(n))
clase, oculto = ((VARSigmoideLSTM, sd["lstm.weight_hh_l0"].shape[1]) if a.modelo == "lstm"
                 else (VARSigmoideMLP, sd["mlp.1.weight"].shape[0]))
m = clase(input_size=n, hidden_size=oculto, output_timesteps=H, num_features=n, critLoss=0, numClases=3,
          ventana=VENTANA, batch_size=256, ruta=None, pasos=a.pasos)
m.var_L = sd["var.weight"].shape[1] // n
m.lags = list(range(sd["nl.weight"].shape[1] // (n * sd["centros"].shape[1])))
m.var = nn.Linear(*sd["var.weight"].shape[::-1]); m.nl = nn.Linear(*sd["nl.weight"].shape[::-1])
for k in ("centros", "pend", "rs", "mu", "sd"):
    m.register_buffer(k, torch.zeros_like(sd[k]))
m.load_state_dict(sd); m.eval()


def rollout_errores(componentes):
    """Error cuadrático por paso y gen (hmax, n), acumulado por bloques de ventanas: no guarda las predicciones."""
    m.componentes = componentes
    se = np.zeros((a.hmax, n))
    with torch.no_grad():
        for i in range(0, len(X0), 250):
            x = torch.tensor(X0[i:i + 250])
            for k in range(a.hmax // H):
                p = m(x)                                                       # (b, 5, n): bloque de 5 pasos
                se[k * H:(k + 1) * H] += ((p.numpy() - Y[i:i + 250, k * H:(k + 1) * H]) ** 2).sum(0)
                x = torch.cat([x[:, H:], p], dim=1)                            # se realimenta a la ventana
    return se / len(X0)


VAR_Y = Y.var(0)                                                              # (hmax, n)
E_P = np.zeros((a.hmax, n))
for i in range(0, len(X0), 250):
    E_P += ((pers[i:i + 250, None, :] - Y[i:i + 250]) ** 2).sum(0)
E_P /= len(X0)


def metricas(e_m):
    """skill (vs persistencia) y R2 por gen, promediados sobre genes, para cada paso h = 1..hmax."""
    return (1 - e_m / E_P).mean(1), (1 - e_m / np.maximum(VAR_Y, 1e-12)).mean(1)


res = {"modelo": a.modelo, "ckpt": a.ckpt, "hmax": a.hmax, "ventanas": int(len(X0)), "h": list(range(1, a.hmax + 1))}
res["r2_persistencia"] = (1 - E_P / np.maximum(VAR_Y, 1e-12)).mean(1).tolist()
for comp, nombre in (("varsig", "varsigmoide"), ("completo", "modelo")):
    sk, r2 = metricas(rollout_errores(comp))
    res[f"skill_{nombre}"] = sk.tolist(); res[f"r2_{nombre}"] = r2.tolist()
    debajo = np.where(r2 < 0.65)[0]
    res[f"h_r2_065_{nombre}"] = int(debajo[0]) if len(debajo) else int(a.hmax)      # último h con R2 >= 0.65
print(f"{a.modelo}: {len(X0)} ventanas | R2 modelo h=1,5,20,50,{a.hmax}: "
      f"{[round(res['r2_modelo'][h - 1], 3) for h in sorted({1, 5, 20, 50, a.hmax}) if h <= a.hmax]} | último h con R2>=0.65: "
      f"modelo {res['h_r2_065_modelo']}, VARSigmoide {res['h_r2_065_varsigmoide']}")
json.dump(res, open(a.json, "w"))
