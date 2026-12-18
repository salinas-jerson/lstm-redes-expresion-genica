from modulos.librerias import *

class VARSigmoideLSTM(nn.Module):
    """
    VARSigmoide (forma cerrada, CONGELADO) + LSTM sobre su residuo:
        y_hat = persistencia + VAR ridge + sigmoides tipo Hill (aditivo) + LSTM(últimos `pasos`) * escala
    - La base se ajusta UNA vez con train (alphas elegidos en val) y queda en caché para todos los
      individuos del AG (no depende de los hiperparámetros de la LSTM).
    - Entrada de la LSTM estandarizada por gen; salida multiplicada por la desviación del residuo de la
      base en train (así todas las salidas tienen escala comparable). La capa de salida arranca en cero:
      al iniciar el modelo ES VARSigmoide y traiModel conserva la base si la LSTM no mejora en val.
    Configuración de la base (Sección 8.2 y Anexo C de la tesis): 5 centros, h 1.83, retardos 0..2.
    """
    TARGET_IDX = None
    BASE = {"rezagos_var": (1, 2, 3, 5, 10), "C": 5, "h": 1.83, "max_lag": 2, "q": 0.084}
    _cache_base = {}
    _lock_base = __import__("threading").RLock()

    def __init__(self, input_size, hidden_size, output_timesteps, num_features,
                 critLoss, numClases, ventana, batch_size, ruta, pasos=3, **kwargs):
        super().__init__()
        self.output_timesteps = output_timesteps
        self.num_features = num_features
        self.critLoss = critLoss
        self.pasos = int(min(max(pasos, 1), ventana))
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.out = nn.Linear(hidden_size, output_timesteps * num_features)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        self.var = None
        # componentes de la predicción (para las referencias de la tesis con los mismos datos y base):
        # "var": persistencia + VAR | "varsig": + sigmoides (VARSigmoide) | "completo": + red sobre el residuo
        self.componentes = "completo"

    def _base_cerrada(self, x_tr, y_tr, x_vl, y_vl, params_train):
        from modulos.lineal import (ajustar_var, feats_var, delta_obj, feats_sigmoides, pendiente_hill,
                                    centros_cuantiles, ajustar_residuo_ridge_bloques)
        c, genes = self.BASE, list(self.TARGET_IDX)
        # rezagos del VAR: los que caben en la ventana y en memoria (matriz N x genes*L de float32 <= ~400 MB;
        # con 200 genes y 80 000 ventanas -> L <= 5; con 100 genes -> L <= 10)
        L_max = min(x_tr.shape[1], int(4e8 // (4 * x_tr.shape[0] * x_tr.shape[2])))
        m = ajustar_var(x_tr, y_tr, x_vl, y_vl, genes, rezagos=[L for L in c["rezagos_var"] if L <= L_max])
        pv = [feats_var(x, m["L"]) @ m["W"] + m["b"] for x in (x_tr, x_vl)]
        centros = centros_cuantiles(x_tr[:, -1:], tuple(np.linspace(c["q"], 1 - c["q"], c["C"])))
        pend = pendiente_hill(params_train, c["h"])
        lags = list(range(c["max_lag"] + 1))
        ff = lambda x: feats_sigmoides(x[:, -(c["max_lag"] + 1):], centros, pend, lags).astype(np.float32)
        r = ajustar_residuo_ridge_bloques(ff, x_tr, (delta_obj(x_tr, y_tr, genes) - pv[0]).astype(np.float32),
                                          x_vl, pv[1], y_vl, genes)
        # escala del residuo que queda para la LSTM (train), por salida
        res = np.vstack([delta_obj(x_tr[i:i + 5000], y_tr[i:i + 5000], genes) - pv[0][i:i + 5000]
                         - (ff(x_tr[i:i + 5000]) @ r["W"] + r["b"]) for i in range(0, len(x_tr), 5000)])
        ult = x_tr[:, -1, :]
        print(f"VARSigmoide base: VAR L={m['L']} skill val {m['skill_val']:.4f} | + sigmoides skill val "
              f"{r['skill_val']:.4f}", flush=True)
        return {"m": m, "r": r, "centros": centros, "pend": pend, "lags": lags,
                "rs": res.std(0) + 1e-9, "mu": ult.mean(0), "sd": ult.std(0) + 1e-6,
                "skill_val_base": r["skill_val"]}

    def inicializar_desde_datos(self, x_tr, y_tr, x_vl, y_vl, params_train=None, **kwargs):
        if params_train is None:
            raise ValueError("VARSigmoideLSTM necesita params_train")
        clave = (id(x_tr), x_tr.shape, tuple(self.TARGET_IDX))
        with VARSigmoideLSTM._lock_base:       # hilos del mismo proceso con datos distintos (curva de aprendizaje)
            if clave not in VARSigmoideLSTM._cache_base:
                if not getattr(VARSigmoideLSTM, "CACHE_VARIAS", False):
                    VARSigmoideLSTM._cache_base = {}
                VARSigmoideLSTM._cache_base[clave] = self._base_cerrada(np.asarray(x_tr), np.asarray(y_tr),
                                                                        np.asarray(x_vl), np.asarray(y_vl), params_train)
            b = VARSigmoideLSTM._cache_base[clave]
        t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
        self.var_L, self.lags = b["m"]["L"], b["lags"]
        self.var = nn.Linear(*b["m"]["W"].shape); self.nl = nn.Linear(*b["r"]["W"].shape)
        with torch.no_grad():
            self.var.weight.copy_(t(b["m"]["W"].T)); self.var.bias.copy_(t(b["m"]["b"]))
            self.nl.weight.copy_(t(b["r"]["W"].T)); self.nl.bias.copy_(t(b["r"]["b"]))
        self.var.requires_grad_(False); self.nl.requires_grad_(False)
        self.register_buffer("centros", t(b["centros"]))
        self.register_buffer("pend", t(b["pend"]))
        self.register_buffer("rs", t(b["rs"]))
        self.register_buffer("mu", t(b["mu"]))
        self.register_buffer("sd", t(b["sd"]))
        self.skill_val_base = b["skill_val_base"]

    def escala_salida(self):
        """Desviación del residuo de la base por salida (H*G): el AG la usa para escalar la pérdida."""
        return self.rs

    def _red(self, xn):
        """Corrección no lineal sobre el residuo a partir de los últimos `pasos` estandarizados."""
        return self.out(self.lstm(xn)[1][0][-1])

    def forward(self, x):
        if self.var is None:
            raise RuntimeError(f"{type(self).__name__}: falta llamar a inicializar_desde_datos()")
        B, idx = x.size(0), list(self.TARGET_IDX)
        base = x[:, -1, idx].unsqueeze(1)                                         # persistencia
        f = x[:, -1, :]
        if self.var_L > 1:
            f = torch.cat([f, (x[:, -self.var_L:-1, :] - x[:, -1:, :]).reshape(B, -1)], dim=1)
        xs = x[:, [-1 - l for l in self.lags], :]                                 # (B, nl, n)
        z = self.pend[None, None, :, None] * (xs.unsqueeze(-1) - self.centros[None, None])
        phi = torch.sigmoid(z).permute(0, 2, 3, 1).reshape(B, -1)                 # orden: gen, centro, lag
        delta = self.var(f)
        if self.componentes != "var":
            delta = delta + self.nl(phi)
        if self.componentes == "completo":
            delta = delta + self._red((x[:, -self.pasos:, :] - self.mu) / self.sd) * self.rs
        return base + delta.view(B, self.output_timesteps, self.num_features)


class VARSigmoideMLP(VARSigmoideLSTM):
    """
    Igual que VARSigmoideLSTM pero la corrección del residuo es un MLP (sin recurrencia):
    los últimos `pasos` de todos los genes se aplanan -> 2 capas ocultas GELU de hidden_size -> salida.
    Control de ablación: si rinde igual que la LSTM, lo que aporta es la no linealidad, no la memoria.
    """
    def __init__(self, input_size, hidden_size, output_timesteps, num_features,
                 critLoss, numClases, ventana, batch_size, ruta, pasos=3, **kwargs):
        super().__init__(input_size, hidden_size, output_timesteps, num_features,
                         critLoss, numClases, ventana, batch_size, ruta, pasos=pasos, **kwargs)
        del self.lstm
        self.mlp = nn.Sequential(nn.Flatten(), nn.Linear(self.pasos * input_size, hidden_size), nn.GELU(),
                                 nn.Linear(hidden_size, hidden_size), nn.GELU())

    def _red(self, xn):
        return self.out(self.mlp(xn))
