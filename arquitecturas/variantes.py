"""
Variantes de la corrección evaluadas en la Sección 9.5 de la tesis. La de interacciones responde al análisis
de compuertas AND de la discusión (Sección 9.7): lo que la base aditiva
VARSigmoide no representa es el producto de las ocupaciones de Hill de dos reguladores (q = θj·θk), con los
retardos de la regulación (0.5-2 u.t. = 2-8 instantes). Una red GELU o una LSTM pueden aproximar productos,
pero no tienen una unidad multiplicativa explícita.

  VARSigmoideLSTMInter   VARSigmoide (congelada) + LSTM sobre el residuo + rama de interacciones de rango bajo:
                         u = ocupación de Hill de cada gen sobre la media de los últimos 8 instantes
                             (centro mediano y pendiente de Hill de la base),
                         inter = A[(U u) ⊙ (V u)],  U, V: genes -> R factores (R = unidades ocultas),
                         y_hat = VARSigmoide + (LSTM + inter) · escala del residuo.
                         La salida A arranca en cero: al iniciar es igual a VARSigmoide + LSTM.
Usa solo la ventana de entrada (instantes <= t): sin fuga. Firma compatible con GA_LSTM.
Al final: otras arquitecturas de la corrección LSTM (bidireccional, apilada, por ejes).
"""
import torch
import torch.nn as nn

from arquitecturas.varsigmoide import VARSigmoideLSTM


class VARSigmoideLSTMInter(VARSigmoideLSTM):
    T_MEDIA = 8   # tiempos promediados para la ocupación (~ retardos de regulación)

    def __init__(self, input_size, hidden_size, output_timesteps, num_features,
                 critLoss, numClases, ventana, batch_size, ruta, pasos=3, **kwargs):
        super().__init__(input_size, hidden_size, output_timesteps, num_features,
                         critLoss, numClases, ventana, batch_size, ruta, pasos=pasos, **kwargs)
        self.t_media = int(min(self.T_MEDIA, ventana))
        self.U = nn.Linear(input_size, hidden_size)
        self.V = nn.Linear(input_size, hidden_size)
        self.A = nn.Linear(hidden_size, output_timesteps * num_features)
        nn.init.zeros_(self.A.weight); nn.init.zeros_(self.A.bias)

    def forward(self, x):            # reemplaza el forward de la base (no usa _red)
        if self.var is None:
            raise RuntimeError(f"{type(self).__name__}: falta llamar a inicializar_desde_datos()")
        B, idx = x.size(0), list(self.TARGET_IDX)
        base = x[:, -1, idx].unsqueeze(1)
        f = x[:, -1, :]
        if self.var_L > 1:
            f = torch.cat([f, (x[:, -self.var_L:-1, :] - x[:, -1:, :]).reshape(B, -1)], dim=1)
        xs = x[:, [-1 - l for l in self.lags], :]
        z = self.pend[None, None, :, None] * (xs.unsqueeze(-1) - self.centros[None, None])
        phi = torch.sigmoid(z).permute(0, 2, 3, 1).reshape(B, -1)
        delta = self.var(f)
        if self.componentes != "var":
            delta = delta + self.nl(phi)
        if self.componentes == "completo":
            h = self.lstm((x[:, -self.pasos:, :] - self.mu) / self.sd)[1][0][-1]
            c_med = self.centros[:, self.centros.size(1) // 2]
            u = torch.sigmoid(self.pend * (x[:, -self.t_media:, :].mean(1) - c_med))     # (B, n) ocupación
            delta = delta + (self.out(h) + self.A(self.U(u) * self.V(u))) * self.rs
        return base + delta.view(B, self.output_timesteps, self.num_features)


# ---------------------------------------------------------------------------------------------------------------
# Arquitecturas de la corrección LSTM (misma base VARSigmoide congelada, salida en cero al iniciar, escala rs).
# Todas leen solo la ventana de entrada (instantes <= t); la lectura bidireccional relee ese pasado: sin fuga.

class VARSigmoideBiLSTM(VARSigmoideLSTM):
    """Corrección con una LSTM bidireccional sobre los últimos `pasos` tiempos."""
    def __init__(self, input_size, hidden_size, output_timesteps, num_features,
                 critLoss, numClases, ventana, batch_size, ruta, pasos=3, **kwargs):
        super().__init__(input_size, hidden_size, output_timesteps, num_features,
                         critLoss, numClases, ventana, batch_size, ruta, pasos=pasos, **kwargs)
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * hidden_size, output_timesteps * num_features)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def _red(self, xn):
        hn = self.lstm(xn)[1][0]
        return self.out(torch.cat([hn[0], hn[1]], 1))


class VARSigmoideLSTMApilada(VARSigmoideBiLSTM):
    """Corrección con una LSTM seguida de una LSTM bidireccional (combinación del marco teórico)."""
    def __init__(self, input_size, hidden_size, output_timesteps, num_features,
                 critLoss, numClases, ventana, batch_size, ruta, pasos=3, **kwargs):
        super().__init__(input_size, hidden_size, output_timesteps, num_features,
                         critLoss, numClases, ventana, batch_size, ruta, pasos=pasos, **kwargs)
        self.lstm0 = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.lstm = nn.LSTM(hidden_size, hidden_size, batch_first=True, bidirectional=True)

    def _red(self, xn):
        return super()._red(self.lstm0(xn)[0])


class VARSigmoideLSTMEjes(VARSigmoideLSTM):
    """Corrección con dos ejes: LSTM sobre el tiempo (todos los genes) + LSTM bidireccional que recorre el eje de
    los genes (cada gen aporta sus últimos `pasos` valores); salida por gen."""
    H_GEN = 16

    def __init__(self, input_size, hidden_size, output_timesteps, num_features,
                 critLoss, numClases, ventana, batch_size, ruta, pasos=3, **kwargs):
        super().__init__(input_size, hidden_size, output_timesteps, num_features,
                         critLoss, numClases, ventana, batch_size, ruta, pasos=pasos, **kwargs)
        self.lstm_g = nn.LSTM(self.pasos, self.H_GEN, batch_first=True, bidirectional=True)
        self.proy_t = nn.Linear(hidden_size, 2 * self.H_GEN)
        self.out = nn.Linear(4 * self.H_GEN, output_timesteps)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def _red(self, xn):
        idx = list(self.TARGET_IDX)
        ht = self.proy_t(self.lstm(xn)[1][0][-1])                        # (B, 2Hg)
        hg = self.lstm_g(xn.transpose(1, 2))[0][:, idx, :]               # (B, G, 2Hg)
        z = torch.cat([hg, ht.unsqueeze(1).expand(-1, hg.size(1), -1)], 2)
        return self.out(torch.tanh(z)).transpose(1, 2).reshape(xn.size(0), -1)   # (B, H*G) en orden (h, gen)
