"""
LSTM sola (sin la base VARSigmoide) para la comparación con el modelo híbrido en el conjunto A.
Responde: ¿qué logra una LSTM entrenada sola, con los mismos datos, ventanas y partición?

Las variantes ven solo los últimos `pasos` tiempos de la ventana de entrada, que contiene únicamente tiempos
anteriores o iguales al instante de predicción t (la partición entrenamiento/validación/prueba es cronológica y
se hace antes de armar las ventanas).

  LSTMDirecta        LSTM sobre el tiempo; predice la expresión de los 5 pasos siguientes directamente.
  LSTMPersistencia   igual, pero predice el cambio respecto al último valor (arranca igual a la persistencia).
Firma compatible con GA_LSTM (modulos/geneticA.py).
"""
import torch.nn as nn


class LSTMDirecta(nn.Module):
    TARGET_IDX = None
    RESIDUAL = False

    def __init__(self, input_size, hidden_size, output_timesteps, num_features,
                 critLoss, numClases, ventana, batch_size, ruta, pasos=3, **kwargs):
        super().__init__()
        self.output_timesteps, self.num_features, self.critLoss = output_timesteps, num_features, critLoss
        self.pasos = int(min(max(pasos, 1), ventana))
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.out = nn.Linear(hidden_size, output_timesteps * num_features)
        if self.RESIDUAL:
            nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x):
        xp = x[:, -self.pasos:, :]
        h = self.lstm(xp)[1][0][-1]                     # estado final de la LSTM
        y = self.out(h).view(x.size(0), self.output_timesteps, self.num_features)
        return x[:, -1, list(self.TARGET_IDX)].unsqueeze(1) + y if self.RESIDUAL else y


class LSTMPersistencia(LSTMDirecta):
    RESIDUAL = True
