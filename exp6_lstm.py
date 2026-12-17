# Experiment No. 6: LSTM-based Sequential Data Prediction

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

# 1. Generate synthetic sine-wave time-series sequence
t = np.linspace(0, 50, 500)
series = np.sin(t)

seq_len = 10
X, y = [], []
for i in range(len(series) - seq_len):
    X.append(series[i:i+seq_len])
    y.append(series[i+seq_len])

X = np.array(X).reshape(-1, seq_len, 1)
y = np.array(y)

# 2. Build LSTM Model
model = models.Sequential([
    layers.LSTM(32, activation='tanh', input_shape=(seq_len, 1)),
    layers.Dense(1)
])

model.compile(optimizer='adam', loss='mse')
model.fit(X[:400], y[:400], epochs=15, batch_size=16, verbose=0)

# 3. Predict next step on test sequences
preds = model.predict(X[400:405], verbose=0)
for idx in range(5):
    print(f"Step {idx+1} | Actual: {y[400+idx]:+.4f} | Predicted: {preds[idx][0]:+.4f}")
