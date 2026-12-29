"""CDU load forecasting: each CDU's IT load (sum of its 3 blade groups) over the
next hour, direct multi-step (the whole horizon in one forward pass).

data.py    per-CDU load series of the Acme traces, scaler, sliding windows (univariate: one CDU per sample)
models.py  ridge, LSTM, 1D-CNN, Transformer
train.py   training with early stopping on acme_val, evaluation against persistence
"""
