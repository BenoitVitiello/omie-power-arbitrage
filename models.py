"""Small CPU models. All arrays start with the sample dimension."""
import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from torch import nn
from xgboost import XGBRegressor

SEED = 42
BAND = 2.0  # EUR/MWh


def regime(spread):
    return np.where(abs(spread) > BAND, np.sign(spread), 0).astype(int)


def train(network, x, y, epochs=15):
    optimizer = torch.optim.Adam(network.parameters(), lr=0.003)
    x, y = torch.Tensor(x), torch.Tensor(y)
    for _ in range(epochs):
        for batch in torch.randperm(len(x)).split(256):
            loss = nn.functional.mse_loss(network(x[batch]), y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return network.eval()


class LSTM(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.lstm = nn.LSTM(width, 32, batch_first=True)
        self.head = nn.Linear(32, 2)

    def forward(self, history):
        states, _ = self.lstm(history)
        return self.head(states[:, -1])


def specialists(x, labels, future, seed):
    """Fit one autoencoder per class with equal sample counts and initial weights."""
    errors = []
    width = x.shape[1]
    size = np.unique(labels, return_counts=True)[1].min()
    rng = np.random.default_rng(seed)
    for label in (-1, 0, 1):
        inputs = rng.choice(x[labels == label], size=size, replace=False)
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(width, 32), nn.ReLU(), nn.Linear(32, 6),
                            nn.Linear(6, 32), nn.ReLU(), nn.Linear(32, width))
        train(net, inputs, inputs, epochs=25)
        rebuilt = net(torch.Tensor(future)).detach().numpy()
        errors.append(np.mean((rebuilt - future) ** 2, axis=1))
    return np.column_stack(errors)


def correct_spread(errors, forecast, valid, observed):
    """Learn a spread correction using only the supplied validation outcomes."""
    log_error = np.log(np.maximum(errors, 1e-12))
    relative = log_error - log_error.mean(axis=1, keepdims=True)
    model = Ridge(alpha=100).fit(relative[valid], observed - forecast[valid])
    return forecast + model.predict(relative)


def predict(history, y):
    """Train on the labelled prefix and predict the remaining dates."""
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    n = len(y)
    forecasts = {}

    # Fit one scaler across training observations and their seven lags.
    width = history.shape[-1]
    scale = StandardScaler().fit(history[:n].reshape(-1, width))
    seq = scale.transform(history.reshape(-1, width)).reshape(history.shape)
    x = seq.reshape(len(seq), -1)
    past, future = x[:n], x[n:]
    for name, model in [("Ridge", Ridge(alpha=100)), ("kNN", KNeighborsRegressor(50))]:
        forecasts[name] = model.fit(past, y).predict(future)

    params = dict(n_estimators=100, max_depth=4, learning_rate=0.05, n_jobs=1, random_state=SEED)
    train_x, eval_x = pd.DataFrame(past), pd.DataFrame(future)
    for name, model in [("XGBoost", XGBRegressor(**params)),
                        ("LightGBM", LGBMRegressor(**params, num_leaves=15, verbosity=-1))]:
        forecasts[name] = np.column_stack([model.fit(train_x, col).predict(eval_x) for col in y.T])

    output = StandardScaler().fit(y)
    net = train(LSTM(width), seq[:n], output.transform(y))
    pred = net(torch.Tensor(seq[n:])).detach().numpy()
    forecasts["LSTM"] = output.inverse_transform(pred)

    labels = regime(y[:, 1])
    logit = LogisticRegression(class_weight="balanced", max_iter=500).fit(past, labels)
    errors = {s: specialists(past, labels, future, s) for s in range(SEED, SEED + 5)}
    return forecasts, logit.predict(future), errors
