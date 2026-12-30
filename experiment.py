"""Forecast Spanish power prices, then trade the same delivery slot across auctions."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from fetch import PANEL, ZONE
from models import SEED, predict, regime

COST = 0.50  # assumed round trip, EUR/MWh
MWH = 0.25   # 1 MW over a quarter of an hour
VALID, TEST = pd.Timestamp("2026-06-01"), pd.Timestamp("2026-08-01")
GAP = pd.Timedelta(days=9)
OUT = Path("results")


def history(da):
    """Seven prior local days, oldest first. Collapse DST duplicates only for lags."""
    wall = da.index.tz_localize(None)
    by_day = da.groupby(wall.normalize())
    profile = pd.DataFrame({"price": da, "mean": by_day.transform("mean"),
                            "low": by_day.transform("min"), "high": by_day.transform("max")})
    profile = profile.groupby(wall).mean()
    angle = 2 * np.pi * (wall.hour + wall.minute / 60) / 24
    clock = [np.sin(angle), np.cos(angle), wall.minute / 45, wall.weekday >= 5]
    steps = []
    for lag in range(7, 0, -1):
        # The missing spring hour uses the last available quarter of that lag day.
        past = profile.reindex(wall - pd.Timedelta(days=lag), method="ffill")
        steps.append(np.column_stack([past, *clock]))
    return np.stack(steps, axis=1)


def positions(signal, ae, logit, days):
    """All decisions for a delivery day are simultaneous, before either auction."""
    side = regime(signal)
    keep = np.where(side == ae, side, 0)
    # Match the AE filter's daily long and short counts using forecast size alone.
    groups = [days, side]
    quota = pd.Series(abs(keep)).groupby(groups).transform("sum")
    rank = pd.Series(abs(signal)).groupby(groups).rank(method="first", ascending=False)
    return pd.DataFrame({
        "Threshold": side,
        "Logit filter": np.where(side == logit, side, 0),
        "3 AE filter": keep,
        "Matched size": np.where(rank <= quota, side, 0),
        "3 AE alone": ae,
    })


def settle(trades, spread, days, fallback):
    if not np.isfinite(spread).all():
        raise ValueError("Unpriced exits in backtest")
    volume = trades.abs() * MWH
    gross = trades.mul(spread, axis=0) * MWH
    net = gross - COST * volume
    daily = net.groupby(days).sum()
    equity = daily.cumsum()
    drawdown = equity.cummax().clip(lower=0) - equity
    summary = pd.DataFrame({
        "trades": trades.abs().sum(), "mwh": volume.sum(), "gross_eur": gross.sum(),
        "net_eur": net.sum(), "eur_per_mwh": net.sum() / volume.sum(),
        "max_drawdown_eur": drawdown.max(), "net_at_1_eur": (gross - volume).sum(),
        "ida2_contribution_eur": net[fallback].sum(),
    })
    return summary, daily


def score(y, forecasts, valid, test):
    rows = {}
    for name, pred in forecasts.items():
        error = pred - y
        mae = np.abs(error[test]).mean(axis=0)
        rmse = np.sqrt((error[test] ** 2).mean(axis=0))
        rows[name] = [np.sqrt((error[valid, 1] ** 2).mean()), *mae, *rmse]
    return pd.DataFrame.from_dict(rows, orient="index", columns=[
        "validation_spread_rmse", "da_mae", "spread_mae", "da_rmse", "spread_rmse"])


def run():
    data = pd.read_csv(PANEL, index_col=0, parse_dates=True).tz_convert(ZONE)
    days = data.index.tz_localize(None).normalize()
    x = history(data.da)
    exit_price = data.ida1.fillna(data.ida2)
    y = np.column_stack([data.da, (exit_price - data.da).round(2)])
    fit = (days < VALID - GAP) & np.isfinite(x).all(axis=(1, 2)) & exit_price.notna().values
    future = days >= VALID
    forecasts, logit, ae = predict(x[fit | future], y[fit])
    dates, actual = days[future], y[future]
    valid, test = dates < TEST - GAP, dates >= TEST
    if not np.isfinite(actual[valid | test]).all():
        raise ValueError("Missing validation or test outcome")

    # Each price baseline also predicts a zero spread.
    naive = {label: np.column_stack([x[future, k, 0], np.zeros(len(dates))])
             for label, k in [("Yesterday", -1), ("Last week", 0)]}
    scores = score(actual, {**naive, **forecasts}, valid, test)
    winner = scores.loc[list(forecasts), "validation_spread_rmse"].idxmin()
    signal = forecasts[winner][test, 1]
    truth = actual[test, 1]
    fallback = data.ida1[future].isna().values[test]
    base = pd.DataFrame({name: regime(pred[test, 1]) for name, pred in forecasts.items()})
    pnl, _ = settle(base, truth, dates[test], fallback)
    scores["threshold_net_eur"] = pnl.net_eur.reindex(scores.index, fill_value=0)

    OUT.mkdir(exist_ok=True)
    scores.to_csv(OUT / "forecasts.csv", index_label="model", float_format="%.6f")
    sensitivity = {}
    for seed, calls in ae.items():
        trades = positions(signal, calls[test], logit[test], dates[test])
        summary, daily = settle(trades, truth, dates[test], fallback)
        sensitivity[seed] = [balanced_accuracy_score(regime(truth), calls[test]),
                             *summary.net_eur[["3 AE filter", "Matched size", "3 AE alone"]]]
        if seed == SEED:
            summary.to_csv(OUT / "strategies.csv", index_label="strategy", float_format="%.6f")
            daily.to_csv(OUT / "daily.csv", index_label="date", float_format="%.6f")
            ledger = trades.assign(da=actual[test, 0], spread=truth, logit=logit[test], ae=calls[test])
            print(scores.round(3).to_string(), "\nSelected", winner, "\n", summary.round(2).to_string())
    seeds = pd.DataFrame.from_dict(sensitivity, orient="index", columns=[
        "balanced_accuracy", "filter_eur", "matched_eur", "standalone_eur"])
    seeds.to_csv(OUT / "seeds.csv", index_label="seed", float_format="%.6f")
    print("Logit balanced accuracy", balanced_accuracy_score(regime(truth), logit[test]))
    print(seeds)

    # Keep a local audit trail for every test contract.
    ledger["exit"] = np.where(fallback, "IDA2", "IDA1")
    for model, pred in forecasts.items():
        ledger[model + " DA"], ledger[model + " spread"] = pred[test].T
    ledger.index = data.index[future][test].tz_convert("UTC")
    Path("runs").mkdir(exist_ok=True)
    ledger.to_csv("runs/test.csv", float_format="%.6f")


if __name__ == "__main__":
    run()
