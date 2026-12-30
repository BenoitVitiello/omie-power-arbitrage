"""Forecast Spanish power prices, then trade the same delivery slot across auctions."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from fetch import DECEMBER, EXTRA, PANEL, ZONE
from models import SEED, correct_spread, predict, regime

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


def positions(signal, ae, logit, days, corrected):
    """All decisions for a delivery day are simultaneous, before either auction."""
    side = regime(signal)
    keep = np.where(side == ae, side, 0)
    # Match the filter's daily long and short counts for both ranking rules.
    groups = [days, side]
    quota = pd.Series(abs(keep)).groupby(groups).transform("sum")

    def ranked(forecast):
        # The original forecast fixes direction. The alternative only reorders slots.
        rank = pd.Series(side * forecast).groupby(groups).rank(method="first", ascending=False)
        return np.where(rank <= quota, side, 0)

    return pd.DataFrame({
        "Threshold": side,
        "Logit filter": np.where(side == logit, side, 0),
        "3 AE filter": keep,
        "Matched size": ranked(signal),
        "Ridge + AE errors": ranked(corrected),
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


def compare(name, mask, contracts, forecasts, errors, corrected):
    """Test both ranking rules at the daily exposure of the original filter."""
    sample = contracts.loc[mask]
    days = sample.index.tz_localize(None).normalize()
    truth = sample.spread.to_numpy()
    sensitivity = {}
    for seed, mse in errors.items():
        calls = mse[mask].argmin(axis=1) - 1
        adjusted = corrected[seed][mask]
        trades = positions(sample.signal.values, calls, sample.logit.values, days, adjusted)
        summary, daily = settle(trades, truth, days, sample.fallback.values)
        sensitivity[seed] = [balanced_accuracy_score(regime(truth), calls),
                             summary.loc["3 AE filter", "trades"],
                             *summary.net_eur[["3 AE filter", "Matched size", "Ridge + AE errors", "3 AE alone"]]]
        if seed != SEED:
            continue
        if name == "test":
            summary.to_csv(OUT / "strategies.csv", index_label="strategy", float_format="%.6f")
            daily.to_csv(OUT / "daily.csv", index_label="date", float_format="%.6f")
        ledger = trades.assign(da=sample.da.values, spread=truth, logit=sample.logit.values,
                               ae=calls, corrected=adjusted, exit=np.where(sample.fallback, "IDA2", "IDA1"))
        ledger[["down_mse", "flat_mse", "up_mse"]] = mse[mask]
        for model, pred in forecasts.items():
            ledger[model + " DA"], ledger[model + " spread"] = pred[mask].T
        ledger.index = sample.index.tz_convert("UTC")
        ledger.to_csv(f"runs/{name}.csv", float_format="%.8f")
        print(name, "logit balanced accuracy", balanced_accuracy_score(regime(truth), sample.logit))
        print(summary.round(2).to_string())

    seeds = pd.DataFrame.from_dict(sensitivity, orient="index", columns=[
        "balanced_accuracy", "trades", "filter_eur", "matched_eur", "corrected_eur", "standalone_eur"])
    path = "seeds.csv" if name == "test" else "december.csv"
    seeds.to_csv(OUT / path, index_label="seed", float_format="%.6f")
    print(seeds.to_string())


def run():
    data = pd.concat([pd.read_csv(p, index_col=0, parse_dates=True) for p in (PANEL, EXTRA)])
    data = data.tz_convert(ZONE)
    days = data.index.tz_localize(None).normalize()
    x = history(data.da)
    exit_price = data.ida1.fillna(data.ida2)
    y = np.column_stack([data.da, (exit_price - data.da).round(2)])
    fit = (days < VALID - GAP) & np.isfinite(x).all(axis=(1, 2)) & exit_price.notna().values
    future = days >= VALID
    forecasts, logit, errors = predict(x[fit | future], y[fit])
    dates, actual = days[future], y[future]
    valid = dates < TEST - GAP
    test = (dates >= TEST) & (dates < DECEMBER[0])
    later = dates >= DECEMBER[0]
    if not np.isfinite(actual[valid | test | later]).all():
        raise ValueError("Missing validation or test outcome")

    # Each price baseline also predicts a zero spread.
    naive = {label: np.column_stack([x[future, k, 0], np.zeros(len(dates))])
             for label, k in [("Yesterday", -1), ("Last week", 0)]}
    scores = score(actual, {**naive, **forecasts}, valid, test)
    winner = scores.loc[list(forecasts), "validation_spread_rmse"].idxmin()
    fallback = data.ida1[future].isna().values
    base = pd.DataFrame({name: regime(pred[test, 1]) for name, pred in forecasts.items()})
    pnl, _ = settle(base, actual[test, 1], dates[test], fallback[test])
    scores["threshold_net_eur"] = pnl.net_eur.reindex(scores.index, fill_value=0)

    OUT.mkdir(exist_ok=True)
    scores.to_csv(OUT / "forecasts.csv", index_label="model", float_format="%.6f")
    print(scores.round(3).to_string(), "\nSelected", winner)
    signal = forecasts[winner][:, 1]
    corrected = {s: correct_spread(e, signal, valid, actual[valid, 1]) for s, e in errors.items()}
    contracts = pd.DataFrame(dict(da=actual[:, 0], spread=actual[:, 1], signal=signal,
                                  logit=logit, fallback=fallback), index=data.index[future])
    Path("runs").mkdir(exist_ok=True)
    for name, mask in [("test", test), ("december", later)]:
        compare(name, mask, contracts, forecasts, errors, corrected)


if __name__ == "__main__":
    run()
