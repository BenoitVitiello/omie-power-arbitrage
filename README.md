# Power forecasting and auction arbitrage in Spain

**Can three autoencoders pick better trades than a simple forecast ranking?** I tested this on 11,716 quarter-hour electricity contracts from August to November 2026. Both strategies bought and sold the same volumes each day. The autoencoders earned **€977** in simulation, against **€1,005** for the ranking.

![Cumulative net P&L in the Spanish power market. The autoencoder filter trailed the matched ranking in all five runs.](results/selection.png)

## From a forecast to a trade

At 10:00 Madrid time on the day before delivery, each model forecasts the day-ahead price (DA) and the spread between auctions for every quarter-hour. The spread is the exit price minus DA. The simulated exit uses the price at the first intraday auction (IDA1) and uses IDA2 when the IDA1 quote is missing.

- **Above +€2/MWh**, buy 1 MW day-ahead and sell it intraday.
- **Below −€2/MWh**, sell 1 MW day-ahead and buy it back intraday.
- **From −€2 to +€2/MWh inclusive**, stay flat.

A quarter-hour at 1 MW delivers 0.25 MWh. With an assumed round-trip cost of €0.50/MWh, buying at €60 and selling at €68 earns **€1.875**. The threshold and cost are fixed research assumptions.

## Three regimes, three autoencoders

I label historical spreads **down**, **flat** or **up** using the same €2 band. Each [autoencoder](models.py) learns to reconstruct seven days of price features and calendar inputs from one class. At prediction time, the smallest reconstruction error wins. The filter keeps a Ridge trade only when the predicted regime agrees with the forecast direction.

This is supervised classification through reconstruction. [Corizzo et al. (2023), equation 8](https://doi.org/10.1007/s11280-023-01192-w), describe the principle in a different field. The experiment here asks whether it helps choose *which delivery slots to trade*.

For each day and direction, the control takes the same number of trades as the filter and picks the largest absolute Ridge forecasts. This holds energy volume fixed. The timing and risk can still differ.

| Trading rule | Trades | MWh | Net P&L | Net €/MWh | Max daily drawdown |
|---|---:|---:|---:|---:|---:|
| Ridge threshold | 7,224 | 1,806 | €5,004 | 2.77 | €458 |
| Ridge + logistic filter | 3,680 | 920 | €2,186 | 2.38 | €423 |
| Ridge + three autoencoders | 2,416 | 604 | €977 | 1.62 | €765 |
| Forecast ranking at matched volume | 2,416 | 604 | €1,005 | 1.66 | €719 |
| Three autoencoders alone | 7,217 | 1,804.25 | −€1,113 | −0.62 | €2,175 |

With seed 42 the ranking led by €27.54. Across [five seeds](results/seeds.csv), its lead ranged from €28 to €451. The seeds vary the autoencoder training samples and initialization on the same test period. Balanced accuracy was 36.0% for the three autoencoders and 37.9% for logistic regression in the main run.

**Execution limits.** The [backtest](experiment.py) assumes full fills at clearing prices. On 17 test days the IDA2 proxy contributed €1,100 of the Ridge rule’s €5,004. A missing quote alone cannot establish that this exit was available. Liquidity, market impact and imbalance costs remain unmodelled. [Daily P&L](results/daily.csv) · [Costs and drawdowns](results/strategies.csv)

## Forecast accuracy

I selected Ridge by validation spread RMSE. It narrowly beat a zero forecast, 8.926 versus 8.934 €/MWh. In the test period, zero still gave the lowest spread MAE. Ridge had the lowest RMSE, which gives large errors more weight.

| Model | DA MAE | DA RMSE | Spread MAE | Spread RMSE | Threshold P&L |
|---|---:|---:|---:|---:|---:|
| Yesterday / zero spread | **34.60** | 53.04 | **9.97** | 15.49 | €0 |
| Last week / zero spread | 45.59 | 64.71 | **9.97** | 15.49 | €0 |
| Ridge | 34.68 | **47.35** | 10.20 | **15.31** | €5,004 |
| k-nearest neighbours | 78.61 | 91.60 | 10.48 | 15.71 | €1,792 |
| XGBoost | 55.17 | 66.81 | 10.78 | 16.00 | €29 |
| LightGBM | 54.73 | 67.02 | 10.90 | 16.04 | €938 |
| LSTM | 53.70 | 68.49 | 13.71 | 18.52 | −€2,691 |

[Errors](results/forecasts.csv) are in €/MWh. The last column applies the same threshold to each model’s spread forecast. The two naive models stay flat.

## Reproduce offline

Use Python 3.11 on CPU. On macOS the tree models may need `brew install libomp`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python experiment.py
python plot.py
```

The [compressed CSV](data/omie.csv.gz) is included. The run writes the tables and figure under `results/` and the individual forecasts, positions and exits to `runs/test.csv`. To rebuild the CSV from OMIE, run `python fetch.py`. The [tests](test_experiment.py) verify the decompressed file digest.

<details>
<summary>Data sources and chronological split</summary>

[OMIE day-ahead](https://www.omie.es/en/file-access-list?realdir=marginalpdbc) and [intraday](https://www.omie.es/en/file-access-list?realdir=marginalpibc) archives supply 40,900 quarter-hours from 1 October 2025 to 30 November 2026. The [collector](fetch.py) takes the Spanish price in column six from 1,276 files. The panel retains zero and negative prices. UTC delivery times distinguish repeated local slots. [File specification](https://www.omie.es/sites/default/files/2025-09/formato_ficheros_inf_pub_137_1.pdf) · [Auction schedule](https://www.omie.es/sites/default/files/2026-09/r_market-rules_en_2026.pdf#page=200) · [OMIE terms](https://www.omie.es/en/legal-warning)

| Madrid delivery dates | Purpose | Usable quarters |
|---|---|---:|
| 8 Oct 2025 – 22 May 2026 | Fit models and scalers | 21,696 |
| 1 Jun – 22 Jul 2026 | Select the spread forecaster | 4,992 |
| 1 Aug – 30 Nov 2026 | Evaluate with frozen weights | 11,716 |

Nine dates separate each split to allow for archive publication delays. The first seven dates provide history. IDA1 prices are missing on 45 dates and IDA2 on four. Both are missing on 16 April 2026, so that day supplies no training labels.

Inputs use only the last seven DA curves and the target calendar. Each lag supplies the same local slot, daily mean, minimum and maximum. Historical repeated slots are averaged and a missing spring slot uses the last available quarter. Predictions retain all 92, 96 or 100 delivery periods. Intraday prices enter the outcome only.

</details>
