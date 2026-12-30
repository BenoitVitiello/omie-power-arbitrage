# Power forecasting and auction arbitrage in Spain

**Can three autoencoders improve the choice of delivery slots?** From August to November 2026, the filter earned €977.19 in simulation. Ranking Ridge forecasts at the same daily buy and sell volumes earned €1,004.73. The order reversed over the following four weeks, when both rules lost money.

![Simulated cumulative net P&L. The filter trailed Ridge by €208.49 on 10 November and finished €27.54 behind.](results/selection.png)

## From a forecast to a trade

At 10:00 Madrid time on the day before delivery, each model forecasts the day-ahead price (DA) and the spread for each quarter-hour. The spread is the exit price minus DA. The simulation uses the first intraday auction (IDA1) for the exit, with IDA2 as a proxy when the IDA1 quote is missing.

A forecast above +€2/MWh triggers a 1 MW day-ahead purchase followed by an intraday sale. Below −€2/MWh the trade runs in reverse. Otherwise the strategy stays flat. Each trade delivers 0.25 MWh and incurs an assumed €0.50/MWh round-trip cost.

## Which trades does the filter reject?

Each [autoencoder](models.py) learns to reconstruct seven days of price features and calendar inputs from one historical spread class, **down**, **flat** or **up**, using the same €2 band. The lowest reconstruction error sets the predicted class. The filter accepts a Ridge trade when the two directions agree. [Corizzo et al. (2023), equation 8](https://doi.org/10.1007/s11280-023-01192-w), describe this classification principle in another field.

**Reconstruction and trading reward different things.** An error near zero means the network can reproduce the inputs. The loss gives no extra reward for anticipating an unusually profitable spread. In the main run, pairwise correlations between the three reconstruction errors ranged from 0.84 to 0.92. The classifier correctly identified 30.6% of realised upward regimes.

| Ridge candidates, Aug–Nov, seed 42 | Trades | Profitable | Mean win | Mean loss | Mean net |
|---|---:|---:|---:|---:|---:|
| Accepted | 2,416 | 56.1% | 10.06 | −9.33 | 1.62 |
| Rejected | 4,808 | 48.0% | 13.45 | −6.04 | 3.35 |

All payoffs are in €/MWh after costs. The rejected trades show what would have happened had we executed them. They won less often but had larger gains and smaller losses. The mean Spanish DA price also moved from €54.76/MWh in training to €148.89/MWh in testing, so the networks faced a different price distribution.

**Matching daily volume isolates the choice of delivery slots.** For each day and direction, the benchmark takes the filter’s trade count and chooses the largest absolute Ridge forecasts. The rules shared 1,512 trades. On the 904 remaining slots per rule, the filter gained €228.82 relative to Ridge on sales and gave up €256.36 on purchases. That leaves a €27.54 shortfall, smaller than the €170.21 relative loss on 10 November alone.

## Using reconstruction errors to adjust the spread forecast

The adjusted rule keeps information from all three errors. It takes their logs, subtracts the mean log error for each contract and fits a Ridge regression to the original forecast residuals on 1 June–22 July. This gives a correction in €/MWh. The rule reranks existing candidates by the corrected spread in the proposed trade direction. All three methods retain the filter’s original daily buy and sell counts.

![Five runs at matched volumes. The table shows net euros. The plot compares each rule with Ridge in euros per MWh.](results/sensitivity.png)

- **[August–November](results/seeds.csv)** motivated the adjustment. It changed only 42 of the ranking’s 2,416 choices in run 42. The adjusted rule earned €1,000.42, still €4.31 behind Ridge.
- **[1–28 December](results/december.csv)** was a separate check with frozen models. Run 42 selected 601 day-ahead sales and no purchases. The original filter lost €122.19, the adjusted rule lost €286.49 and Ridge lost €311.08. The adjustment beat Ridge in four of five runs but beat the original filter in only two.

The seeds change training examples and initial weights on the same market dates. Four weeks of new data cannot establish a lasting advantage. A stronger test would estimate the net payoff of purchases and sales separately, refit on rolling windows and allow the model to abstain.

<details>
<summary>Strategy results and execution limits, August–November 2026</summary>

| Trading rule | Trades | MWh | Net P&L | Net €/MWh | Max daily drawdown |
|---|---:|---:|---:|---:|---:|
| Ridge threshold | 7,224 | 1,806 | €5,004 | 2.77 | €458 |
| Ridge + logistic filter | 3,680 | 920 | €2,186 | 2.38 | €423 |
| Ridge + three autoencoders | 2,416 | 604 | €977 | 1.62 | €765 |
| Ridge ranking at matched volume | 2,416 | 604 | €1,005 | 1.66 | €719 |
| Adjusted ranking | 2,416 | 604 | €1,000 | 1.66 | €727 |
| Three autoencoders alone | 7,217 | 1,804.25 | −€1,113 | −0.62 | €2,175 |

Balanced accuracy was 36.0% for the three autoencoders and 37.9% for logistic regression in run 42. The [backtest](experiment.py) assumes full fills at clearing prices. On 17 test days the IDA2 proxy contributed €1,100 of the unfiltered Ridge rule’s €5,004. A missing quote alone cannot establish that this exit was available. Liquidity, market impact and imbalance costs remain unmodelled. [Daily P&L](results/daily.csv) · [Costs and drawdowns](results/strategies.csv)

</details>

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

Both [the original panel](data/omie.csv.gz) and [the December extension](data/december.csv.gz) are included. Run `python plot.py` alone to redraw the exhibits. The experiment saves summary tables in `results/` and contract-level forecasts, reconstruction errors, positions and exits in `runs/test.csv` and `runs/december.csv`. To rebuild both panels from OMIE, run `python fetch.py`. The [tests](test_experiment.py) verify their decompressed digests.

<details>
<summary>Data sources and chronological split</summary>

[OMIE day-ahead](https://www.omie.es/en/file-access-list?realdir=marginalpdbc) and [intraday](https://www.omie.es/en/file-access-list?realdir=marginalpibc) archives supply 40,900 quarter-hours from 1 October 2025 to 30 November 2026 and 2,688 more in December. The [collector](fetch.py) takes the Spanish price in column six from 1,276 original files and 84 additional files. The panel retains zero and negative prices. UTC delivery times distinguish repeated local slots. [File specification](https://www.omie.es/sites/default/files/2025-09/formato_ficheros_inf_pub_137_1.pdf) · [Auction schedule](https://www.omie.es/sites/default/files/2026-09/r_market-rules_en_2026.pdf#page=200) · [OMIE terms](https://www.omie.es/en/legal-warning)

| Madrid delivery dates | Purpose | Usable quarters |
|---|---|---:|
| 8 Oct 2025 – 22 May 2026 | Fit models and scalers | 21,696 |
| 1 Jun – 22 Jul 2026 | Select the forecaster and fit the adjustment | 4,992 |
| 1 Aug – 30 Nov 2026 | Evaluate with frozen weights | 11,716 |
| 1–28 Dec 2026 | Check the adjustment on new dates | 2,688 |

Nine dates precede validation and the original test as buffers for archive publication delays. No model is refit at the December boundary. The first seven dates provide history. IDA1 prices are missing on 45 original dates and one December date. IDA2 is missing on four original dates. Both are missing on 16 April 2026, so that day supplies no training labels.

Inputs use only the last seven DA curves and the target calendar. Each lag supplies the same local slot, daily mean, minimum and maximum. Historical repeated slots are averaged and a missing spring slot uses the last available quarter. Predictions retain all 92, 96 or 100 delivery periods. Intraday prices enter the outcome only.

</details>
