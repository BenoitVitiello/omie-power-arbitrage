# Spanish power auctions

**Did three autoencoders improve trade selection?** Ranking Ridge forecasts beat the autoencoder filter in all five runs from August to November 2026. Both rules lost money in the December check.

The [notebook](OMIE.ipynb) simulates trades between the Spanish day-ahead and intraday auctions using [OMIE prices](https://www.omie.es/en/file-access-list). Each day, the filter keeps trades where its predicted direction agrees with Ridge. The benchmark ranks Ridge forecasts and takes the same number of buys and sells. This isolates the choice of delivery quarters at a given volume.

| Delivery dates in 2026 | Volume per rule | AE filter, net | Ridge ranking, net |
| --- | ---: | ---: | ---: |
| 1 Aug to 30 Nov | 604 MWh | €977.19 | €1,004.73 |
| 1 to 28 Dec | 150.25 MWh | −€122.19 | −€311.08 |

The table shows seed 42. The [five runs](results/sensitivity.png) vary training samples and initial weights on the same dates. All 601 matched trades in the December row were day-ahead sales.

![Cumulative net profit and the difference between the two selection rules](results/selection.png)

## Simulation limits

The simulation assumes full fills at clearing prices and €0.50/MWh in round-trip costs. It omits slippage, liquidity constraints and imbalance costs. When the first intraday price was missing, the simulation used the second auction as a proxy for 337 of 2,416 matched trades in the first period. Those prices do not establish that the trades could have been filled.

## Run locally

Use Python 3.11 in a fresh environment. On macOS, install the OpenMP runtime with `brew install libomp` if needed. Start JupyterLab with one OpenMP thread to avoid a crash when fitting XGBoost on some Macs.

```bash
python -m pip install -r requirements.txt
OMP_NUM_THREADS=1 python -m jupyterlab OMIE.ipynb
```

If JupyterLab is already running on macOS, save your work, stop the server and relaunch it with the command above. Choose **Kernel → Restart Kernel and Run All Cells**. The notebook runs offline, rebuilds both figures and writes trade records to `runs/`.

See the [data notes](data/README.md) for the source files, missing prices and optional download. Run `python -m unittest discover -s tests -v` to check the stored inputs, results and figures offline without training the models.
