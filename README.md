# Spanish power auctions

**[Open the notebook](OMIE.ipynb)** to see the forecasts, simulated trades and figures. It runs offline with the two price files in [data](data/).

Can three autoencoders improve on ranking Ridge forecasts? At matched daily buy and sell volumes, the filter earned €977.19 against €1,004.73 from August to November 2026. Both strategies lost money in the December check.

![Cumulative net profit and the difference between the two selection rules](results/selection.png)

## Run locally

Use Python 3.11. On macOS, the tree models may require `brew install libomp`.

```bash
python -m pip install -r requirements.txt
python -m jupyterlab OMIE.ipynb
```

Choose **Run All**. The notebook checks the inputs and trade volumes, rebuilds both figures and writes local results to `runs/`. The last section can rebuild the snapshots from [OMIE](https://www.omie.es/en/file-access-list).

The simulation assumes full fills and €0.50/MWh in round-trip costs. It uses IDA2 when IDA1 is missing. Liquidity and imbalance costs remain unmodelled.
