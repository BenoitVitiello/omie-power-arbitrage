# Spanish auction prices

The snapshots combine [OMIE day-ahead prices](https://www.omie.es/en/file-access-list?realdir=marginalpdbc) and [OMIE intraday auction prices](https://www.omie.es/en/file-access-list?realdir=marginalpibc). Dates below refer to delivery in mainland Spain (`Europe/Madrid`).

| Snapshot | First delivery | Last delivery | Quarters |
| --- | --- | --- | ---: |
| [omie.csv.gz](omie.csv.gz) | 1 Oct 2025 | 30 Nov 2026 | 40,900 |
| [december.csv.gz](december.csv.gz) | 1 Dec 2026 | 28 Dec 2026 | 2,688 |

Each row covers 15 minutes. `delivery_utc` records the start time in UTC, distinguishing repeated local times when daylight saving ends. Following the [OMIE file specification](https://www.omie.es/sites/default/files/2025-09/formato_ficheros_inf_pub_137_1.pdf), the collector reads the sixth field (Spain) from 1,360 files and stores prices in €/MWh to two decimal places. `da` is the day-ahead price. `ida1` and `ida2` are the first two intraday auction prices.

Blank fields indicate missing prices. Zeros and negative prices are observations. The simulation uses `ida2` when `ida1` is missing. Both are missing on 16 April 2026, so the model skips those 96 training targets.

The [notebook appendix](../OMIE.ipynb) pins the source file versions and checks SHA-256 digests of the decompressed CSVs. The archives do not establish when each revision became available. Set `REBUILD = True` in the appendix only to download the sources again and rebuild both snapshots.

Review [OMIE’s terms](https://www.omie.es/en/legal-warning) before reusing or redistributing these data. This repository does not grant a separate licence for OMIE prices.
