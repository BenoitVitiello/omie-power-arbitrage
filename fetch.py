"""Build the Spanish quarter-hour panel from OMIE daily auction files."""
from concurrent.futures import ThreadPoolExecutor
from gzip import compress
from hashlib import sha256
from pathlib import Path
from time import sleep
from urllib.request import urlopen

import numpy as np
import pandas as pd

DAYS = pd.date_range("2025-10-01", "2026-11-30")
DECEMBER = pd.date_range("2026-12-01", "2026-12-28")
ZONE = "Europe/Madrid"
URL = "https://www.omie.es/en/file-download?parents={}&filename={}"
CACHE = Path("data/raw")
PANEL = Path("data/omie.csv.gz")
EXTRA = Path("data/december.csv.gz")
# Pin the versions in the OMIE file listings for this sample.
DA_REVISIONS = {"20251030": 3, "20251127": 2}
ABSENT_IDA1 = {"20260317", "20260812"}


def parse(raw, market, day, n):
    header, *rows, end = raw.decode("ascii").strip().splitlines()
    if header != market.upper() + ";" or end != "*":
        raise ValueError("Invalid OMIE file")
    if not rows and market == "marginalpibc":
        return np.full(n, np.nan)
    if len(rows) != n:
        raise ValueError(f"{day} {market} expected {n} quarters, got {len(rows)}")
    prices = []
    for period, row in enumerate(rows, 1):
        year, month, date, slot, pt, es = row.rstrip(";").split(";")
        if f"{year}{month}{date}" != day or int(slot) != period or not np.isfinite(float(es)):
            raise ValueError(f"Bad record in {market} {day} at period {period}")
        prices.append(float(es))
    return prices


def prices(market, day, suffix, n):
    name = f"{market}_{day}{suffix}"
    path = CACHE / name
    if path.exists():
        return parse(path.read_bytes(), market, day, n)
    for attempt in range(4):
        try:
            with urlopen(URL.format(market, name), timeout=30) as response:
                raw = response.read()
            result = parse(raw, market, day, n)
            path.write_bytes(raw)
            return result
        except (OSError, ValueError):
            if attempt == 3:
                raise
            sleep(2**attempt)


def fetch(date):
    day = date.strftime("%Y%m%d")
    index = pd.date_range(date, date + pd.Timedelta(days=1), tz=ZONE,
                          freq="15min", inclusive="left")
    n = len(index)
    return pd.DataFrame({
        "da": prices("marginalpdbc", day, f".{DA_REVISIONS.get(day, 1)}", n),
        "ida1": np.nan if day in ABSENT_IDA1 else prices("marginalpibc", day, "01.1", n),
        "ida2": prices("marginalpibc", day, "02.1", n),
    }, index=index.tz_convert("UTC"))


def build(dates, path):
    CACHE.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        data = pd.concat(pool.map(fetch, dates))
    data.index.name = "delivery_utc"
    csv = data.to_csv(float_format="%.2f", lineterminator="\n").encode()
    path.write_bytes(compress(csv, mtime=0))
    print(f"{len(data):,} periods. Missing prices per auction")
    print(data.isna().sum())
    print("CSV SHA-256", sha256(csv).hexdigest())


if __name__ == "__main__":
    build(DAYS, PANEL)
    build(DECEMBER, EXTRA)
