"""Check the published study offline with the Python standard library."""

import base64
import csv
import gzip
import hashlib
import io
import json
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = json.loads((ROOT / "OMIE.ipynb").read_text(encoding="utf-8"))
CELLS = {cell["id"]: cell for cell in NOTEBOOK["cells"]}


class StudySnapshot(unittest.TestCase):
    def test_price_files(self):
        expected = datetime(2025, 9, 30, 22, tzinfo=timezone.utc)
        for name, count in [("omie.csv.gz", 40900), ("december.csv.gz", 2688)]:
            with self.subTest(file=name):
                raw = gzip.decompress((ROOT / "data" / name).read_bytes())
                digest = hashlib.sha256(raw).hexdigest()
                self.assertIn(f'"{name}": "{digest}"', "".join(CELLS["load"]["source"]))
                rows = csv.reader(io.StringIO(raw.decode("utf-8")))
                self.assertEqual(next(rows), ["delivery_utc", "da", "ida1", "ida2"])
                quarters = 0
                for stamp, da, _, _ in rows:
                    self.assertEqual(datetime.fromisoformat(stamp), expected)
                    self.assertTrue(da)
                    expected += timedelta(minutes=15)
                    quarters += 1
                self.assertEqual(quarters, count)

    def test_stored_results(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        table = "".join(CELLS["runs"]["outputs"][0]["data"]["text/plain"])
        for rule, profit in [("3 AE filter", "977.19"), ("Matched size", "1004.73")]:
            row = next(line for line in table.splitlines() if line.startswith(rule))
            self.assertEqual(row.removeprefix(rule).split()[:3], ["2416", "604.00", profit])
        self.assertIn("604 MWh | €977.19 | €1,004.73", readme)
        conclusion = "".join(CELLS["takeaways"]["source"])
        self.assertIn("601 matched trades", conclusion)
        self.assertIn("filter lost €122.19", conclusion)
        self.assertIn("Ridge €311.08", conclusion)
        self.assertIn("150.25 MWh | −€122.19 | −€311.08", readme)

    def test_saved_figures(self):
        for cell, name in [("performance", "selection"), ("sensitivity-plot", "sensitivity")]:
            image = CELLS[cell]["outputs"][0]["data"]["image/png"]
            png = (ROOT / "results" / f"{name}.png").read_bytes()
            self.assertTrue(png == base64.b64decode(image), f"{name}.png differs from notebook")
