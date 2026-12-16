"""Download daily US industry returns from the Kenneth R. French Data Library."""

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
       "17_Industry_Portfolios_daily_CSV.zip")


def load(path="data/industries.csv"):
    """Value-weighted daily returns of 17 industries, as fractions."""
    path = Path(path)
    if not path.exists():
        request = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
        raw = urllib.request.urlopen(request, timeout=60).read()
        archive = zipfile.ZipFile(io.BytesIO(raw))
        lines = archive.read(archive.namelist()[0]).decode("latin-1").splitlines()
        start = next(i for i, line in enumerate(lines) if line.startswith(",") and "Food" in line)
        rows = [lines[start]]
        for line in lines[start + 1:]:
            if not line[:8].strip().isdigit():
                break  # the equal-weighted table follows
            rows.append(line)
        path.parent.mkdir(exist_ok=True)
        path.write_text("\n".join(rows))
    table = pd.read_csv(path, index_col=0)
    table.columns = table.columns.str.strip()
    table.index = pd.to_datetime(table.index.astype(str), format="%Y%m%d")
    return table.where(table > -99).dropna() / 100
