"""Ken French data library loader (no external package — plain zipped-CSV over HTTP).

Datasets are cached to CSV so downstream work (and tests) run offline after the
first fetch. Returns come back as *decimal* returns, not percent.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd

_BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp"

DATASETS = {
    ("ff5", "D"): "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
    ("ff5", "M"): "F-F_Research_Data_5_Factors_2x3_CSV.zip",
    ("ff3", "D"): "F-F_Research_Data_Factors_daily_CSV.zip",
    ("ff3", "W"): "F-F_Research_Data_Factors_weekly_CSV.zip",
    ("ff3", "M"): "F-F_Research_Data_Factors_CSV.zip",
    ("mom", "D"): "F-F_Momentum_Factor_daily_CSV.zip",
    ("mom", "M"): "F-F_Momentum_Factor_CSV.zip",
}


def _parse_french_csv(text: str, daily_like: bool) -> pd.DataFrame:
    """Parse the quirky Ken French CSV format (preamble, trailing annual tables)."""
    lines = text.splitlines()
    # header row = first line whose first comma-field is empty and that has >1 field
    start = next(
        i for i, ln in enumerate(lines) if ln.startswith(",") and len(ln.split(",")) > 1
    )
    rows = []
    header = [h.strip() for h in lines[start].split(",")]
    for ln in lines[start + 1 :]:
        fields = [f.strip() for f in ln.split(",")]
        # data rows start with a date stamp (YYYYMMDD daily, YYYYMM monthly)
        if not fields[0].isdigit():
            break  # annual tables / copyright footer begin
        rows.append(fields)
    df = pd.DataFrame(rows, columns=header).set_index(header[0])
    fmt = "%Y%m%d" if daily_like else "%Y%m"
    df.index = pd.to_datetime(df.index, format=fmt)
    df.index.name = "Date"
    return df.apply(pd.to_numeric, errors="coerce") / 100.0  # percent -> decimal


def load_ken_french(
    dataset: str = "ff5",
    frequency: str = "D",
    cache_dir: str | Path = ".quantfolio_cache",
    refresh: bool = False,
) -> pd.DataFrame:
    """Load Fama-French factor returns (decimal). ``dataset``: 'ff3' | 'ff5' | 'mom'.

    Columns for ff5: Mkt-RF, SMB, HML, RMW, CMA, RF. Cached under ``cache_dir``.
    To get weekly FF5, load daily and pass through :func:`compound_to_weekly`.
    """
    key = (dataset, frequency)
    if key not in DATASETS:
        raise KeyError(f"No Ken French dataset for {key}; available: {sorted(DATASETS)}")

    cache = Path(cache_dir) / f"kf_{dataset}_{frequency}.csv"
    if cache.exists() and not refresh:
        return pd.read_csv(cache, index_col=0, parse_dates=True)

    import urllib.request

    url = f"{_BASE}/{DATASETS[key]}"
    with urllib.request.urlopen(url, timeout=60) as resp:  # noqa: S310
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        text = zf.read(zf.namelist()[0]).decode("latin-1")

    df = _parse_french_csv(text, daily_like=frequency in ("D", "W"))
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache)
    return df


def compound_to_weekly(daily_factors: pd.DataFrame) -> pd.DataFrame:
    """Compound daily factor returns to weekly (W-SUN, matching the price pipeline)."""
    return (1 + daily_factors).resample("W").prod(min_count=1) - 1
