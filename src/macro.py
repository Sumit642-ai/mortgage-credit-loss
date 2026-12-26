"""FRED macro series by state and quarter, and the Fed stress scenarios."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl
import requests

from src.load import q_index

FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
FED_CSV = "https://www.federalreserve.gov/supervisionreg/files/{}"
FED_FILES = {
    "historic": "2026_Final_Historic_Domestic.csv",
    "baseline": "2026_Final_Supervisory_Baseline_Domestic.csv",
    "severely_adverse": "2026_Final_Supervisory_Severely_Adverse_Domestic.csv",
}
NATIONAL = ["UNRATE", "CSUSHPINSA", "USSTHPI", "MORTGAGE30US", "DGS10"]
STATES = (
    "AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN "
    "MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA "
    "WV WI WY"
).split()
# In the loan data but without a state house price index on FRED: these use the
# national series (flagged by `national_fallback`).
TERRITORIES = ["PR", "GU", "VI"]


def all_series() -> list[str]:
    return NATIONAL + [f"{s}UR" for s in STATES] + [f"{s}STHPI" for s in STATES]


def _get(url: str, dest: Path, tries: int = 4) -> None:
    for attempt in range(tries):
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            dest.write_bytes(r.content)
            return
        except requests.RequestException:
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)


def download(raw_dir: Path, workers: int = 6) -> list[Path]:
    """Fetch every FRED series and Fed scenario file not already on disk."""
    fred, fed = raw_dir / "fred", raw_dir / "fed"
    fred.mkdir(parents=True, exist_ok=True)
    fed.mkdir(parents=True, exist_ok=True)
    jobs = [(FRED_CSV.format(s), fred / f"{s}.csv") for s in all_series()]
    jobs += [(FED_CSV.format(f), fed / f) for f in FED_FILES.values()]
    todo = [j for j in jobs if not j[1].exists()]
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda j: _get(*j), todo))
    return [j[1] for j in todo]


def read_series(raw_dir: Path, series: str) -> pl.DataFrame:
    """One FRED series as quarterly averages: columns q, value."""
    df = pl.read_csv(raw_dir / "fred" / f"{series}.csv", null_values=[".", ""])
    if df.columns != ["observation_date", series]:
        raise ValueError(f"{series}: unexpected header {df.columns}")
    d = pl.col("observation_date").str.to_date()
    return (
        df.select(
            q=d.dt.year().cast(pl.Int32) * 4 + d.dt.quarter().cast(pl.Int32) - 1,
            value=pl.col(series).cast(pl.Float64),
        )
        .drop_nulls().group_by("q").agg(pl.col("value").mean()).sort("q")
    )


def build_macro(raw_dir: Path) -> pl.DataFrame:
    """state, q, hpi, unemp, mortgage_rate, national_fallback."""
    mortgage = read_series(raw_dir, "MORTGAGE30US").rename({"value": "mortgage_rate"})
    parts = []
    for state in STATES + TERRITORIES + ["US"]:
        national = state not in STATES
        hpi = read_series(raw_dir, "USSTHPI" if national else f"{state}STHPI")
        unemp = read_series(raw_dir, "UNRATE" if national else f"{state}UR")
        parts.append(
            hpi.rename({"value": "hpi"})
            .join(unemp.rename({"value": "unemp"}), on="q", how="full", coalesce=True)
            .join(mortgage, on="q", how="left")
            .with_columns(
                state=pl.lit(state), national_fallback=pl.lit(state in TERRITORIES)
            )
        )
    return (
        pl.concat(parts)
        .select("state", "q", "hpi", "unemp", "mortgage_rate", "national_fallback")
        .sort("state", "q")
    )


def macro_asof(macro: pl.DataFrame, asof_q: int) -> pl.DataFrame:
    """Macro history observable at the end of `asof_q`.

    Uses today's revised values, not the vintage published at the time.
    """
    return macro.filter(pl.col("q") <= asof_q)


def load_fed_scenario(raw_dir: Path, name: str) -> pl.DataFrame:
    """Scenario path: q, unemp, hpi, mortgage_rate (national levels)."""
    df = pl.read_csv(raw_dir / "fed" / FED_FILES[name], infer_schema_length=None)
    return df.select(
        q=pl.col("Date").map_elements(q_index, return_dtype=pl.Int64).cast(pl.Int32),
        unemp=pl.col("Unemployment rate").cast(pl.Float64),
        hpi=pl.col("House Price Index (Level)").cast(pl.Float64),
        mortgage_rate=pl.col("Mortgage rate").cast(pl.Float64),
    ).sort("q")
