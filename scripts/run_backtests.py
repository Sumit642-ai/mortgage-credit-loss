"""Tests A (frozen 2006Q4) and B (frozen 2019Q4). Writes data/derived/test{A,B}_*.

    python scripts/run_backtests.py [A] [B]

No random numbers are used: the training sample is a fixed function of loan
number and quarter, so reruns give identical results.
"""
import json
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backtest import run_test  # noqa: E402
from src.lgd import build_defaults  # noqa: E402

if __name__ == "__main__":
    proc, out = ROOT / "data" / "processed", ROOT / "data" / "derived"
    f = proc / "defaults.parquet"
    newest = max(p.stat().st_mtime for p in (proc / "panel").glob("*.parquet"))
    if not f.exists() or f.stat().st_mtime < newest:
        build_defaults(pl.scan_parquet(proc / "panel" / "panel_*.parquet"),
                       pl.scan_parquet(proc / "loans" / "perf_*.parquet"),
                       pl.scan_parquet(proc / "macro.parquet")).write_parquet(f)
        print("built defaults.parquet", flush=True)
    for name in sys.argv[1:] or ["A", "B"]:
        r = run_test(ROOT, name)
        (out / f"test{name}_facts.json").write_text(json.dumps(r["facts"], indent=1))
        for k in ("summary", "segments", "quarters", "coefficients", "lgd"):
            r[k].write_csv(out / f"test{name}_{k}.csv")
        print(f"== Test {name}")
        for row in r["summary"].iter_rows(named=True):
            print("{run:9s} defaults {defaults:9,.0f} ({default_rate:.2%})  loss ${loss:13,.0f} ({loss_rate:.3%})  {loss_vs_actual:.2f}x actual".format(**row))
        print(json.dumps(r["facts"], indent=1), flush=True)
