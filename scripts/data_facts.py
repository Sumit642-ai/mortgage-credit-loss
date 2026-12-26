"""Counts quoted in the reports that no other script produces.

    python scripts/data_facts.py
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "4")
import polars as pl  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.load import q_index  # noqa: E402
from src.pd_model import DEFAULT, fit_pd, usable  # noqa: E402

if __name__ == "__main__":
    P, T = ROOT / "data" / "processed", q_index("2006Q4")
    late = pl.col("outcome_q") > T
    u = (usable(pl.scan_parquet(P / "panel" / "panel_*.parquet")).filter(pl.col("mtm_ltv") > 100, pl.col("outcome_q") <= T + 20)
         .group_by(late=late).agg(n=pl.len(), d=(pl.col("y") == 3).sum()).collect(engine="streaming"))
    g = {r["late"]: r for r in u.iter_rows(named=True)}
    f = pl.scan_parquet(P / "loans" / "orig_*.parquet").select(a=(pl.col("fico") == 300).sum(), b=(pl.col("fico") == 301).sum()).collect().row(0)
    out = {"underwater_train_2006": g[False]["n"], "underwater_train_2006_defaults": g[False]["d"],
           "underwater_2007_2011": g[True]["n"], "underwater_2007_2011_defaults": g[True]["d"], "fico_300": f[0], "fico_301": f[1]}
    panel = pl.scan_parquet(P / "panel" / "panel_*.parquet")
    for y in (2005, 2006):  # thin evidence behind the slope for loans older than six years
        q = q_index(f"{y}Q4")
        n, d = (usable(panel).filter(pl.col("outcome_q") <= q, pl.col("dlq") == 0, pl.col("q") - pl.col("orig_q") > 24)
                .select(n=pl.len(), d=(pl.col("y") == DEFAULT).sum()).collect(engine="streaming").row(0))
        c = fit_pd(panel, q)[0].table().filter(pl.col("model") == "current", pl.col("feature") == "age_gt6y", pl.col("outcome") == "default").row(0, named=True)
        out[f"old_loans_{y}"] = {"loan_quarters": n, "defaults": d, "slope": c["coef"], "se": c["se"]}
    (ROOT / "data" / "derived" / "data_facts.json").write_text(json.dumps(out, indent=1))
    print(out)
