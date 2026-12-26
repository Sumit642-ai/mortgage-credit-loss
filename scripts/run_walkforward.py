"""Freeze the unchanged model at every year-end from 2004 to 2019 and compare five years of losses.

    python scripts/run_walkforward.py [2004 2005 ...]

Rules fixed before the first run, when only the 2006 and 2019 results (Tests A and B) were known:
- same model, inputs and settings as Tests A and B; nothing is tuned by year;
- R2 (flat economy) is the reserve; R3 (actual economy) splits the gap;
- a reserve is "in range" when it is between 0.5x and 2x the actual loss.

Learning curve: each year's LGD model is also applied to the loans of the 2006 book that defaulted in
2007-2011. From 2008 on, it has seen part of that crisis, so this measures learning, not forecasting.

Finished years are kept in data/processed/walkforward; delete that folder after changing the model.
"""
import gc
import json
import sys
import time
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import lgd as L  # noqa: E402
from src.backtest import RUNS, TESTS, actual_outcomes, load_book, run_asof  # noqa: E402
from src.load import q_index  # noqa: E402

YEARS = range(2004, 2020)
N_Q = 20
LOW, HIGH = 0.5, 2.0


def crisis_defaults(panel, defaults) -> pl.DataFrame:
    asof, n_q = TESTS["A"]
    book, _ = load_book(panel, q_index(asof))
    return actual_outcomes(book, defaults, q_index(asof), n_q).filter("hit")


def one_year(year: int, crisis: pl.DataFrame) -> dict:
    r = run_asof(ROOT, str(year), f"{year}Q4", N_Q, [x for x in RUNS if x[0] in ("R2", "R3")])
    f, s = r["facts"], {x["run"]: x for x in r["summary"].iter_rows(named=True)}
    upb = crisis["upb_d"].to_numpy()
    X = L.lgd_design(crisis["ltv_d"].to_numpy(), *L.flags(crisis), upb)
    keys = ("window", "book_loans", "book_upb", "train_defaults", "lgd_train_defaults", "lgd_train_liquidations", "liquidations",
            "model_lgd_on_actual_defaults", "actual_lgd", "total_gap", "forecast_error", "model_error_default_part", "model_error_lgd_part")
    return {"year": year, **{k: f[k] for k in keys},
            **{f"loss_{k}": s[k]["loss"] for k in ("R1", "R2", "R3", "Actual")},
            **{f"defaults_{k}": s[k]["defaults"] for k in ("R1", "R2", "R3", "Actual")},
            "coverage": s["R2"]["loss"] / s["Actual"]["loss"],
            "in_range": LOW <= s["R2"]["loss"] / s["Actual"]["loss"] <= HIGH,
            "crisis_lgd_model": float((r["lgd_model"].predict(X) * upb).sum() / upb.sum()),
            "crisis_lgd_actual": float(crisis["loss_a"].sum() / upb.sum())}


if __name__ == "__main__":
    proc = ROOT / "data" / "processed"
    keep = proc / "walkforward"
    keep.mkdir(exist_ok=True)
    crisis = None
    for y in [int(a) for a in sys.argv[1:]] or YEARS:
        if (keep / f"{y}.json").exists():
            continue
        if crisis is None:
            crisis = crisis_defaults(pl.scan_parquet(proc / "panel" / "panel_*.parquet"), pl.read_parquet(proc / "defaults.parquet"))
        t = time.time()
        r = one_year(y, crisis)
        (keep / f"{y}.json").write_text(json.dumps(r))
        print(f"{y}: reserve ${r['loss_R2'] / 1e6:,.1f}M actual ${r['loss_Actual'] / 1e6:,.1f}M ({r['coverage']:.2f}x) [{time.time() - t:.0f}s]", flush=True)
        gc.collect()
    done = [json.loads((keep / f"{y}.json").read_text()) for y in YEARS if (keep / f"{y}.json").exists()]
    if len(done) == len(YEARS):
        pl.DataFrame(done).write_csv(ROOT / "data" / "derived" / "walkforward.csv")
        print("wrote walkforward.csv")
