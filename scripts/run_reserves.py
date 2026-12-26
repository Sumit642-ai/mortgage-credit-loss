"""CECL and IFRS 9 reserves at 2006Q4, 2019Q4 and 2025Q4.

    python scripts/run_reserves.py [2006Q4] [2019Q4] [2025Q4]
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "4")

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import lgd as L, reserve as R  # noqa: E402
from src.backtest import BOOK_COLS, macro_path  # noqa: E402
from src.load import q_index  # noqa: E402
from src.panel import asof_book  # noqa: E402


def run(label: str) -> None:
    T, proc = q_index(label), ROOT / "data" / "processed"
    macro = pl.read_parquet(proc / "macro.parquet")
    model, lgd = R.get_models(ROOT, T)
    book = (asof_book(pl.scan_parquet(proc / "panel" / "panel_*.parquet"), T).select(*BOOK_COLS, "orig_value")
            .filter(pl.col("dlq").is_between(0, 2), pl.col("mtm_ltv").is_not_null(), pl.col("upb") > 0)
            .collect(engine="streaming").sort("loan_id"))
    flat, trend = (macro_path(macro, T, R.SUPPORTABLE_Q, k) for k in ("flat", "trend"))
    paths = {s: R.extend(R.scenario(flat, trend, s), macro) for s in R.WEIGHTS}
    res = {s: R.lifetime(model, lgd, book, p) for s, p in paths.items()}
    base = res["base"][0]
    upb = book["upb"].to_numpy()

    # IFRS 9 staging uses the probability-weighted 12-month PD.
    w = lambda c: sum(R.WEIGHTS[s] * res[s][0][c].to_numpy() for s in R.WEIGHTS)
    ratio = w("pd_12m") / R.origination_pd(model, lgd, book, trend)
    late = (book["dlq"] >= 1).to_numpy()
    s2 = late | (ratio >= R.SICR_RATIO)
    ecl = np.where(s2, w("pv"), w("pv_12m"))

    bad = R.defaulted_book(ROOT, T)
    g = lgd.predict(L.lgd_design(bad["mtm_ltv"].to_numpy(), *L.flags(bad), bad["upb"].to_numpy()))
    u3 = bad["upb"].to_numpy()
    st3 = bad["stage3"].to_numpy()
    stages = [("1", ~s2, upb, ecl), ("2", s2, upb, ecl), ("3", st3, u3, g * u3)]
    rows = [{"asof": label, "stage": n, "loans": int(m.sum()), "upb": float(u[m].sum()), "reserve": float(e[m].sum()),
             "coverage": float(e[m].sum() / u[m].sum())} for n, m, u, e in stages]
    pl.DataFrame(rows).write_csv(ROOT / "data" / "derived" / f"ifrs9_{label}.csv")

    # Sensitivity of the CECL reserve, one change at a time from the base path.
    shock = {
        "Unemployment +1 pt": R.shifted(flat, 0.0, np.r_[np.zeros(5), np.ones(R.SUPPORTABLE_Q)]),
        "Unemployment -1 pt": R.shifted(flat, 0.0, np.r_[np.zeros(5), -np.ones(R.SUPPORTABLE_Q)]),
        "House prices -10%": R.shifted(flat, np.r_[np.zeros(5), np.full(R.SUPPORTABLE_Q, -.1)], 0.0),
        "House prices +10%": R.shifted(flat, np.r_[np.zeros(5), np.full(R.SUPPORTABLE_Q, .1)], 0.0),
    } if label == "2025Q4" else {}
    b0 = float(base["loss"].sum())
    if shock:
        # The -10%/+10% path steps back when it ends unless the level is kept: `extend` grows from the last level.
        sens = [{"shock": k, "reserve": float(R.lifetime(model, lgd, book, R.extend(p, macro))[0]["loss"].sum())} for k, p in shock.items()]
        pl.DataFrame(sens).with_columns(base=pl.lit(b0), change=pl.col("reserve") / b0 - 1).write_csv(
            ROOT / "data" / "derived" / "reserve_sensitivity.csv")
        print(sens)
    tot = {k: sum(r[k] for r in rows) for k in ("upb", "reserve")}
    facts = {
        "asof": label, "loans": book.height, "upb": float(upb.sum()),
        "cecl_undiscounted": b0, "cecl_coverage": b0 / float(upb.sum()), "cecl_discounted": float(base["pv"].sum()),
        "loss_first_12m": float(res["base"][1][:4].sum()), "loss_first_5y": float(res["base"][1][:20].sum()),
        "lifetime_pd": float(base["pd_life"].mean()), "pd_12m": float(base["pd_12m"].mean()),
        "cecl_by_scenario": {s: float(res[s][0]["loss"].sum()) for s in res},
        "ifrs9_reserve": tot["reserve"], "ifrs9_coverage": tot["reserve"] / tot["upb"],
        "ifrs9_performing_reserve": float(ecl.sum()),
        "ifrs9_stage2_30dpd": int(late.sum()), "ifrs9_stage2_ratio_only": int((s2 & ~late).sum()),
        "cured_loans_outside_scope": int((~st3).sum()), "cured_upb": float(u3[~st3].sum()),
        "weights": R.WEIGHTS, "sicr_ratio": R.SICR_RATIO,
        "lgd_train_defaults": lgd.n_defaults, "pd_train_loan_quarters": int(model.counts["n"].sum()),
    }
    (ROOT / "data" / "derived" / f"reserves_{label}.json").write_text(json.dumps(facts, indent=1))
    print(json.dumps(facts, indent=1), *rows, sep="\n", flush=True)


if __name__ == "__main__":
    for a in sys.argv[1:] or ["2006Q4", "2019Q4", "2025Q4"]:
        run(a)
