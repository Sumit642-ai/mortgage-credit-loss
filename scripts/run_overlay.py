"""Would the monitoring triggers have warned in time, and would a mechanical overlay have helped?

    python scripts/run_overlay.py [2006 2012 2019]

Models frozen at 2006Q4 (crisis), 2012Q4 (calm years, to count false alarms) and 2019Q4 (COVID) are monitored
every quarter for five years. At each year-end the frozen model's reserve is multiplied by the overlay and compared
with the reserve of a model refitted that year and with the actual five-year loss, both from walkforward.csv.
The rules are in src/overlay.py. They were written after Tests A and B and the year-by-year test were known, but
before this script was first run, and were not changed afterwards.
"""
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import lgd as L  # noqa: E402
from src import overlay as O  # noqa: E402
from src import validation as V  # noqa: E402
from src.backtest import load_book, macro_path  # noqa: E402
from src.ecl import project  # noqa: E402
from src.load import q_index, q_label  # noqa: E402
from src.pd_model import DEFAULT, fit_pd, usable  # noqa: E402

N_Q = 20


def run(year: int, wf: dict) -> tuple[pl.DataFrame, list[dict]]:
    proc, T = ROOT / "data" / "processed", q_index(f"{year}Q4")
    panel = pl.scan_parquet(proc / "panel" / "panel_*.parquet")
    macro, defaults = pl.read_parquet(proc / "macro.parquet"), pl.read_parquet(proc / "defaults.parquet")
    model, train = fit_pd(panel, T)
    lgd = L.fit_lgd(defaults, T)
    ref = train.filter(pl.col("q") >= T - 8, pl.col("y") == 0).select("hpi_chg_4q", "unemp_chg_4q")
    del train
    top = usable(panel.filter(pl.col("outcome_q") <= T)).select(pl.col("mtm_ltv").quantile(0.999)).collect(engine="streaming").item()
    rows, pred = [], None
    for q in range(T, T + N_Q + 1):
        d = usable(panel.filter(pl.col("q") == q)).collect()
        bal = panel.filter(pl.col("q") == q, pl.col("dlq").is_between(0, 2), pl.col("mtm_ltv").is_not_null()).select("upb", "mtm_ltv").collect()
        done = defaults.filter(pl.col("outcome_q") == q)
        psi = {k: V.psi(ref[c].cast(pl.Float64).to_numpy(), d[c].cast(pl.Float64).to_numpy())
               for k, c in (("psi_hpi", "hpi_chg_4q"), ("psi_unemp", "unemp_chg_4q"))}
        rows.append({"frozen": year, "quarter": q_label(q), "predicted": pred and pred[0], "actual": pred and pred[1],
                     "actual_flagged": int(done.select(O.flagged().sum()).item()) if pred else None, **psi,
                     "share_outside": float(bal.filter(pl.col("mtm_ltv") > top)["upb"].sum() / bal["upb"].sum()),
                     "forbearance_share": O.forbearance_share(defaults, q), **O.lgd_signals(defaults, lgd, q)})
        # Next quarter's defaults, predicted now; compared with the outcome at q + 1.
        pred = (float(model.predict(d)[:, DEFAULT].sum()), int((d["y"] == DEFAULT).sum()))
    sig = O.add_triggers(pl.DataFrame(rows, infer_schema_length=None))
    out = []
    for i in range(0, N_Q + 1, 4):
        y = year + i // 4
        if y not in wf:
            continue
        q = T + i
        book, _ = load_book(panel, q)
        base = float(project(model, lgd, book, macro_path(macro, q, N_Q, "flat"), N_Q).loss.sum())
        m = O.multiplier(sig, i)
        out.append({"frozen": year, "year": y, "loss_frozen": base, **m, "loss_overlay": base * m["multiplier"],
                    "loss_refit": wf[y]["loss_R2"], "loss_Actual": wf[y]["loss_Actual"]})
        print("frozen {frozen} at {year}: frozen {loss_frozen:,.0f} x{multiplier:.2f} = {loss_overlay:,.0f} | refit {loss_refit:,.0f} | actual {loss_Actual:,.0f}".format(**out[-1]), flush=True)
    return sig, out


if __name__ == "__main__":
    D = ROOT / "data" / "derived"
    wf = {r["year"]: r for r in pl.read_csv(D / "walkforward.csv").iter_rows(named=True)}
    tmp = ROOT / "data" / "processed" / "overlay"
    tmp.mkdir(exist_ok=True)
    for y in [int(a) for a in sys.argv[1:]] or [2006, 2012, 2019]:
        s, o = run(y, wf)
        s.write_parquet(tmp / f"signals_{y}.parquet")
        pl.DataFrame(o).write_parquet(tmp / f"reserves_{y}.parquet")
    pl.concat([pl.read_parquet(f) for f in sorted(tmp.glob("signals_*.parquet"))], how="vertical_relaxed").with_columns(
        # Counts below 10 are blanked, as in the other published tables.
        pl.when(pl.col(c).is_between(1, 9)).then(None).otherwise(pl.col(c)).alias(c) for c in ("actual", "actual_flagged", "n_liquidated_4q", "n_aged")
    ).write_csv(D / "overlay_signals.csv")
    pl.concat([pl.read_parquet(f) for f in sorted(tmp.glob("reserves_*.parquet"))], how="vertical_relaxed").write_csv(D / "overlay_reserves.csv")
