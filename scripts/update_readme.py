"""Rewrite the README results tables from data/derived. No figure is typed by hand.

    python scripts/update_readme.py
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- results:start -->", "<!-- results:end -->"
LABELS = {"R1": "R1 Historical average", "R2": "R2 Model, flat 2006-style forecast", "R3": "R3 Model, actual macro path",
          "R3_struct": "R3 with structural LGD (added after seeing Test A)", "Actual": "**Actual**"}
NAMES = {"A": "Test A: 2008 crisis", "B": "Test B: COVID"}


def m(x: float) -> str:
    return f"{'-' if x < 0 else ''}${abs(x) / 1e6:,.1f}M"


def section(t: str) -> str:
    d = ROOT / "data" / "derived"
    f = json.loads((d / f"test{t}_facts.json").read_text())
    rows = {r["run"]: r for r in csv.DictReader(open(d / f"test{t}_summary.csv", encoding="utf-8"))}
    out = [f"### {NAMES[t]} (frozen {f['asof']}, outcomes {f['window']})", "",
           f"Book: {f['book_loans']:,} sampled loans, ${f['book_upb'] / 1e9:,.1f}bn balance. "
           f"Trained on {f['train_loan_quarters']:,} loan-quarters with {f['train_defaults']:,} defaults.", "",
           "| Run | Defaults | Default rate | Loss | Loss rate |", "|---|---:|---:|---:|---:|"]
    for k, label in LABELS.items():
        r = {c: float(v) for c, v in rows[k].items() if c != "run"}
        out.append(f"| {label.replace('2006-style ', '')} | {r['defaults']:,.0f} | {r['default_rate']:.2%} | {m(r['loss'])} | {r['loss_rate']:.3%} |")
    g = f["total_gap"]
    out += ["", f"Gap (actual minus R2): {m(g)}, of which forecast error {m(f['forecast_error'])} ({f['forecast_error'] / g:.0%}) "
            f"and model error {m(f['model_error'])} ({f['model_error'] / g:.0%}). "
            f"Model error splits into defaults {m(f['model_error_default_part'])} and loss given default {m(f['model_error_lgd_part'])}.", ""]
    return "\n".join(out)


def cycle() -> str:
    d = ROOT / "data" / "derived"
    rows = list(csv.DictReader(open(d / "walkforward.csv", encoding="utf-8")))
    out = ["### Every year from 2004 to 2019", "", "The same model, refitted at each year-end and compared with the next five years of losses.", "",
           "| Frozen at end of | Reserve | Actual loss | Reserve / actual |", "|---|---:|---:|---:|"]
    out += [f"| {r['year']} | {m(float(r['loss_R2']))} | {m(float(r['loss_Actual']))} | {float(r['coverage']):.2f}x |" for r in rows]
    out += ["", "### Early-warning overlay on the model frozen in 2006", "",
            "| At end of | Frozen model | With overlay | Refitted model | Actual loss |", "|---|---:|---:|---:|---:|"]
    for r in csv.DictReader(open(d / "overlay_reserves.csv", encoding="utf-8")):
        if r["frozen"] == "2006":
            out.append(f"| {r['year']} | " + " | ".join(m(float(r[c])) for c in ("loss_frozen", "loss_overlay", "loss_refit", "loss_Actual")) + " |")
    return "\n".join(out) + "\n"


def extras() -> str:
    d = ROOT / "data" / "derived"
    rows = lambda n: list(csv.DictReader(open(d / n, encoding="utf-8")))
    out = ["### Reserves", "", "| Book | Balance | CECL reserve | IFRS 9 reserve |", "|---|---:|---:|---:|"]
    for q in ("2006Q4", "2019Q4", "2025Q4"):
        r = json.loads((d / f"reserves_{q}.json").read_text())
        out.append(f"| {q} | ${r['upb'] / 1e9:,.1f}bn | {m(r['cecl_undiscounted'])} ({r['cecl_coverage']:.2%}) | {m(r['ifrs9_reserve'])} ({r['ifrs9_coverage']:.2%}) |")
    out += ["", "### Fed 2026 stress test, 2025Q4 book, 2026Q1-2029Q1", "", "| Scenario | Default rate | Loss | Loss rate |", "|---|---:|---:|---:|"]
    for r in rows("stress_summary.csv"):
        if r["version"] == "all history":
            out.append(f"| {r['scenario'].replace('_', ' ').capitalize()} | {float(r['default_rate']):.2%} | {m(float(r['loss']))} | {float(r['loss_rate']):.3%} |")
    out += ["", "### Ranking power, one quarter ahead, out of time", "", "| Test | Loans | Loan-quarters | Defaults | AUC logit | AUC LightGBM |", "|---|---|---:|---:|---:|---:|"]
    for t in "AB":
        g = {(r["model"], r["period"]): r for r in rows(f"test{t}_discrimination.csv")}
        for p in ("all", "up to date"):
            a, b = g["logit", p], g["lightgbm", p]
            out.append(f"| {t} | {p.capitalize()} | {int(a['n']):,} | {int(a['n_defaults']):,} | {float(a['auc']):.3f} | {float(b['auc']):.3f} |")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    p = ROOT / "README.md"
    s = p.read_text(encoding="utf-8")
    a, b = s.index(START) + len(START), s.index(END)
    p.write_text(s[:a] + "\n" + "\n".join([*(section(t) for t in "AB"), cycle(), extras()]) + s[b:], encoding="utf-8", newline="\n")
