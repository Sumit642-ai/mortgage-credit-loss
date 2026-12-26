"""Write docs/model_document, docs/validation_report (.md, .pdf), the figures
and data/derived/findings.csv. Every figure is read from data/derived.

    python scripts/build_reports.py [--no-pdf]
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import markdown  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import reserve as R  # noqa: E402
from src.lgd import WORKOUT_Q  # noqa: E402

D, DOCS = ROOT / "data" / "derived", ROOT / "docs"
BLUE, ORANGE, AQUA, YELLOW, RED, GREY = "#257de0", "#f47230", "#00b894", "#f2a600", "#ec4647", "#666666"

csv = lambda n: pl.read_csv(D / n, infer_schema_length=None)
js = lambda n: json.loads((D / n).read_text())


def m(x: float) -> str:
    s, a = "-" if x < 0 else "", abs(x)
    return f"{s}${a / 1e9:,.1f}bn" if a >= 1e9 else f"{s}${a / 1e6:,.1f}M"


def table(head: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] + ["---:"] * (len(head) - 1)) + "|"]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


# ---------- numbers ----------
T, S, DISC, CAL, PSI = {}, {}, {}, {}, {}
for t in "AB":
    T[t] = js(f"test{t}_facts.json")
    S[t] = {r["run"]: r for r in csv(f"test{t}_summary.csv").iter_rows(named=True)}
    DISC[t] = {(r["model"], r["period"]): r for r in csv(f"test{t}_discrimination.csv").iter_rows(named=True)}
    CAL[t], PSI[t] = csv(f"test{t}_calibration.csv"), csv(f"test{t}_psi.csv")
RES = {q: js(f"reserves_{q}.json") for q in ("2006Q4", "2019Q4", "2025Q4")}
STAGE = {q: list(csv(f"ifrs9_{q}.csv").iter_rows(named=True)) for q in RES}
STR = {(r["version"], r["scenario"]): r for r in csv("stress_summary.csv").iter_rows(named=True)}
FULL, EXC = list(dict.fromkeys(k[0] for k in STR))
SENS = csv("reserve_sensitivity.csv").sort("change")
SENSV = dict(zip(SENS["shock"], SENS["change"]))
DQ = csv("dq_report.csv").group_by("check", maintain_order=True).agg(pl.col("n_bad").sum(), pl.col("n_total").sum())
REC = csv("panel_reconciliation.csv").drop("vintage").sum().row(0, named=True)
A, B = T["A"], T["B"]
FACT = js("data_facts.json")
W = csv("walkforward.csv")
WY = {r["year"]: r for r in W.iter_rows(named=True)}
SIG, OV = csv("overlay_signals.csv"), {(r["frozen"], r["year"]): r for r in csv("overlay_reserves.csv").iter_rows(named=True)}
TRIG = {"defaults": "Defaults above 1.25x forecast, two quarters running", "severity": "Loss per liquidation more than 25% off", "liquidation": "Liquidation rate more than 25% off",
        "outside_range": "Over 1% of balance above the training LTV range", "macro_drift": "Macro PSI above 0.25", "forbearance": "Over 10% of defaults in payment relief"}
seg = lambda t, s, b: csv(f"test{t}_segments.csv").filter(pl.col("segment") == s, pl.col("band") == b).row(0, named=True)
coef = lambda t, f, o="default", mod="current": csv(f"test{t}_coefficients.csv").filter(
    pl.col("feature") == f, pl.col("outcome") == o, pl.col("model") == mod).row(0, named=True)


# ---------- figures ----------
def ax_style(ax, title, pct=None):
    ax.set_title(title, loc="left", fontsize=11, color="#191919")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.grid(axis="y", color="#e7e7e7", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=GREY, length=0, labelsize=8)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(DOCS / "figures" / f"{name}.png", dpi=160)
    plt.close(fig)


def figures():
    (DOCS / "figures").mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for c, lab, col in (("loss_Actual", "Actual", BLUE), ("loss_R2", "Reserve, flat forecast", ORANGE)):
        axes[0].plot(W["year"], W[c] / 1e6, color=col, lw=2, label=lab)
    ax_style(axes[0], "Reserve and five-year loss, by freeze year ($M)"); axes[0].set_ylim(0); axes[0].legend(frameon=False, fontsize=8)
    for c, lab, col in (("crisis_lgd_actual", "Actual", BLUE), ("crisis_lgd_model", "Model frozen that year", ORANGE)):
        axes[1].plot(W["year"], W[c] * 100, color=col, lw=2, label=lab)
    ax_style(axes[1], "Loss rate on the 2007-2011 defaults, %"); axes[1].set_ylim(0); axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.set_xticks(range(2004, 2020, 3)); ax.set_xlabel("Frozen at the end of", fontsize=8, color="#666666")
    save(fig, "walkforward")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, t, name in zip(axes, "AB", ("2008 test", "COVID test")):
        q = csv(f"test{t}_quarters.csv")
        for c, lab, col in (("actual_defaults", "Actual", BLUE), ("defaults_R3", "Model, actual economy", AQUA), ("defaults_R2", "Model, flat forecast", ORANGE)):
            ax.plot(q["quarter"], q[c], color=col, lw=2, label=lab)
        ax_style(ax, f"{name}: defaults per quarter")
        ax.set_xticks(range(0, 20, 4)); ax.set_ylim(0)
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, "defaults")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, t, name in zip(axes, "AB", ("2008 test", "COVID test")):
        f = T[t]; exp = S[t]["R2"]["loss"]
        parts = [f["forecast_error"], f["model_error_default_part"], f["model_error_lgd_part"]]
        x0, labels = exp, ["Reserved", "Forecast", "Defaults", "Loss per\ndefault", "Actual"]
        ax.bar(0, exp / 1e6, color=GREY, width=.6)
        tops = [exp]
        for i, p in enumerate(parts, 1):
            ax.bar(i, p / 1e6, bottom=x0 / 1e6, color=RED if p > 0 else BLUE, width=.6)
            tops.append(max(x0, x0 + p)); x0 += p
        ax.bar(4, x0 / 1e6, color=GREY, width=.6); tops.append(x0)
        for i, (h, v) in enumerate(zip(tops, [exp, *parts, x0])):
            ax.text(i, h / 1e6, m(v), ha="center", va="bottom", fontsize=8, color="#191919")
        ax.set_xticks(range(5), labels)
        ax_style(ax, f"{name}: reserve to actual loss ($M)")
        ax.set_ylim(0, max(tops) / 1e6 * 1.12)
    save(fig, "gap")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, t, name in zip(axes, "AB", ("2008 test", "COVID test")):
        c = CAL[t].filter(pl.col("model") == "logit")
        for k, col in (("actual", BLUE), ("predicted", ORANGE)):
            ax.plot(c["grade"], c[k] * 100, color=col, lw=2, marker="o", ms=5, label=k.capitalize())
        ax.set_yscale("log"); ax.set_xticks(range(1, 11)); ax.set_xlabel("Risk grade", fontsize=8, color=GREY)
        ax_style(ax, f"{name}: quarterly default rate, % (log scale)")
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, "calibration")
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.barh(SENS["shock"].to_list(), SENS["change"] * 100, color=[BLUE if c < 0 else RED for c in SENS["change"]], height=.55)
    for i, c in enumerate(SENS["change"]):
        ax.text(c * 100, i, f" {c:+.1%} ", va="center", ha="left" if c > 0 else "right", fontsize=8, color="#191919")
    ax_style(ax, "Change in 2025Q4 CECL reserve, %"); ax.grid(False); ax.margins(x=.15)
    save(fig, "sensitivity")


# ---------- shared tables ----------
RUNLAB = {"R1": "R1 Historical average", "R2": "R2 Model, flat forecast", "R2_trend": "R2 variant, trend house prices",
          "R3": "R3 Model, actual economy", "R2_struct": "R2 with structural LGD*", "R3_struct": "R3 with structural LGD*", "Actual": "Actual"}


def outcome_table(t):
    return table(["Run", "Defaults", "Default rate", "Loss", "Loss rate", "Multiple of actual"],
                 [[l, f"{S[t][k]['defaults']:,.0f}", f"{S[t][k]['default_rate']:.2%}", m(S[t][k]["loss"]), f"{S[t][k]['loss_rate']:.3%}",
                   f"{S[t][k]['loss_vs_actual']:.2f}x"] for k, l in RUNLAB.items()])


def gap_text(t):
    f = T[t]; g = f["total_gap"]
    return (f"The gap (actual minus R2) is {m(g)}. Forecast error is {m(f['forecast_error'])} ({f['forecast_error'] / g:.0%}) and model error is "
            f"{m(f['model_error'])} ({f['model_error'] / g:.0%}). Model error splits into {m(f['model_error_default_part'])} from the number and mix of defaults and "
            f"{m(f['model_error_lgd_part'])} from loss given default.")


def stress_table():
    return table(["Model fitted on", "Scenario", "Default rate", "Loss", "Loss rate", "Lifetime loss at start", "Left after 13 quarters"],
                 [[v, s.replace("_", " "), f"{r['default_rate']:.2%}", m(r["loss"]), f"{r['loss_rate']:.3%}", m(r["lifetime_loss_at_start"]), m(r["lifetime_loss_left_at_end"])]
                  for (v, s), r in STR.items()])


def reserve_table():
    return table(["Book", "Balance", "CECL reserve", "CECL / balance", "IFRS 9 reserve", "IFRS 9 / balance"],
                 [[q, m(r["upb"]), m(r["cecl_undiscounted"]), f"{r['cecl_coverage']:.3%}", m(r["ifrs9_reserve"]), f"{r['ifrs9_coverage']:.3%}"] for q, r in RES.items()])


def stage_table():
    return table(["Book", "Stage", "Loans", "Balance", "Reserve", "Coverage"],
                 [[q, r["stage"], f"{r['loans']:,}", m(r["upb"]), m(r["reserve"]), f"{r['coverage']:.3%}"] for q in RES for r in STAGE[q]])


def disc_table(t):
    ks = [k for k in DISC[t] if k[0] == "logit"]
    return table(["Period", "Loan-quarters", "Defaults", "AUC logit", "AUC LightGBM", "KS logit", "Predicted rate", "Actual rate"],
                 [[p, f"{DISC[t]['logit', p]['n']:,}", f"{DISC[t]['logit', p]['n_defaults']:,}", f"{DISC[t]['logit', p]['auc']:.3f}", f"{DISC[t]['lightgbm', p]['auc']:.3f}",
                   f"{DISC[t]['logit', p]['ks']:.3f}", f"{DISC[t]['logit', p]['predicted_rate']:.3%}", f"{DISC[t]['logit', p]['actual_rate']:.3%}"] for _, p in ks])


def cal_table(t):
    c = CAL[t].filter(pl.col("model") == "logit")
    return table(["Grade", "Loan-quarters", "Defaults", "Predicted", "Actual", "Jeffreys"],
                 [[r["grade"], f"{r['n']:,}", f"{r['n_defaults']:,}", f"{r['predicted']:.4%}", f"{r['actual']:.4%}", r["light"].capitalize()] for r in c.iter_rows(named=True)])


def psi_table(t):
    p = PSI[t].pivot(on="quarter", index="feature", values="psi")
    return table(["Feature", *p.columns[1:]], [[r[0], *(f"{v:.2f}" for v in r[1:])] for r in p.iter_rows()])


def first_fired(frozen: int, t: str) -> str:
    d = SIG.filter(pl.col("frozen") == frozen, pl.col(f"t_{t}"))["quarter"]
    return d[0] if len(d) else "never"


def fired(frozen: int, t: str) -> str:
    d = SIG.filter(pl.col("frozen") == frozen)[f"t_{t}"]
    return f"{int(d.sum())} of {len(d)}"


def walk_table() -> str:
    return table(["Frozen at end of", "Loans", "Reserve", "With actual economy", "Actual five-year loss", "Reserve / actual"],
                 [[r["year"], f"{r['book_loans']:,}", m(r["loss_R2"]), m(r["loss_R3"]), m(r["loss_Actual"]), f"{r['coverage']:.2f}x"] for r in WY.values()])


def walk_text() -> str:
    years = lambda e: W.filter(e)["year"].to_list()
    ok, low, high = years(pl.col("in_range")), years(pl.col("coverage") < 0.5), years(pl.col("coverage") > 2)
    # The wording below holds only for this shape of result.
    assert len(ok) == 1 and max(low) < ok[0] < min(high)
    y, peak = ok[0], W.sort("loss_Actual")["year"][-1]
    return f"""The unchanged model is refitted at every year-end from 2004 to 2019 and its reserve compared with the next five years. A reserve counts as in range between half and twice the actual loss; that rule was set before the runs, when only the 2006 and 2019 results were known.

{walk_table()}

**The model would have caught 2008 only after it happened.** The reserve was below half of the loss at every freeze from {low[0]} to {low[-1]}. It was in range once, at the end of {y}, and more than twice the loss at every freeze from {high[0]}. The one good year is where a rising reserve crosses falling losses, so it is not evidence of skill. The largest five-year loss followed {peak} ({m(WY[peak]['loss_Actual'])}), when the reserve was {m(WY[peak]['loss_R2'])}.

**Learning was slow.** Applied to the loans that defaulted in 2007-2011, the {A['asof'][:4]} model gives a loss rate of {WY[2006]['crisis_lgd_model']:.1%}, the 2010 model {WY[2010]['crisis_lgd_model']:.1%} and the 2019 model {WY[2019]['crisis_lgd_model']:.1%}. The outcome was {WY[2006]['crisis_lgd_actual']:.1%}. A default must be eight quarters old before it trains the model, and the average keeps calm years in it.

**It was slow to let go.** The reserve stayed high while losses fell, and by 2019 it was {WY[2019]['coverage']:.0f} times the outcome. A reserve that is too low before a crisis and too high after it adds to the cycle.

Neighbouring years share loans and four of their five outcome years, so these are not {len(WY)} independent tests. Defaults from the latest years can still produce losses.

![Year by year](figures/walkforward.png)"""


def overlay_text() -> str:
    names = {2006: "Crisis (2006)", 2012: "Calm (2012)", 2019: "COVID (2019)"}
    t1 = table(["Trigger", *[f"First fired: {n}" for n in names.values()], "Quarters fired: calm"],
               [[lab, *[first_fired(y, t) for y in names], fired(2012, t)] for t, lab in TRIG.items()])
    t2 = table(["Model frozen", "Reserve at end of", "Frozen model", "Multiplier", "With overlay", "Refitted model", "Actual loss"],
               [[f, y, m(r["loss_frozen"]), f"{r['multiplier']:.2f}x", m(r["loss_overlay"]), m(r["loss_refit"]), m(r["loss_Actual"])] for (f, y), r in OV.items()])
    g = lambda y, c: OV[2006, y][c] / OV[2006, y]["loss_Actual"]
    better = [y for y in range(2006, 2012) if abs(OV[2006, y]["loss_overlay"] - OV[2006, y]["loss_Actual"]) < abs(OV[2006, y]["loss_refit"] - OV[2006, y]["loss_Actual"])]
    assert better == [2006, 2007, 2008, 2009]
    assert SIG.filter(pl.col('frozen') == 2006, pl.col('quarter') >= '2007Q4')['t_severity'].all()
    return f"""Six triggers watch a frozen model every quarter, using only what was known by then. When a trigger that measures size fires, the reserve is multiplied by the observed error, held between 0.2x and 5x. The rules were written after Tests A and B and the year-by-year test were known, but before this test was run, and were not changed afterwards.

{t1}

{t2}

**The overlay was faster than refitting, but not fast enough.** At the end of 2008 it covered {g(2008, 'loss_overlay'):.0%} of the coming loss against {g(2008, 'loss_refit'):.0%} for a refitted model, and at the end of 2009 {g(2009, 'loss_overlay'):.0%} against {g(2009, 'loss_refit'):.0%}. At the end of 2007, before the worst losses, it covered only {g(2007, 'loss_overlay'):.0%}. In 2010 and 2011 it overshot by more than refitting did.

**What gave warning.** The liquidation rate was already off at the freeze date. Loss per liquidation fired once in {first_fired(2006, 'severity')} and then in every quarter from 2007Q4; the LTV range fired from {first_fired(2006, 'outside_range')}. The default count, the usual measure, fired only in {first_fired(2006, 'defaults')}.

**One trigger is useless as designed.** Macro PSI fired in {fired(2012, 'macro_drift')} quarters of the calm period, so it cannot tell a crisis from a normal year. All loans in a state share one macro value, which makes its PSI large in any year.

**In calm years the overlay did little harm and no good.** It left a reserve that was already too high almost unchanged. The default trigger looks only for too many defaults, so it cannot release a reserve.

For COVID, only the freeze date can be scored, because later five-year outcomes are not complete. There the overlay cut the reserve to {m(OV[2019, 2019]['loss_overlay'])}, still {OV[2019, 2019]['loss_overlay'] / OV[2019, 2019]['loss_Actual']:.1f} times the outcome."""


def findings() -> list[tuple]:
    r3a, up = S["A"]["R3"], DISC["B"]["logit", "2020"]
    sa = STR[FULL, "severely_adverse"]
    return [
        ("F1", "High", "Loss given default fails in a downturn",
         f"On the loans that really defaulted in 2007-2011 the model expects a loss of {A['model_lgd_on_actual_defaults']:.1%} of balance; the outcome was {A['actual_lgd']:.1%} ({A['liquidations']:,} liquidations). This is {A['model_error_lgd_part'] / A['total_gap']:.0%} of the whole reserve gap.",
         "Do not use the statistical LGD for stress or reserves without a documented downturn floor. Build a downturn LGD on crisis-era data and test it on a period it has not seen."),
        ("F2", "High", "The model is used outside the range of its data",
         f"To 2006Q4 the panel holds {FACT['underwater_train_2006']:,} loan-quarters above 100% mark-to-market LTV, with {FACT['underwater_train_2006_defaults']} defaults. In 2007-2011 there were {FACT['underwater_2007_2011']:,} with {FACT['underwater_2007_2011_defaults']:,} defaults. Every prediction for underwater loans was an extrapolation.",
         "Report the share of the book outside the training range with every run. Require an overlay when it is material."),
        ("F3", "High", "Payment pauses are treated as failed loans",
         f"In 2020-2024 there were {S['B']['Actual']['defaults']:,.0f} defaults but only {B['liquidations']:,} liquidations; {B['defaults_in_forbearance_or_disaster']:,} defaults carried a forbearance or disaster flag. Expected losses were {S['B']['R2']['loss_vs_actual']:.0f}x the outcome.",
         "Model forborne loans separately. Until then use a management overlay with an owner, a rationale and an expiry date."),
        ("F4", "High", "Default counts are too low in both crises",
         f"With the actual economy the model finds {r3a['defaults']:,.0f} of {S['A']['Actual']['defaults']:,.0f} defaults in Test A and {S['B']['R3']['defaults']:,.0f} of {S['B']['Actual']['defaults']:,.0f} in Test B. In 2020 the predicted quarterly rate was {up['predicted_rate']:.2%} against {up['actual_rate']:.2%} ({up['n_defaults']:,} defaults).",
         "Add origination-quality drivers for 2005-2007 vintages and test non-linear unemployment effects. Recalibrate each year."),
        ("F12", "High", "Reserves lag the credit cycle",
         f"Refitted every year from 2004 to 2019, the reserve was within half to twice the actual five-year loss in {int(W['in_range'].sum())} of {W.height} years. It covered {WY[2007]['coverage']:.0%} of the loss at the end of 2007 and was {WY[2012]['coverage']:.1f} times the loss at the end of 2012.",
         "Do not rely on refitting to catch a turn. Pair the model with forward-looking downturn scenarios and an overlay that has rules for both raising and releasing it."),
        ("F13", "Medium", "The macro drift trigger always fires",
         f"Macro PSI above 0.25 fired in {fired(2012, 'macro_drift')} quarters of a calm period as well as in both crises.",
         "Replace it with a test of each state's macro values against their own long-run range."),
        ("F14", "Medium", "Loan age is extrapolated beyond the data",
         f"The model frozen in 2005 learned its slope for loans older than six years from {FACT['old_loans_2005']['loan_quarters']:,} loan-quarters with {FACT['old_loans_2005']['defaults']} defaults. The slope is {FACT['old_loans_2005']['slope']:+.2f} per year of age (standard error {FACT['old_loans_2005']['se']:.2f}), against {FACT['old_loans_2006']['slope']:+.2f} one year later. It forecast {WY[2005]['defaults_R2']:,.0f} defaults; {WY[2005]['defaults_Actual']:,.0f} happened.",
         "Hold the age effect flat beyond the oldest age with enough defaults, and record that age with every fit."),
        ("F5", "Medium", "Prepayments are over-predicted when rates fall and credit is tight",
         f"In Test A with the actual economy the model expects {A['prepaid_R3']:,.0f} payoffs; {A['actual_prepaid']:,} happened. Loans that leave on paper cannot default, so losses are understated.",
         "Add burnout and a lending-standards or refinance-eligibility driver."),
        ("F6", "Medium", "Macro inputs drift far outside the training range",
         f"PSI on the 4-quarter house price change was {PSI['A'].filter(pl.col('feature') == 'hpi_chg_4q')['psi'][0]:.1f} at the 2006Q4 freeze date, against a red threshold of 0.25, while credit score and DTI stayed green.",
         "Report macro drift beside borrower drift, but not as an alarm on its own: it also fires in calm years."),
        ("F7", "Medium", "Cured loans fall outside the default model",
         f"The model is built on loans that have never defaulted. At 2025Q4, {RES['2025Q4']['cured_loans_outside_scope']:,} loans ({m(RES['2025Q4']['cured_upb'])}) had defaulted before and were no longer 90 days late. They carry no reserve here.",
         "Build a re-default model and hold these loans in stage 2."),
        ("F11", "Medium", "The reserve barely responds to unemployment",
         f"One extra point of unemployment moves the 2025Q4 CECL reserve by {SENSV['Unemployment +1 pt']:+.1%}; house prices 10% lower move it by {SENSV['House prices -10%']:+.1%}. The input is a four-quarter change, so the effect fades after a year and reverses when unemployment returns to average.",
         "Test the level of unemployment beside its change. Until then do not use the model for unemployment-led scenarios."),
        ("F8", "Medium", "The sample is not a portfolio",
         "The data holds 50,000 loans per full origination year whatever the year's volume, so dollar totals describe the sample only.",
         "Apply origination-volume weights before quoting portfolio dollars. Rates within one origination year are unaffected."),
        ("F9", "Low", "The relative stage 2 test does very little",
         f"The {R.SICR_RATIO}x PD ratio moves {RES['2025Q4']['ifrs9_stage2_ratio_only']:,} loans at 2025Q4 beyond the {RES['2025Q4']['ifrs9_stage2_30dpd']:,} caught by the 30-day backstop.",
         "Calibrate the threshold. A test that rarely fires before delinquency gives no early warning."),
        ("F10", "Low", "Some losses are not disclosed",
         f"{A['loss_undisclosed_loans']:,} liquidated loans in Test A have no published loss, mostly defect settlements, and count as zero. At average severity actual losses would be {m(A['actual_loss_if_undisclosed_at_mean_severity'])}, not {m(S['A']['Actual']['loss'])}.",
         "Keep reporting both figures. The conclusion does not change."),
    ]


REFS = """- FASB ASC Topic 326, *Financial Instruments: Credit Losses* (CECL).
- IFRS 9 *Financial Instruments*, section 5.5, impairment.
- Federal Reserve SR 26-2, FDIC and OCC, *Supervisory Guidance on Model Risk Management*, 17 April 2026. It supersedes SR 11-7 (2011).
- Freddie Mac, *Single-Family Loan-Level Dataset General User Guide*, Release 48, October 2026, and the July 2026 file layout.
- Federal Reserve, *2026 Stress Test Scenarios*, February 2026.
- FRED, Federal Reserve Bank of St. Louis: FHFA all-transactions house price indexes, BLS state unemployment rates, Freddie Mac 30-year mortgage rate."""


def numbered(rows):
    """IDs follow the order of the list, highest rating first."""
    rank = {"High": 0, "Medium": 1, "Low": 2}
    return [(f"F{i}", *r[1:]) for i, r in enumerate(sorted(rows, key=lambda r: rank[r[1]]), 1)]


def ref(title: str) -> str:
    """Current ID of a finding, so that text keeps pointing at the right one."""
    return next(r[0] for r in numbered(findings()) if r[2].startswith(title))


def model_document() -> str:
    c = {k: coef("B", k) for k in ("fico_lt660", "ltv_60_80", "ltv_gt80", "unemp_chg", "hpi_chg", "dti_10", "one_borrower", "harp")}
    row = lambda n, k, u: [n, u] + [f"{coef(t, k)['coef']:+.2f} ({coef(t, k)['se']:.2f})" for t in "AB"]
    lg = {t: {r["feature"]: r for r in csv(f"test{t}_lgd.csv").iter_rows(named=True)} for t in "AB"}
    ra, rb = A["structural_ratios"], B["structural_ratios"]
    return f"""# Mortgage credit-loss engine: model document

## 1. Purpose and scope

This model estimates expected credit losses on US residential mortgages. It produces lifetime losses for CECL (ASC 326), staged losses for IFRS 9, and stressed losses under Federal Reserve scenarios. Its main purpose is a test: if the model had been frozen before each of the last two crises, how close would its reserve have come to the losses that followed?

**The short answer.** Frozen in December 2006, the model reserved {m(S['A']['R2']['loss'])} for the next five years on a {m(A['book_upb'])} book. Loans that defaulted in those five years lost {m(S['A']['Actual']['loss'])}. Frozen in December 2019, it expected {m(S['B']['R2']['loss'])} and the outcome was {m(S['B']['Actual']['loss'])}.

**Intended use.** Research and education. The model is not approved for setting reserves, pricing or capital. Section 9 lists the restrictions.

## 2. Data

**Loans.** Freddie Mac Single-Family Loan-Level Dataset, sample files, originations from 1999 to June 2026 with performance to June 2026: {REC['loans_in_orig']:,} loans and {REC['perf_rows']:,} loan-months. The standard dataset holds fully amortising, fixed-rate, full-documentation loans. It leaves out adjustable-rate, interest-only, low-documentation and government-insured loans.

**Macro.** State house prices (FHFA all-transactions index), state unemployment (BLS) and the national 30-year mortgage rate, all from FRED and averaged to quarters. Puerto Rico, Guam and the Virgin Islands use national series.

**Loan-quarter panel.** Monthly records are reduced to one row per loan per quarter-end, {REC['panel_rows']:,} rows. A loan leaves the panel at its first default, payoff or other exit. Of {REC['defaults_in_raw']:,} first defaults in the raw files, {REC['defaults_in_panel']:,} appear in the panel; the other {REC['defaults_not_in_panel']} had no usable earlier quarter-end.

**Data-quality gate.** Every build runs 23 checks on each origination year and stops on a failure. No check failed. The unit tests plant 18 kinds of fault and confirm each one is caught.

**A placeholder found in the data.** {FACT['fico_300']} loans have a credit score of exactly 300 and only {FACT['fico_301']} has 301. The user guide does not describe this. The pattern points to a placeholder, so the model treats scores of 300 or below as missing.

## 3. Definitions

{table(["Term", "Definition"], [
    ["Default", "First month 90 or more days past due, or REO acquisition, or zero-balance code 02 (third-party sale), 03 (short sale or charge-off), 09 (REO disposition) or 15 (whole loan sale). First default only."],
    ["Prepayment", "Zero-balance code 01 with no earlier default. A competing risk, not censoring."],
    ["Censored", "Code 16 (reperforming securitisation), code 96 (defect), or the end of the data."],
    ["Mark-to-market LTV", "Current balance / (original value x state HPI now / state HPI at origination)."],
    ["Loss", "Freddie Mac's Actual Loss: balance removed + net sale proceeds + delinquent interest + expenses + recoveries, with proceeds and recoveries stored as negatives."],
    ["Exposure at default", "Scheduled balance. Accrued interest and costs are inside the loss, so they are not counted twice."]]).replace("---:", "---")}

## 4. Probability of default and prepayment

### 4.1 Form

A live loan is current, 30 days late or 60 days late. Each quarter it moves to one of five outcomes: current, 30 days, 60 days, default or prepay. Two multinomial logits give the probabilities, one for current loans and one for late loans.

Late loans default far more often than current ones, so payment status matters more than any other input. A model that simply held status fixed could not be projected for years. Making status a state solves this, and the lifetime probability follows by multiplying transitions:

    S(t) = S(t-1) x (1 - h_default(t) - h_prepay(t))
    marginal PD(t) = S(t-1) x h_default(t)

**Why prepayment competes with default.** A loan that has paid off can no longer default. Treating payoffs as censoring would assume those loans were still at risk and overstate lifetime losses.

### 4.2 Inputs

Credit score, mark-to-market LTV, loan age and refinance incentive enter as straight-line segments, so the slope can differ across the range. Others are DTI, occupancy, purpose, channel, first-time buyer, number of borrowers, mortgage insurance, term, loan size and the relief-refinance flag, with separate flags for missing score and missing DTI. Macro inputs are the four-quarter change in state unemployment and in state house prices, known at the start of the quarter being predicted.

### 4.3 Estimation

Fitting on every row is unnecessary because most rows are current loans staying current. The model uses all rare outcomes and a fixed fraction of common ones. In a multinomial logit this moves only the intercepts, by the log of the sampling rate, and the fit corrects for it. The draw is a fixed function of loan number and quarter, so results repeat exactly. The estimator is Newton's method; a unit test matches it to statsmodels.

### 4.4 Do the coefficients make sense?

Effect on the log-odds that a current loan defaults next quarter, relative to staying current (standard error in brackets):

{table(["Input", "Unit", "Frozen 2006Q4", "Frozen 2019Q4"], [
    row("Credit score below 660", "fico_lt660", "+100 points"), row("Credit score 660-740", "fico_660_740", "+100 points"),
    row("LTV between 60 and 80", "ltv_60_80", "+10 points"), row("LTV above 80", "ltv_gt80", "+10 points"),
    row("DTI", "dti_10", "+10 points"), row("Single borrower", "one_borrower", "yes"), row("Cash-out refinance", "cashout", "yes"),
    row("Unemployment, 4-quarter change", "unemp_chg", "+1 point"), row("House prices, 4-quarter change", "hpi_chg", "+10%")])}

Every sign is as expected: risk falls with credit score and rising house prices, and rises with LTV, debt burden and unemployment. Standard errors assume independent rows. The same loan appears in many quarters, so true uncertainty is larger.

## 5. Loss given default and exposure

### 5.1 Champion

Many loans that reach 90 days late recover without loss. LGD is therefore the probability of liquidation times severity on liquidation. The first is a logit and the second a fractional logit on severity capped at 200% of balance. Inputs are LTV at default, judicial foreclosure state, mortgage insurance, investor property and loan size.

Only defaults at least {WORKOUT_Q} quarters old at the freeze date are used, and only outcomes known by then. A liquidation after the freeze date counts as not liquidated. The 2006 model learns from {A['lgd_train_defaults']:,} defaults with {A['lgd_train_liquidations']:,} liquidations, the 2019 model from {B['lgd_train_defaults']:,} with {B['lgd_train_liquidations']:,}.

The 2006 severity model has a slope of {lg['A']['ltv_gt80']['severity']:+.2f} on LTV above 80, meaning almost no effect. Before 2007 nearly all defaulted loans above 80% LTV carried mortgage insurance, which hid the effect. The 2019 slope is {lg['B']['ltv_gt80']['severity']:+.2f}.

### 5.2 Structural challenger

This version replaces the severity curve with an identity: severity = 1 + costs - proceeds ratio / LTV - insurance recovery, floored at zero. From data to 2006 costs are {ra['cost']:.0%} of balance and net proceeds {ra['proceeds']:.0%} of the index-implied home value; from data to 2019, {rb['cost']:.0%} and {rb['proceeds']:.0%}. It was **added after the 2006 result was known**, so it is reported beside the headline and never as the headline.

### 5.3 Exposure

The level-payment balance at the start of the default quarter, from the current balance, note rate and remaining term.

## 6. Expected credit loss

Expected loss is the sum over quarters of marginal PD x LGD x balance.

**CECL.** Lifetime losses, undiscounted, on every loan that has not defaulted. The forecast covers {R.SUPPORTABLE_Q} quarters, returns in a straight line to each state's long-run average over {R.REVERSION_Q} quarters, then stays there. Long-run averages use only data to the reserve date. Mortgage rates are held flat.

**IFRS 9.** Losses are discounted at the note rate. Stage 1 holds 12-month losses and stage 2 lifetime losses. A loan enters stage 2 at 30 days past due, or when its 12-month PD is at least {R.SICR_RATIO} times the level expected at origination for a loan of that age. Stage 3 is 90 or more days past due.

**Scenarios.** Base ({R.WEIGHTS['base']:.0%}): prices and unemployment flat. Upside ({R.WEIGHTS['upside']:.0%}): each state's average price growth. Downside ({R.WEIGHTS['downside']:.0%}): prices {R.DOWN_HPI:.0%} and unemployment +{R.DOWN_UNEMP:.0f} points over {R.SUPPORTABLE_Q} quarters. The weights are judgement, set before any reserve was calculated.

{reserve_table()}

{stage_table()}

Two results stand out. The 2006 downside gives lifetime losses of {m(RES['2006Q4']['cecl_by_scenario']['downside'])}, only {RES['2006Q4']['cecl_by_scenario']['downside'] / S['A']['Actual']['loss']:.0%} of what the loans defaulting in 2007-2011 actually lost. A harsher scenario does not repair a model whose LGD barely responds to it. And IFRS 9 is lower than CECL at each date, mainly because it counts only 12 months of losses on healthy loans.

![Sensitivity](figures/sensitivity.png)

## 7. Outcomes analysis

### 7.1 Design

The model is frozen at date T. It is trained only on outcomes observed by T, then projects five years for every loan active at T. A row dated T has an outcome in T+1, so training filters on the outcome date. A unit test deletes all data after T and confirms the training set does not change.

- **R1** applies one historical default, prepayment and loss rate to every loan.
- **R2** holds house prices, unemployment and mortgage rates flat, which could have been assumed at the time.
- **R3** feeds in the economy that actually happened.

R2 to R3 is forecast error. R3 to actual is model error. Applying the model's LGD to the loans that really defaulted splits model error into a default part and an LGD part. The split depends on this order. Losses are undiscounted. "Actual" is the full disclosed loss, observed to June 2026, on loans that first defaulted inside the window.

### 7.2 Test A: 2008

{A['book_loans']:,} loans, {m(A['book_upb'])}, outcomes {A['window']}. Trained on {A['train_loan_quarters']:,} loan-quarters with {A['train_defaults']:,} defaults.

{outcome_table('A')}

\\* Added after the result was known.

{gap_text('A')} The sampling standard error of the actual loss is {m(A['actual_loss_se'])}, so chance cannot explain the gap.

![Gap](figures/gap.png)

**What went wrong.** The model expected {A['liquidation_rate_model']:.0%} of defaulted loans to be liquidated and {A['liquidation_rate_actual']:.0%} were. It expected severity of {A['severity_model']:.0%} and saw {A['severity_actual']:.0%}. Defaults were wrong by a factor of {S['A']['Actual']['defaults'] / S['A']['R3']['defaults']:.1f} even with the actual economy, and LGD by a factor of {A['actual_lgd'] / A['model_lgd_on_actual_defaults']:.0f}.

**Which loans.** Loans made in 2006 defaulted at {seg('A', 'vintage', '2006')['actual_defaults'] / seg('A', 'vintage', '2006')['loans']:.1%} ({seg('A', 'vintage', '2006')['loans']:,} loans) against {seg('A', 'vintage', '2006')['defaults_R3'] / seg('A', 'vintage', '2006')['loans']:.1%} in R3. Loans made in 2003 defaulted at {seg('A', 'vintage', '2003')['actual_defaults'] / seg('A', 'vintage', '2003')['loans']:.1%} ({seg('A', 'vintage', '2003')['loans']:,} loans) against {seg('A', 'vintage', '2003')['defaults_R3'] / seg('A', 'vintage', '2003')['loans']:.1%}. The model misses mainly the boom years, which suggests weaker lending that its inputs do not capture. The 2007 originations are not in the book because they did not exist at the freeze date.

### 7.3 Test B: COVID

{B['book_loans']:,} loans, {m(B['book_upb'])}, outcomes {B['window']}. Trained on {B['train_loan_quarters']:,} loan-quarters with {B['train_defaults']:,} defaults.

{outcome_table('B')}

\\* Added after the Test A result was known.

{gap_text('B')}

Here the two parts of model error have opposite signs. Defaults were {S['B']['Actual']['defaults'] / S['B']['R3']['defaults']:.1f} times the R3 forecast, yet only {B['liquidations']:,} of {S['B']['Actual']['defaults']:,.0f} were liquidated by June 2026 ({B['liquidation_rate_actual']:.1%}, against {B['liquidation_rate_model']:.0%} expected). Payment pauses turned missed payments into cures, and rising prices let borrowers sell or refinance. {B['defaults_in_forbearance_or_disaster']:,} of the defaults carried a forbearance or disaster flag. Some loans are still unresolved, so the final loss can rise.

Feeding in the actual economy lowered expected losses instead of raising them: the model weighs rising house prices and heavy refinancing more than the brief unemployment spike.

![Defaults](figures/defaults.png)

### 7.4 Every year from 2004 to 2019

{walk_text()}

### 7.5 Early warning and overlay

{overlay_text()}

## 8. Stress test

The book is every loan active at 2025Q4: {STR[FULL, 'baseline']['loans']:,} loans, {m(STR[FULL, 'baseline']['upb'])}. The Fed's 2026 scenarios run from 2026Q1 to 2029Q1. National paths are mapped to states with a beta: the slope of the state's four-quarter change on the national one, on history to 2025Q4.

{stress_table()}

{STRESS_TEXT}

## 9. Limitations and use restrictions

- **The book understates the crisis.** Freddie Mac loans are conforming and mostly prime. The worst 2008 losses were in subprime and private-label loans.
- **The sample is not a portfolio.** 50,000 loans are drawn from each full year. Quote rates, not dollar totals.
- **Not for stress use as it stands.** Test A shows that LGD fails outside its training range.
- **Macro data are revised.** The model sees today's version of history, not the first release.
- **State averages hide local falls.** Mark-to-market LTV assumes each home moved with its state.
- **Junior liens are missing.** LTV uses the first mortgage only.
- **Cured loans carry no reserve.** The PD model covers loans that have never defaulted.
- **Modification costs and reperforming-loan sales** are outside the loss definition.
- **Recent COVID-era defaults** may still produce losses.

## 10. Implementation and testing

Python, Polars and NumPy. Unit tests cover parsing, planted data faults, look-ahead, probability conservation, the estimator, LGD timing, reversion and scenario mapping. The README lists the command behind each result. Loan-level data is never committed.

## 11. References

{REFS}
"""


def validation_report() -> str:
    F = numbered(findings())
    n = {k: sum(f[1] == k for f in F) for k in ("High", "Medium", "Low")}
    da, db = DISC["A"], DISC["B"]
    red = lambda t: CAL[t].filter(pl.col("model") == "logit", pl.col("light") == "RED").height
    return f"""# Validation report: mortgage credit-loss engine

## 1. Conclusion

**Not approved for reserves or stress testing without overlays. Approved for research and for ranking loans by default risk.**

The default model ranks loans well out of time. The loss model does not survive a change of regime. Frozen before 2008 it reserved {S['A']['R2']['loss_vs_actual']:.0%} of the losses that followed; frozen before COVID it reserved {S['B']['R2']['loss_vs_actual']:.0f} times them. There are {len(F)} findings: {n['High']} high, {n['Medium']} medium and {n['Low']} low.

**Independence.** The same author built and validated this model. A bank would require independent challenge, so treat this report as a self-assessment.

**Framework.** The structure follows the components of validation in the interagency guidance SR 26-2 (April 2026), which replaced SR 11-7: conceptual soundness, outcomes analysis and ongoing monitoring.

## 2. Findings

{table(["ID", "Rating", "Finding", "Evidence", "Remediation"], [list(f) for f in F]).replace("---:", "---")}

## 3. Data quality

{REC['perf_rows']:,} loan-months on {REC['loans_in_orig']:,} loans, 23 checks in each of 28 origination years, no failures. Checks with any exceptions:

{table(["Check", "Exceptions", "Records", "Share"], [[r["check"], f"{r['n_bad']:,}", f"{r['n_total']:,}", f"{r['n_bad'] / r['n_total']:.4%}"] for r in DQ.iter_rows(named=True) if r["n_bad"]])}

Rebuilding the published loss from its components gave no difference above $1 on {DQ.filter(pl.col('check').str.starts_with('loss'))['n_total'][0]:,} loans. The panel keeps {REC['defaults_in_panel']:,} of {REC['defaults_in_raw']:,} raw defaults and {REC['prepays_in_panel']:,} of {REC['prepays_in_raw']:,} payoffs; most missing payoffs happened before a loan's first quarter-end.

The tolerances were set before the data was seen.

## 4. Conceptual soundness

**Supported.** Treating prepayment as a competing risk is right for a product where most loans end in payoff. Making delinquency a state is needed for multi-year projection. Coefficient signs are sensible in both fits. Splitting LGD into liquidation and severity reflects that most delinquent loans cure in normal times.

**Challenged.** The severity curve is purely statistical, so it learns no LTV effect when the data hides one ({ref('Loss given default')}). LTV above 80 is one straight line extended far beyond the 2006 data ({ref('The model is used outside')}). No input captures falling lending standards, and the model misses the 2005 and 2006 originations most ({ref('Default counts')}).

## 5. Discrimination

Scored on every live loan-quarter in the five years after each freeze date.

### Test A, 2007-2011

{disc_table('A')}

### Test B, 2020-2024

{disc_table('B')}

**Read the overall AUC with care.** Loans already late are easy to rank and lift it. For loans that were up to date the logit scores {da['logit', 'up to date']['auc']:.3f} in Test A ({da['logit', 'up to date']['n']:,} loan-quarters, {da['logit', 'up to date']['n_defaults']:,} defaults) and {db['logit', 'up to date']['auc']:.3f} in Test B ({db['logit', 'up to date']['n']:,}, {db['logit', 'up to date']['n_defaults']:,}).

**Champion or challenger.** LightGBM scores {da['lightgbm', 'all']['auc']:.3f} against {da['logit', 'all']['auc']:.3f} for the logit in Test A, and {db['lightgbm', 'all']['auc']:.3f} against {db['logit', 'all']['auc']:.3f} in Test B. {CHALLENGER_TEXT} LightGBM was not tuned, so this compares sensible defaults, not the best each method can do.

## 6. Calibration

This section predicts one quarter ahead with the economy known at the time, so it tests the PD model alone, without any long-range forecast.

![Calibration](figures/calibration.png)

### Test A

{cal_table('A')}

### Test B

{cal_table('B')}

The Jeffreys test asks how likely the true default rate is to lie at or below the prediction; red means under 1%. Test A has {red('A')} red grades and Test B {red('B')}. With samples this large, small misses are significant, and the test assumes independent defaults, which a crisis violates. Size matters more than colour here. In Test A the riskiest grade was predicted at {CAL['A'].filter(pl.col('model') == 'logit', pl.col('grade') == 10)['predicted'][0]:.2%} and came in at {CAL['A'].filter(pl.col('model') == 'logit', pl.col('grade') == 10)['actual'][0]:.2%}, a modest miss. In Test B every grade is too low, a real failure of level.

**What a Jeffreys test adds to AUC.** AUC only measures order. A model can rank perfectly and still reserve half of what is needed.

## 7. Stability

PSI against current loans in the last two years of training. Amber from 0.10, red from 0.25.

### Test A

{psi_table('A')}

### Test B

{psi_table('B')}

Borrower quality barely moved while the macro inputs left their training range ({ref('Macro inputs')}). Macro features are shared by every loan in a state, so their PSI is naturally high and thresholds built for borrower features are strict. The direction is still informative.

## 8. Outcomes analysis

{outcome_table('A')}

{gap_text('A')}

{outcome_table('B')}

{gap_text('B')}

\\* Structural LGD was added after Test A was known and is not independent evidence.

![Gap](figures/gap.png)

**Benchmark against no model.** In Test A the historical average gave {m(S['A']['R1']['loss'])}, slightly more than the model's {m(S['A']['R2']['loss'])}. For total losses the model added nothing over a constant rate. Its value was in ranking loans. In Test B the model ({m(S['B']['R2']['loss'])}) was closer than the average ({m(S['B']['R1']['loss'])}), though both were far too high.

### Every year from 2004 to 2019

{walk_text()}

## 9. Sensitivity

{table(["Shock to the 2025Q4 base path", "CECL reserve", "Change"], [[r["shock"], m(r["reserve"]), f"{r['change']:+.1%}"] for r in SENS.iter_rows(named=True)])}

Base reserve {m(SENS['base'][0])}. Lifetime losses are {m(RES['2025Q4']['cecl_by_scenario']['upside'])} in the upside and {m(RES['2025Q4']['cecl_by_scenario']['downside'])} in the downside.

## 10. Stress test review

{stress_table()}

{STRESS_TEXT}

## 11. Ongoing monitoring

{table(["Measure", "Frequency", "Trigger"], [["Predicted and actual default rate by grade", "Quarterly", "Actual above 1.25x predicted for two quarters"], ["Macro PSI", "Quarterly", "Above 0.25"], ["Share of balance above the training LTV range", "Quarterly", "Above 1% of balance"], ["Liquidation rate and severity against model", "Half-yearly", "Outside +/- 25%"], ["Share of defaults in forbearance", "Monthly", "Above 10%"], ["Up-to-date-loan AUC", "Yearly", "Fall of more than 0.05"]]).replace("---:", "---")}

The forbearance row is tested quarterly here; the AUC trigger has not been back-tested. The others have been:

### Did the triggers and the overlay work?

{overlay_text()}

## 12. References

{REFS}
"""


STRESS_TEXT = CHALLENGER_TEXT = ""


def narrative():
    global STRESS_TEXT, CHALLENGER_TEXT
    b, s, x = STR[FULL, "baseline"], STR[FULL, "severely_adverse"], STR[EXC, "severely_adverse"]
    act = S["A"]["Actual"]["loss_rate"]
    STRESS_TEXT = (
        f"Fitted on all history, the severely adverse scenario costs {m(s['loss'])}, or {s['loss_rate']:.3%} of balance, against {m(b['loss'])} ({b['loss_rate']:.3%}) in the baseline. "
        f"Lifetime losses at the start are {m(s['lifetime_loss_at_start'] - b['lifetime_loss_at_start'])} higher, which is the reserve build a bank would take if it moved from one scenario to the other. "
        f"Leaving out outcomes from 2020Q2 to 2021Q4, when payment pauses broke the link between delinquency and loss, gives {x['loss_rate']:.3%}.\n\n"
        f"**Sanity check.** The 2006 book actually lost {act:.2%}. The stressed loss rate is {s['loss_rate'] / act:.0%} of that. The two are not like for like: the 2025 book has a different mix of loans and more home equity, "
        f"and the scenario window is 13 quarters, not 20. But Test A also shows this kind of model understating a crisis, so the result should be read as a lower estimate and not as a worst case.")
    better = sum(DISC[t]["logit", "all"]["auc"] >= DISC[t]["lightgbm", "all"]["auc"] for t in "AB")
    CHALLENGER_TEXT = ("The more flexible model does not rank better in either test, and the logit is easier to explain, check and stress. The logit stays champion." if better == 2 else
                       "The results are mixed, and the logit is easier to explain, check and stress. The logit stays champion.")


CSS = """@page{size:A4;margin:18mm 16mm} body{font:10.5pt/1.5 'Segoe UI',sans-serif;color:#191919} h1{font-size:20pt;line-height:1.2}
h2{font-size:14pt;margin-top:22pt;border-bottom:1px solid #c2c2c2;padding-bottom:3pt} h3{font-size:11.5pt} h2,h3{break-after:avoid}
table{border-collapse:collapse;width:100%;font-size:8.5pt;margin:8pt 0} th,td{padding:3pt 5pt;border-bottom:1px solid #e7e7e7;vertical-align:top}
th{border-bottom:1px solid #666;text-align:left} tr{break-inside:avoid} img{width:100%} pre{background:#f9f9f9;padding:8pt;font-size:9pt}"""


def pdf(name: str) -> None:
    edge = next((p for p in (shutil.which("msedge"), shutil.which("google-chrome"), shutil.which("chromium"),
                             r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe") if p and Path(p).exists()), None)
    if not edge:
        print("no Edge or Chrome found: PDF skipped")
        return
    html = markdown.markdown((DOCS / f"{name}.md").read_text(encoding="utf-8"), extensions=["tables"])
    page = DOCS / f"_{name}.html"
    page.write_text(f"<!doctype html><meta charset=utf-8><title>{name}</title><style>{CSS}</style>{html}", encoding="utf-8")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        subprocess.run([edge, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={tmp}",
                        f"--print-to-pdf={DOCS / (name + '.pdf')}", page.as_uri()], check=True, capture_output=True, timeout=90)
    page.unlink()


if __name__ == "__main__":
    figures()
    narrative()
    pl.DataFrame(numbered(findings()), schema=["id", "rating", "finding", "evidence", "remediation"], orient="row").write_csv(D / "findings.csv")
    for name, text in (("model_document", model_document()), ("validation_report", validation_report())):
        (DOCS / f"{name}.md").write_text(text, encoding="utf-8", newline="\n")
        if "--no-pdf" not in sys.argv:
            pdf(name)
        print(name, len(text.split()), "words")
