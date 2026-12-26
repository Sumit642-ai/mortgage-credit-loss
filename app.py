"""Streamlit dashboard. Reads only the aggregate tables in data/derived.

    streamlit run app.py
"""
import json
from pathlib import Path

import plotly.graph_objects as go
import polars as pl
import streamlit as st

D = Path(__file__).parent / "data" / "derived"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
# One colour per run, everywhere in the app.
RUNS = {
    "Actual": ("Actual", "#257de0"),
    "R2": ("Model, flat forecast", "#f47230"),
    "R3": ("Model, actual economy", "#00b894"),
    "R1": ("Historical average", "#f2a600"),
}
SCEN = {"baseline": ("Fed baseline", "#257de0"), "severely_adverse": ("Fed severely adverse", "#f47230")}
RAMP = [[0, "#cce3fd"], [0.5, "#338ced"], [1, "#0e3d7e"]]
LIGHT = {"GREEN": "✅ Green", "AMBER": "⚠️ Amber", "RED": "⛔ Red"}

st.set_page_config("Would my model have caught 2008?", layout="wide")


@st.cache_data
def csv(name: str) -> pl.DataFrame:
    return pl.read_csv(D / name, infer_schema_length=None)


@st.cache_data
def js(name: str) -> dict:
    return json.loads((D / name).read_text())


def money(x: float) -> str:
    s, a = "-" if x < 0 else "", abs(x)
    return f"{s}${a / 1e9:,.1f}bn" if a >= 1e9 else f"{s}${a / 1e6:,.1f}M"


def style(fig: go.Figure, title: str, y: str = "", height: int = 380) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=INK)), height=height, plot_bgcolor="#fff", paper_bgcolor="#fff",
        font=dict(family='system-ui, -apple-system, "Segoe UI", sans-serif', color=MUTED, size=13),
        margin=dict(l=10, r=20, t=80, b=10), hovermode="x unified", bargap=0.3, bargroupgap=0.08,
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, font=dict(color=INK)))
    fig.update_xaxes(showgrid=False, linecolor="#c2c2c2")
    fig.update_yaxes(title=y, gridcolor=GRID, zeroline=False)
    return fig


def show(fig: go.Figure, table: pl.DataFrame) -> None:
    st.plotly_chart(fig, width="stretch")
    with st.expander("Show as table"):
        st.dataframe(table, width="stretch", hide_index=True)


ORDER = {b: i for i, b in enumerate(["<620", "620-659", "660-699", "700-739", "740+", "<=50", "50-60", "60-70", "70-80", "80-90", ">90",
                                     "current", "30 days", "60 days", "missing"])}


def in_order(df: pl.DataFrame) -> pl.DataFrame:
    """Bands from low to high; years keep their own order."""
    return df.sort(pl.col("band").replace_strict(ORDER, default=0, return_dtype=pl.Int32), "band")


def lines(df, x, series, prefix, title, y):
    fig = go.Figure()
    for k, (label, color) in series.items():
        fig.add_scatter(x=df[x], y=df[prefix.format(k)], name=label, mode="lines", line=dict(color=color, width=2))
    return style(fig, title, y)


def gap_chart(f: dict) -> go.Figure:
    exp, act = f["actual_loss"] - f["total_gap"], f["actual_loss"]
    fig = go.Figure(go.Waterfall(
        x=["Reserved", "Wrong forecast", "Number of defaults", "Loss per default", "Actually lost"],
        measure=["absolute", "relative", "relative", "relative", "total"],
        y=[exp, f["forecast_error"], f["model_error_default_part"], f["model_error_lgd_part"], act],
        text=[money(v) for v in (exp, f["forecast_error"], f["model_error_default_part"], f["model_error_lgd_part"], act)],
        textposition="outside", cliponaxis=False, textfont=dict(color=INK), connector=dict(line=dict(color="#c2c2c2", width=1)),
        increasing=dict(marker=dict(color="#ec4647")), decreasing=dict(marker=dict(color="#338ced")),
        totals=dict(marker=dict(color="#666666")), hovertemplate="%{x}: %{text}<extra></extra>"))
    fig.update_yaxes(tickprefix="$", tickformat="~s")
    fig.update_xaxes(ticklabelstandoff=14)
    return style(fig, "From what was reserved to what was lost", height=440).update_layout(showlegend=False, hovermode="closest")


def facts(t: str) -> dict:
    f = js(f"test{t}_facts.json")
    s = csv(f"test{t}_summary.csv")
    return f | {"actual_loss": s.filter(pl.col("run") == "Actual")["loss"][0]}


def replay(t: str, intro: str) -> None:
    f, s = facts(t), csv(f"test{t}_summary.csv")
    r = {x["run"]: x for x in s.iter_rows(named=True)}
    st.write(intro)
    st.caption(f"Book: {f['book_loans']:,} sampled loans, {money(f['book_upb'])}. Outcomes {f['window']}.")
    c = st.columns(4)
    c[0].metric("Expected losses", money(r["R2"]["loss"]))
    c[1].metric("Actual losses", money(r["Actual"]["loss"]))
    c[2].metric("Expected defaults", f"{r['R2']['defaults']:,.0f}")
    c[3].metric("Actual defaults", f"{r['Actual']['defaults']:,.0f}")
    show(gap_chart(f), pl.DataFrame({k: [f[k]] for k in ("total_gap", "forecast_error", "model_error_default_part", "model_error_lgd_part")}))
    a, b = st.columns(2)
    picked = a.multiselect("Compare", [v[0] for v in RUNS.values()], [v[0] for v in RUNS.values()], key=f"runs{t}")
    what = b.radio("Measure", ["Defaults", "Losses"], horizontal=True, key=f"what{t}")
    col = "defaults" if what == "Defaults" else "loss"
    runs = {k: v for k, v in RUNS.items() if v[0] in picked}
    q = csv(f"test{t}_quarters.csv").rename({"actual_defaults": "defaults_Actual", "actual_loss": "loss_Actual"})
    show(lines(q, "quarter", runs, col + "_{}", f"{what} by quarter of default", "Dollars" if col == "loss" else "Loans"), q)
    names = {"Origination year": "vintage", "Credit score": "fico", "Loan-to-value at start": "mtm_ltv", "Payment status at start": "delinquency"}
    pick = st.selectbox("Break down by", list(names), key=f"seg{t}")
    g = csv(f"test{t}_segments.csv").rename({"actual_defaults": "defaults_Actual", "actual_loss": "loss_Actual"}).filter(pl.col("segment") == names[pick])
    g = in_order(g)
    base = "upb" if col == "loss" else "loans"
    fig = go.Figure()
    for k, (label, color) in runs.items():
        fig.add_bar(x=g["band"], y=g[f"{col}_{k}"] / g[base], name=label, marker=dict(color=color, cornerradius=4))
    fig.update_yaxes(tickformat=".1%")
    fig.update_xaxes(type="category")
    show(style(fig, f"{'Loss' if col == 'loss' else 'Default'} rate by {pick.lower()}", "Share of balance" if col == "loss" else "Share of loans"), g)
    if g[f"{col}_Actual"].null_count() or q[f"{col}_Actual"].null_count():
        st.caption("Actual figures that rest on fewer than 10 loans are left blank, so no single loan can be identified.")


def overview() -> None:
    st.title("Would my model have caught 2008?")
    a = facts("A")
    exp = a["actual_loss"] - a["total_gap"]
    st.subheader(f"No. Frozen in December 2006, it reserved {money(exp)}. Those loans lost {money(a['actual_loss'])}.")
    st.write(f"{a['forecast_error'] / a['total_gap']:.0%} of the gap came from not foreseeing the economy; "
             f"{a['model_error'] / a['total_gap']:.0%} remained even when the model was given the true path of house prices and unemployment.")
    show(gap_chart(a), csv("testA_summary.csv"))
    st.info("Freddie Mac loans are conforming and mostly prime. The worst 2008 losses were in subprime and private-label loans, "
            "so this book understates the crisis. Dollar figures are for a sample of loans, not Freddie Mac's portfolio.")
    st.caption("Method, tests and limitations are in the project README and docs folder. Source: Freddie Mac Single-Family Loan-Level Dataset; "
               "FHFA, BLS and Freddie Mac series via FRED; Federal Reserve 2026 stress scenarios.")


def replay_2008() -> None:
    st.title("2008 replay")
    replay("A", "The model learns only from what was known by December 2006, then its book is followed through 2011.")


def replay_covid() -> None:
    st.title("COVID replay")
    f = facts("B")
    replay("B", "The same test, frozen in December 2019. More loans defaulted than expected, yet very little was lost.")
    st.write(f"Of {f['defaults_in_forbearance_or_disaster'] + 0:,} defaults flagged as forbearance or disaster relief, most were payments paused by "
             f"agreement. Only {f['liquidations']:,} of all defaulted loans had been liquidated by June 2026. A delinquency-based model cannot tell a paused "
             "payment from a failed one, which is the case for a documented management overlay. Some defaults are still open, so losses can rise.")


def year_by_year() -> None:
    st.title("Year by year")
    st.write("The same model, frozen at every year-end from 2004 to 2019. Each point compares its reserve with what those loans lost over the next five years.")
    w = csv("walkforward.csv").with_columns(pl.col("year").cast(pl.String))
    ok, low, high = (w.filter(e)["year"].to_list() for e in (pl.col("in_range"), pl.col("coverage") < 0.5, pl.col("coverage") > 2))
    c = st.columns(3)
    c[0].metric("Years far too low", len(low), help="Reserve below half of the actual loss")
    c[1].metric("Years in range", len(ok), help="Reserve between half and twice the actual loss: " + (", ".join(ok) or "none"))
    c[2].metric("Years far too high", len(high), help="Reserve above twice the actual loss")
    series = {"Actual": RUNS["Actual"], "R2": RUNS["R2"], "R3": RUNS["R3"]}
    fig = lines(w, "year", series, "loss_{}", "Reserve and actual five-year loss, by year the model was frozen", "Dollars")
    fig.update_xaxes(type="category", title="Frozen at the end of")
    show(fig, w.select("year", "book_loans", "loss_R2", "loss_R3", "loss_Actual", "coverage", "defaults_R2", "defaults_R3", "defaults_Actual"))
    fig = go.Figure()
    fig.add_scatter(x=w["year"], y=w["crisis_lgd_model"], name="Model frozen that year", mode="lines", line=dict(color="#f47230", width=2))
    fig.add_scatter(x=w["year"], y=w["crisis_lgd_actual"], name="Actual", mode="lines", line=dict(color="#257de0", width=2))
    fig.update_yaxes(tickformat=".0%", rangemode="tozero")
    fig.update_xaxes(type="category", title="Frozen at the end of")
    show(style(fig, "How long the model took to learn 2008: loss rate it gives the loans that defaulted in 2007-2011", "Share of balance"),
         w.select("year", "lgd_train_defaults", "lgd_train_liquidations", "crisis_lgd_model", "crisis_lgd_actual"))
    st.caption("Neighbouring points share loans and four of their five years, so they are not independent tests. In the second chart, models frozen from "
               "2008 on had already seen part of the crisis, so it measures learning and not forecasting. Defaults from recent years can still produce losses.")


def early_warning() -> None:
    st.title("Early warning")
    st.write("Six triggers watch a frozen model every quarter, using only what was known then. When one that measures size fires, the reserve is scaled by the error seen so far.")
    names = {"Crisis (frozen 2006)": 2006, "Calm years (frozen 2012)": 2012, "COVID (frozen 2019)": 2019}
    y = names[st.radio("Period", list(names), horizontal=True)]
    s = csv("overlay_signals.csv").filter(pl.col("frozen") == y)
    o = csv("overlay_reserves.csv").filter(pl.col("frozen") == y).with_columns(pl.col("year").cast(pl.String))
    if o.height > 1:
        fig = lines(o, "year", {"Actual": RUNS["Actual"], "refit": ("Refitted model", "#f47230"), "overlay": ("Frozen model with overlay", "#00b894"),
                                "frozen": ("Frozen model", "#f2a600")}, "loss_{}", "Reserve at each year-end and the five-year loss that followed", "Dollars")
        fig.update_xaxes(type="category", title="At the end of")
        show(fig, o)
    else:
        r = o.row(0, named=True)
        c = st.columns(3)
        c[0].metric("Reserve at the end of 2019", money(r["loss_frozen"]))
        c[1].metric("With overlay", money(r["loss_overlay"]))
        c[2].metric("Actually lost", money(r["loss_Actual"]))
        st.caption("Later year-ends cannot be scored yet, because their five years are not complete.")
    labels = {"t_macro_drift": "Macro drift", "t_liquidation": "Liquidation rate", "t_severity": "Loss per liquidation", "t_outside_range": "LTV outside training range",
              "t_defaults": "Too many defaults", "t_forbearance": "Payment relief"}
    z = [[int(v) for v in s[c]] for c in labels]
    fig = go.Figure(go.Heatmap(z=z, x=s["quarter"], y=list(labels.values()), colorscale=[[0, "#efefef"], [1, "#ec4647"]], zmin=0, zmax=1, showscale=False, xgap=2, ygap=2,
                               text=[["Fired" if v else "Quiet" for v in r] for r in z], hovertemplate="%{y}, %{x}: %{text}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    show(style(fig, "When each trigger fired (red)", height=340).update_layout(hovermode="closest"), s)
    st.caption("Macro drift fires in calm years too, so it is not a useful alarm. The rules were set before this test was run, but after the 2008 and COVID results were known.")


def reserves() -> None:
    st.title("Reserves")
    d = st.radio("Reserve date", ["2006Q4", "2019Q4", "2025Q4"], index=2, horizontal=True)
    f, s = js(f"reserves_{d}.json"), csv(f"ifrs9_{d}.csv")
    c = st.columns(4)
    c[0].metric("Balance", money(f["upb"]))
    c[1].metric("CECL reserve", money(f["cecl_undiscounted"]), help="Lifetime expected loss, undiscounted")
    c[2].metric("CECL reserve / balance", f"{f['cecl_coverage']:.2%}")
    c[3].metric("IFRS 9 reserve", money(f["ifrs9_reserve"]), help="Discounted at the note rate; includes stage 3")
    fig = go.Figure(go.Bar(x=[f"Stage {x}" for x in s["stage"]], y=s["reserve"], text=[money(v) for v in s["reserve"]], textposition="outside",
                           textfont=dict(color=INK), marker=dict(color="#257de0", cornerradius=4), hovertemplate="%{x}: %{text}<extra></extra>"))
    fig.update_yaxes(tickprefix="$", tickformat="~s")
    show(style(fig, "IFRS 9 reserve by stage"), s)
    st.subheader("Scenario weights")
    a, b = st.columns(2)
    up = a.slider("Upside weight", 0, 50, 20, 5, format="%d%%")
    dn = b.slider("Downside weight", 0, 50, 20, 5, format="%d%%")
    v = f["cecl_by_scenario"]
    w = v["base"] * (100 - up - dn) / 100 + v["upside"] * up / 100 + v["downside"] * dn / 100
    st.metric(f"Weighted lifetime loss (base weight {100 - up - dn}%)", money(w), f"{w / v['base'] - 1:+.1%} vs base only", delta_color="off")
    sens = csv("reserve_sensitivity.csv").sort("change")
    fig = go.Figure(go.Bar(y=sens["shock"], x=sens["change"], orientation="h", marker=dict(cornerradius=4, color=["#338ced" if c < 0 else "#ec4647" for c in sens["change"]]),
                           text=[f"{c:+.1%}" for c in sens["change"]], textposition="outside", cliponaxis=False, textfont=dict(color=INK), hovertemplate="%{y}: %{text}<extra></extra>"))
    fig.update_xaxes(tickformat="+.0%", range=[sens["change"].min() * 1.3, sens["change"].max() * 1.15])
    show(style(fig, "What moves the CECL reserve (2025Q4 book)").update_layout(hovermode="closest"), sens)


def stress() -> None:
    st.title("Fed stress test")
    s = csv("stress_summary.csv")
    ver = st.radio("Model fitted on", s["version"].unique(maintain_order=True).to_list(), horizontal=True)
    s = s.filter(pl.col("version") == ver)
    r = {x["scenario"]: x for x in s.iter_rows(named=True)}
    st.caption(f"Book at December 2025: {r['baseline']['loans']:,} sampled loans, {money(r['baseline']['upb'])}. Scenario 2026Q1 to 2029Q1.")
    c = st.columns(4)
    for i, (k, (label, _)) in enumerate(SCEN.items()):
        c[2 * i].metric(f"{label}: defaults", f"{r[k]['default_rate']:.2%}")
        c[2 * i + 1].metric(f"{label}: losses", f"{r[k]['loss_rate']:.3%}", help=money(r[k]["loss"]))
    a = facts("A")
    st.write(f"For scale: the December 2006 book actually lost {a['actual_loss'] / a['book_upb']:.2%} of its balance.")
    q = csv("stress_quarters.csv").filter(pl.col("version") == ver).pivot(on="scenario", index="quarter", values="loss")
    show(lines(q, "quarter", SCEN, "{}", "Expected loss by quarter", "Dollars"), q)
    g = csv("stress_segments.csv").filter(pl.col("scenario") == "severely_adverse")
    m = g.filter(pl.col("segment") == "state").with_columns(rate=pl.col("loss") / pl.col("upb"))
    fig = go.Figure(go.Choropleth(locations=m["band"], z=m["rate"], locationmode="USA-states", colorscale=RAMP, marker_line_color="#fff",
                                  colorbar=dict(tickformat=".1%", title="Loss rate"), hovertemplate="%{location}: %{z:.2%}<extra></extra>"))
    fig.update_geos(scope="usa", bgcolor="#fff", lakecolor="#fff")
    show(style(fig, "Severely adverse loss rate by state (model fitted on all history)", height=480).update_layout(hovermode="closest"), m)
    names = {"Credit score": "fico", "Loan-to-value": "mtm_ltv", "Origination year": "vintage"}
    pick = st.selectbox("Break down by", list(names))
    b = in_order(g.filter(pl.col("segment") == names[pick])).with_columns(rate=pl.col("loss") / pl.col("upb"))
    fig = go.Figure(go.Bar(x=b["band"], y=b["rate"], marker=dict(color="#f47230", cornerradius=4), hovertemplate="%{x}: %{y:.2%}<extra></extra>"))
    fig.update_yaxes(tickformat=".1%")
    fig.update_xaxes(type="category")
    show(style(fig, f"Severely adverse loss rate by {pick.lower()}"), b)


def validation() -> None:
    st.title("Validation")
    t = {"2008 test": "A", "COVID test": "B"}[st.radio("Test", ["2008 test", "COVID test"], horizontal=True)]
    d = csv(f"test{t}_discrimination.csv")
    st.subheader("Ranking power, out of time")
    st.dataframe(d.select("model", "period", "n", "n_defaults", pl.col("auc", "gini", "ks").round(3)), width="stretch", hide_index=True)
    st.caption("Late loans are easy to identify, so the row for up-to-date loans is the tougher and more useful test.")
    c = csv(f"test{t}_calibration.csv").filter(pl.col("model") == "logit")
    fig = go.Figure()
    for col, (label, color) in {"predicted": ("Predicted", "#f47230"), "actual": ("Actual", "#257de0")}.items():
        fig.add_scatter(x=c["grade"], y=c[col], name=label, mode="lines+markers", line=dict(color=color, width=2), marker=dict(size=8))
    fig.update_yaxes(type="log", tickformat=".3%")
    fig.update_xaxes(title="Risk grade (10 = riskiest tenth)", dtick=1)
    show(style(fig, "Quarterly default rate, predicted and actual (log scale)"), c.with_columns(pl.col("light").replace_strict(LIGHT)))
    st.dataframe(c.select("grade", "n", "n_defaults", pl.col("light").replace_strict(LIGHT).alias("Jeffreys test")), hide_index=True)
    st.subheader("Drift against the last two training years (PSI)")
    st.dataframe(csv(f"test{t}_psi.csv").with_columns(pl.col("psi").round(2), pl.col("light").replace_strict(LIGHT)), width="stretch", hide_index=True)
    st.caption("Amber from 0.10, red from 0.25.")
    if (D / "findings.csv").exists():
        st.subheader("Findings")
        st.dataframe(csv("findings.csv"), width="stretch", hide_index=True)


st.navigation([st.Page(p, title=n, url_path=u, default=i == 0) for i, (p, n, u) in enumerate([
    (overview, "Overview", "overview"), (replay_2008, "2008 replay", "replay-2008"), (replay_covid, "COVID replay", "replay-covid"),
    (year_by_year, "Year by year", "year-by-year"), (early_warning, "Early warning", "early-warning"),
    (reserves, "Reserves", "reserves"), (stress, "Stress test", "stress"), (validation, "Validation", "validation")])]).run()
