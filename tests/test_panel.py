import polars as pl
import pytest

from helpers import months, orig_line, perf_line
from src.load import q_index
from src.macro import macro_asof
from src.panel import add_macro, asof_book, build_panel, reconcile, training_rows

A, B, C, D = (f"F05Q1000000{i}" for i in range(1, 5))
END = 200712


def book():
    """A stays current; B defaults 2007Q1, cures, then pays off; C prepays
    2006Q3; D is removed for a defect in 2007Q1."""
    perf = [perf_line(A, m) for m in months(200504, 33)]
    b = {200701: "01", 200702: "02", 200703: "03"}
    perf += [perf_line(B, m, b.get(m, "00")) for m in months(200504, 27)]
    perf += [perf_line(B, 200707, zb_code="01", zb_date="200707", upb="0")]
    perf += [perf_line(C, m) for m in months(200504, 16)]
    perf += [perf_line(C, 200608, zb_code="01", zb_date="200608", upb="0")]
    perf += [perf_line(D, m) for m in months(200504, 21)]
    perf += [perf_line(D, 200701, zb_code="96", zb_date="200701", upb="0")]
    return [orig_line(i) for i in (A, B, C, D)], perf


@pytest.fixture
def panel(scan):
    return build_panel(*scan(*book()), END).collect()


def outcome(panel, loan, q):
    r = panel.filter(pl.col("loan_id") == loan, pl.col("q") == q_index(q))
    return r["outcome"].item() if r.height else "absent"


def test_outcomes(panel):
    assert outcome(panel, A, "2006Q4") == "current"
    assert outcome(panel, A, "2007Q4") is None  # after the cutoff: unknown
    assert outcome(panel, B, "2006Q4") == "default"
    assert outcome(panel, C, "2006Q2") == "prepay"
    assert outcome(panel, D, "2006Q4") is None  # defect removal censors


def test_first_default_only(panel):
    assert outcome(panel, B, "2007Q1") == outcome(panel, B, "2007Q2") == "absent"
    b = panel.filter(pl.col("loan_id") == B)["outcome"].to_list()
    assert b.count("default") == 1 and "prepay" not in b


def test_one_row_per_loan_quarter(panel):
    assert panel.select("loan_id", "q").is_duplicated().sum() == 0


def test_incomplete_last_quarter_has_no_outcomes(scan):
    p = build_panel(*scan(*book()), 200711).collect()
    assert p["q"].max() == q_index("2007Q3")
    assert outcome(p, A, "2007Q3") is None


def test_no_look_ahead_in_training(panel):
    T = q_index("2006Q4")
    train = training_rows(panel.lazy(), T).collect()
    assert train.height > 0
    assert train["outcome_q"].max() <= T and train["q"].max() < T
    assert (train["outcome"] == "default").sum() == 0  # B's default is 2007Q1


def test_training_set_unchanged_by_the_future(scan):
    """Deleting everything after T must give exactly the same training rows."""
    orig, perf = book()
    T, keys = q_index("2006Q4"), ["loan_id", "q"]
    full = training_rows(build_panel(*scan(orig, perf), END), T).collect().sort(keys)
    past = [l for l in perf if int(l.split("|")[1]) <= 200612]
    cut = training_rows(build_panel(*scan(orig, past), 200612), T).collect().sort(keys)
    assert full.equals(cut)


def test_asof_book_has_survivors_only_and_no_future_columns(panel):
    b = asof_book(panel.lazy(), q_index("2006Q4")).collect()
    assert sorted(b["loan_id"]) == [A, B, D]  # C already paid off
    assert not {"outcome", "outcome_q", "next_dlq", "default_q", "prepay_q"} & set(b.columns)


def test_reconciliation(scan, panel):
    c = reconcile(*scan(*book()), panel.lazy())
    assert (c["loans_in_orig"], c["panel_loans"]) == (4, 4)
    assert c["defaults_in_raw"] == c["defaults_in_panel"] == 1
    assert c["prepays_in_raw"] == c["prepays_in_panel"] == 1


def test_mtm_ltv(panel):
    qs = range(q_index("2004Q1"), q_index("2007Q4") + 1)
    falls = q_index("2006Q4")
    macro = pl.DataFrame({
        "state": ["CA"] * len(qs), "q": list(qs),
        "hpi": [75.0 if q >= falls else 100.0 for q in qs],
        "unemp": [5.0] * len(qs), "mortgage_rate": [5.5] * len(qs),
    }, schema_overrides={"q": pl.Int32})
    r = add_macro(panel.lazy(), macro.lazy()).filter(
        pl.col("loan_id") == A, pl.col("q") == falls).collect().row(0, named=True)
    # value 200,000 / 0.80 = 250,000, down 25% = 187,500; UPB 190,000
    assert r["mtm_ltv"] == pytest.approx(100 * 190_000 / 187_500)
    assert r["rate_incentive"] == pytest.approx(0.5)
    assert r["hpi_chg_4q"] == pytest.approx(-0.25)
    assert macro_asof(macro, falls)["q"].max() == falls
