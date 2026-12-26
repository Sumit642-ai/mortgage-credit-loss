"""Hand-written records in the official file format, for unit tests only.
No model result ever comes from these."""
from src.load import ORIG_COLS, PERF_COLS


def orig_line(loan_id, **kw):
    base = dict(fico="720", first_payment_date="200503", first_time_buyer="N",
                maturity_date="203502", mi_pct="0", units="1", occupancy="P",
                cltv="80", dti="35", orig_upb="200000", ltv="80", orig_rate="6.000",
                channel="R", prepay_penalty="N", amort_type="FRM", state="CA",
                property_type="SF", postal_code="900", loan_id=loan_id, purpose="P",
                orig_term="360", n_borrowers="2", seller="OTHER", harp="N",
                interest_only="N", vantage_score="9999")
    base |= kw
    return "|".join(str(base.get(c, "")) for c in ORIG_COLS)


def perf_line(loan_id, period, dlq="00", **kw):
    base = dict(loan_id=loan_id, period=period, upb="190000.00", dlq_status=dlq,
                loan_age="10", remaining_months="350", rate="6.000", servicer="OTHER")
    base |= kw
    return "|".join(str(base.get(c, "")) for c in PERF_COLS)


def months(start, n):
    y, m = divmod(start, 100)
    return [(y + (m - 1 + i) // 12) * 100 + (m - 1 + i) % 12 + 1 for i in range(n)]
