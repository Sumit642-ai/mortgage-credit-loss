import polars as pl
import pytest

from helpers import months, orig_line, perf_line
from src.dq import DataQualityError, gate, run_checks

A, B = "F05Q10000001", "F05Q10000002"
LOSS = dict(zb_code="09", zb_date="200510", upb="0", zb_removal_upb="190000",
            net_sale_proceeds="-150000", delinquent_interest="5000",
            expenses="9000", mi_recoveries="-10000", non_mi_recoveries="-1000")


def clean():
    perf = [perf_line(A, m) for m in months(200504, 6)]
    perf += [perf_line(B, m, f"{i:02d}") for i, m in enumerate(months(200504, 6))]
    perf += [perf_line(B, 200510, "RA", actual_loss="43000", **LOSS)]
    return [orig_line(A), orig_line(B)], perf


def failures(report):
    return set(report.filter(pl.col("status") == "FAIL")["check"])


def test_clean_file_passes(scan):
    r = run_checks(*scan(*clean()))
    assert failures(r) == set()
    gate(r)


FAULTS = {
    "orig: duplicate loan id": lambda o, p: o.append(orig_line(A)),
    "orig: non-numeric value in numeric field": lambda o, p: o.__setitem__(0, orig_line(A, dti="abc")),
    "orig: FICO outside 300-850": lambda o, p: o.__setitem__(0, orig_line(A, fico="900")),
    "orig: DTI outside 0-65": lambda o, p: o.__setitem__(0, orig_line(A, dti="80")),
    "orig: original UPB missing or <= 0": lambda o, p: o.__setitem__(0, orig_line(A, orig_upb="")),
    "orig: unknown state": lambda o, p: o.__setitem__(0, orig_line(A, state="ZZ")),
    "orig: FICO missing": lambda o, p: o.__setitem__(0, orig_line(A, fico="9999")),
    "perf: invalid period": lambda o, p: p.append(perf_line(A, 200513)),
    "perf: duplicate loan-month": lambda o, p: p.append(perf_line(A, 200505)),
    "perf: loan not in origination file": lambda o, p: p.append(perf_line("F05Q10000009", 200505)),
    "perf: first month before origination quarter": lambda o, p: p.append(perf_line(A, 200412)),
    "perf: missing month inside a loan's history": lambda o, p: p.pop(2),
    "perf: impossible delinquency jump": lambda o, p: p.__setitem__(3, perf_line(A, 200507, "04")),
    "perf: record after zero balance": lambda o, p: p.append(perf_line(B, 200511)),
    "perf: unknown zero-balance code": lambda o, p: p.append(perf_line(A, 200510, zb_code="77")),
    "perf: negative UPB": lambda o, p: p.__setitem__(0, perf_line(A, 200504, upb="-5")),
    "perf: unreadable delinquency status": lambda o, p: p.__setitem__(0, perf_line(A, 200504, "??")),
    "loss: components do not rebuild actual loss":
        lambda o, p: p.__setitem__(-1, perf_line(B, 200510, "RA", actual_loss="53000", **LOSS)),
}


@pytest.mark.parametrize("check", FAULTS)
def test_planted_fault_is_caught(scan, check):
    orig, perf = clean()
    FAULTS[check](orig, perf)
    r = run_checks(*scan(orig, perf))
    assert check in failures(r)
    with pytest.raises(DataQualityError):
        gate(r)
