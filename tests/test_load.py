import zipfile

import polars as pl
import pytest

from helpers import orig_line, perf_line
from src.load import (ORIG_COLS, PERF_COLS, LayoutError, convert_vintage,
                      q_index, q_label, scan_performance)


def test_layout_positions_match_official_file():
    # 1-based positions from file_layout_july_2026.xlsx
    assert (len(ORIG_COLS), len(PERF_COLS)) == (31, 35)
    for name, pos in dict(fico=1, ltv=12, orig_rate=13, state=17, loan_id=20, vantage_score=31).items():
        assert ORIG_COLS[pos - 1] == name
    for name, pos in dict(dlq_status=4, zb_code=9, rate=11, actual_loss=22,
                          zb_removal_upb=27, assistance_plan=30, servicer=34).items():
        assert PERF_COLS[pos - 1] == name


def test_missing_codes_and_vintage(scan):
    o, _ = scan([orig_line("F05Q10000001", fico="9999", dti="999", purpose="9")],
                [perf_line("F05Q10000001", 200503)])
    r = o.collect().row(0, named=True)
    assert r["fico"] is None and r["dti"] is None and r["purpose"] is None
    assert r["ltv"] == 80 and r["orig_q"] == q_index("2005Q1")


def test_status_codes(scan):
    i = "F05Q10000001"
    _, p = scan([orig_line(i)], [perf_line(i, 200503, "RA"), perf_line(i, 200504, "XX"),
                                 perf_line(i, 200505, "03", zb_code="1")])
    d = p.collect()
    assert d["is_reo"].to_list() == [True, False, False]
    assert d["dlq"].to_list() == [None, None, 3]
    assert d["zb_code"][2] == "01"


def test_wrong_field_count_is_refused(tmp_path):
    f = tmp_path / "old.txt"
    f.write_text("a|b|c\n")
    with pytest.raises(LayoutError):
        scan_performance(f)


def test_convert_vintage_zip(tmp_path):
    i, z = "F05Q10000001", tmp_path / "sample_2005.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("sample_orig_2005.txt", orig_line(i) + "\n")
        f.writestr("sample_perf_2005.txt", perf_line(i, 200503) + "\n")
    o, p = convert_vintage(z, tmp_path / "out")
    assert pl.read_parquet(o).height == pl.read_parquet(p).height == 1


def test_quarter_labels():
    assert q_label(q_index("2006 Q4")) == "2006Q4"
    assert q_index("2007Q1") - q_index("2006Q4") == 1
