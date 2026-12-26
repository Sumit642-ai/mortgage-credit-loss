import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from src.load import scan_origination, scan_performance


@pytest.fixture
def scan(tmp_path):
    def _scan(orig_lines, perf_lines):
        o, p = tmp_path / "orig.txt", tmp_path / "perf.txt"
        o.write_text("\n".join(orig_lines) + "\n", encoding="utf-8")
        p.write_text("\n".join(perf_lines) + "\n", encoding="utf-8")
        return scan_origination(o), scan_performance(p)
    return _scan
