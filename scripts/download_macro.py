"""Download FRED series and Fed scenarios, build the state-quarter macro table.

    python scripts/download_macro.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import macro  # noqa: E402
from src.load import q_label  # noqa: E402

if __name__ == "__main__":
    raw = ROOT / "data" / "raw"
    new = macro.download(raw)
    print(f"downloaded {len(new)} files")
    df = macro.build_macro(raw)
    out = ROOT / "data" / "processed" / "macro.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out)
    print(f"{out.name}: {df.height:,} state-quarters, {df['state'].n_unique()} areas, "
          f"{q_label(df['q'].min())} to {q_label(df['q'].max())}")
    for name in macro.FED_FILES:
        s = macro.load_fed_scenario(raw, name)
        print(f"Fed {name}: {q_label(s['q'][0])} to {q_label(s['q'][-1])}, "
              f"peak unemployment {s['unemp'].max()}, lowest HPI {s['hpi'].min()}")
