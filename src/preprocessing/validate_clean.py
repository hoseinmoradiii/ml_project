from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
m = pd.read_parquet(ROOT / "data" / "clean" / "trade_monthly_clean.parquet")
a = pd.read_parquet(ROOT / "data" / "clean" / "trade_annual_clean.parquet")
print("rows:", len(m), len(a), len(m) + len(a), "(expected 1909703 346767 2256470)")
print("usd > 0:", bool((m.value_usd > 0).all()), bool((a.value_usd > 0).all()))
print("ids unique:", m.id.is_unique, a.id.is_unique, set(m.id).isdisjoint(set(a.id)))
print("months:", m.groupby(["year", "month"]).ngroups, "(expected 72)")
print("flag_uv_ok rows:", int(m.flag_uv_ok.sum()), int(a.flag_uv_ok.sum()))