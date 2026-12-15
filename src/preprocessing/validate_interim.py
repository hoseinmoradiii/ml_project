import sys
from pathlib import Path
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
raw = pd.read_parquet(ROOT / "src" / "data" / "trade-main.parquet",
                      columns=["id", "value_usd", "weight_kg"])
m = pd.read_parquet(ROOT / "data" / "interim" / "trade_monthly.parquet")
a = pd.read_parquet(ROOT / "data" / "interim" / "trade_annual.parquet")


def check(name, cond):
    print(("OK    " if cond else "FAIL  ") + name)


flags = [c for c in m.columns if c.startswith("flag_")]
check("rows monthly + annual == raw", len(m) + len(a) == len(raw))
check("ids disjoint", set(m["id"]).isdisjoint(set(a["id"])))
check("ids union == raw ids", set(m["id"]) | set(a["id"]) == set(raw["id"]))
check("monthly: month 1..12, no NA", m["month"].notna().all() and m["month"].between(1, 12).all())
check("monthly years 1397..1402", m["year"].min() == 1397 and m["year"].max() == 1402)
check("monthly has 72 distinct year-month", m.groupby(["year", "month"]).ngroups == 72)
check("annual: month all NA", a["month"].isna().all())
check("annual years 1402..1404", a["year"].min() == 1402 and a["year"].max() == 1404)
check("hs_code 8 digits (both)", m["hs_code"].str.fullmatch(r"\d{8}").all()
      and a["hs_code"].str.fullmatch(r"\d{8}").all())
check("value_usd sum == raw", abs(m["value_usd"].sum() + a["value_usd"].sum() - raw["value_usd"].sum()) < 1)
check("weight_kg sum == raw", abs(m["weight_kg"].sum() + a["weight_kg"].sum() - raw["weight_kg"].sum()) < 1)
check("no NaN in flag columns", m[flags].isna().sum().sum() == 0 and a[flags].isna().sum().sum() == 0)

print("\nmonthly dtypes:\n", m.dtypes)
print("\nmonthly rows per year:\n", m.groupby("year").size())