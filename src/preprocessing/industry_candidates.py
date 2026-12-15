import sys
from pathlib import Path
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "data_quality"
m = pd.read_parquet(
    ROOT / "data" / "interim" / "trade_monthly.parquet",
    columns=["flow", "year", "month", "hs_code", "hs_chapter", "hs_desc_final",
             "value_usd", "weight_kg", "flag_uv_ok"])
m["flow"] = m["flow"].astype(str)
m["ym"] = m["year"] * 100 + m["month"].astype(int)
m["hs_heading"] = m["hs_code"].str[:4]


def summarize(level):
    t = (m.groupby([level, "flow"])
           .agg(usd=("value_usd", "sum"), months=("ym", "nunique"),
                rows=("ym", "size"), uv_ok_share=("flag_uv_ok", "mean"))
           .reset_index())
    t["usd_B"] = (t["usd"] / 1e9).round(3)
    t["share_in_flow"] = (t["usd"] / t.groupby("flow")["usd"].transform("sum")).round(4)
    t["uv_ok_share"] = t["uv_ok_share"].round(3)
    return t.drop(columns="usd").sort_values(["flow", "usd_B"], ascending=[True, False])


ch = summarize("hs_chapter")
hd = summarize("hs_heading")
ch.to_csv(OUT / "chapter_summary.csv", index=False, encoding="utf-8-sig")
hd.to_csv(OUT / "heading_summary.csv", index=False, encoding="utf-8-sig")

print("Top 12 chapters by USD, per flow (months = months with any trade, max 72):")
for f in ["import", "export"]:
    print("\n", f)
    print(ch[ch.flow == f].head(12).to_string(index=False))

full = hd[hd.months == 72].groupby("flow").size()
print("\n4-digit headings with trade in all 72 months:\n", full)
print("4-digit headings total per flow:\n", hd.groupby("flow").size())
print("\nshare of chapters 27 and 71 in monthly value:")
print(ch[ch.hs_chapter.isin(["27", "71"])][["hs_chapter", "flow", "usd_B", "share_in_flow"]])