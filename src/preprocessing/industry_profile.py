import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "data_quality"
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 60)

m = pd.read_parquet(
    ROOT / "data" / "interim" / "trade_monthly.parquet",
    columns=["id", "flow", "year", "month", "hs_code", "hs_chapter", "hs_desc_final",
             "value_usd", "weight_kg", "flag_uv_ok"])
m["flow"] = m["flow"].astype(str)
m["ym"] = m["year"] * 100 + m["month"].astype(int)
ALL_YM = sorted(m["ym"].unique())

# ---- نقطه شروع پیشنهادی؛ پیشوندها دو رقمی (فصل). گروه باید تأیید یا اصلاح کند ----
INDUSTRIES = {
    "chemicals_petrochem": {"import": ["28", "29", "39"], "export": ["29", "31", "39"]},
    "basic_metals": {"import": ["26", "72", "74", "76"], "export": ["72", "74", "76"]},
    "food_oils": {"import": ["10", "12", "15", "17"], "export": ["15", "19", "20", "21"]},
}


def section(t):
    print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)


# A. شکاف فصل 27 صادرات
section("A. export by year: all vs chapter 27")
for flow in ["export", "import"]:
    x = m[m.flow == flow]
    a = x.groupby("year").agg(rows=("id", "size"), usd_B=("value_usd", lambda s: round(s.sum() / 1e9, 1)))
    c27 = x[x.hs_chapter == "27"]
    a["ch27_rows"] = c27.groupby("year").size()
    a["ch27_usd_B"] = (c27.groupby("year")["value_usd"].sum() / 1e9).round(1)
    print(f"\n{flow}:\n", a.fillna(0))


# B. سری ماهانه صنایع نامزد
def monthly_series(df):
    g = df.groupby("ym").agg(usd=("value_usd", "sum"), kg=("weight_kg", "sum"), rows=("id", "size"))
    ok = df[df["flag_uv_ok"]].groupby("ym").agg(usd_ok=("value_usd", "sum"), kg_ok=("weight_kg", "sum"))
    g = g.join(ok).reindex(ALL_YM)
    g["unit_value"] = g["usd_ok"] / g["kg_ok"].where(g["kg_ok"] > 0)
    return g


section("B. candidate industries (monthly series quality)")
summary, parts = [], []
for name, d in INDUSTRIES.items():
    for flow, chs in d.items():
        s = monthly_series(m[(m.flow == flow) & m.hs_chapter.isin(chs)])
        uv = s["unit_value"]
        mom = np.log(uv).diff().abs()
        summary.append({
            "industry": name, "flow": flow, "chapters": ",".join(chs),
            "months_with_trade": int(s["rows"].notna().sum()),
            "total_usd_B": round(s["usd"].sum() / 1e9, 1),
            "min_rows_month": s["rows"].min(), "median_rows_month": s["rows"].median(),
            "uv_cv": round(uv.std() / uv.mean(), 3),
            "uv_mom_p95_abs_log": round(mom.quantile(0.95), 3),
        })
        parts.append(s.reset_index().rename(columns={"index": "ym"}).assign(industry=name, flow=flow))
print(pd.DataFrame(summary).to_string(index=False))
pd.concat(parts).to_csv(OUT / "industry_candidates_monthly.csv", index=False, encoding="utf-8-sig")

# C. فصل 98
section("C. chapter 98 imports: top codes")
c98 = m[(m.hs_chapter == "98") & (m.flow == "import")]
t = (c98.groupby("hs_code").agg(usd_B=("value_usd", lambda s: round(s.sum() / 1e9, 2)),
                                rows=("id", "size"), desc=("hs_desc_final", "first"))
       .sort_values("usd_B", ascending=False).head(10))
print(t)
print("\nDone.")