import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
df = pd.read_parquet(ROOT / "src" / "data" / "trade-main.parquet")
df["src"] = df["source_file"].str.slice(0, 40)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)
pd.set_option("display.max_rows", 200)
pd.set_option("display.max_colwidth", 80)


def section(t):
    print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)


# 1. تطبیق ماهانه و سالانه 1402 روی کلید
section("1. 1402 monthly (summed) vs annual, per key")
y = df[df["year"] == 1402]
k3 = ["flow", "hs_code", "customs", "country"]
m = y[y.granularity == "monthly"].groupby(k3)[["weight_kg", "value_usd"]].sum().add_suffix("_m")
a = y[y.granularity == "annual"].groupby(k3)[["weight_kg", "value_usd"]].sum().add_suffix("_a")
j = m.join(a, how="outer")
only_m, only_a = j["value_usd_a"].isna(), j["value_usd_m"].isna()
both = j[~only_m & ~only_a].copy()
both["diff"] = both["value_usd_a"] - both["value_usd_m"]
both["rel"] = both["diff"] / both["value_usd_m"].replace(0, np.nan)
print("keys:", len(j), "| only monthly:", only_m.sum(), "| only annual:", only_a.sum(), "| both:", len(both))
print("exact match:", (both["rel"].abs() < 1e-9).sum(),
      "| annual>monthly:", (both["diff"] > 1).sum(), "| annual<monthly:", (both["diff"] < -1).sum())
print(both["rel"].describe(percentiles=[.05, .25, .5, .75, .95]))
print("USD only-monthly keys (B):", round(j.loc[only_m, "value_usd_m"].sum() / 1e9, 2),
      "| only-annual keys (B):", round(j.loc[only_a, "value_usd_a"].sum() / 1e9, 2))
print("sum positive diff (B):", round(both.loc[both["diff"] > 0, "diff"].sum() / 1e9, 2),
      "| sum negative diff (B):", round(both.loc[both["diff"] < 0, "diff"].sum() / 1e9, 2))

# 2. کامل بودن سالانه‌ها
section("2. annual totals by year x flow")
ann = df[df.granularity == "annual"]
print(ann.groupby(["year", "flow"]).agg(
    rows=("id", "size"),
    usd_B=("value_usd", lambda s: round(s.sum() / 1e9, 1)),
    weight_Mt=("weight_kg", lambda s: round(s.sum() / 1e9, 1)),
    codes=("hs_code", "nunique")))

# 3. کشور و گمرک
section("3. country / customs variants")
NR = r"[\s\u200c\-ـ]"


def norm(s):
    return s.str.replace("ي", "ی").str.replace("ك", "ک").str.replace(NR, "", regex=True)


for c in ["country", "customs"]:
    v = pd.DataFrame({"raw": df[c].dropna().unique()})
    v["norm"] = norm(v["raw"])
    g = v.groupby("norm")["raw"].apply(list)
    print(f"\n{c}: mechanical variants (same after normalization):")
    print(g[g.str.len() > 1])

nc = df[df["country"].str.contains("منطقه|مناطق|سایر|نامشخص|متفرقه|ذخایر|ناشناس", na=False)]
print("\nnon-country-like values:")
print(nc.groupby("country").agg(rows=("id", "size"), usd_B=("value_usd", lambda s: round(s.sum() / 1e9, 2))))
cs = df.groupby("country").agg(rows=("id", "size"), files=("source_file", "nunique"),
                               y_min=("year", "min"), y_max=("year", "max"))
print("\ncountries appearing in few source files:")
print(cs.sort_values("files").head(25))

# 4. شکاف id
section("4. id ranges by source and gaps")
r = df.groupby("src")["id"].agg(["min", "max", "size"])
r["span"] = r["max"] - r["min"] + 1
r["missing_inside"] = r["span"] - r["size"]
print(r.sort_values("min"))
s = df.sort_values("id")[["id", "src"]].reset_index(drop=True)
s["gap"] = s["id"].shift(-1) - s["id"] - 1
s["next_src"] = s["src"].shift(-1)
print("\nlargest gaps:")
print(s[s.gap > 0].sort_values("gap", ascending=False).head(10))

# 5. وزن کوچک و ارزش واحد
section("5. small weights and unit value")
w = df[df.weight_kg > 0].copy()
w["uv"] = w["value_usd"] / w["weight_kg"]
print("weight<1kg:", (w.weight_kg < 1).sum(), "| <10kg:", (w.weight_kg < 10).sum())
print(w["uv"].describe(percentiles=[.001, .01, .5, .99, .999]))
print(w.nlargest(10, "uv")[["id", "year", "month", "hs_code", "country", "weight_kg", "value_usd", "uv", "src"]])

# 6. کدهای HS خاص
section("6. special HS codes")
print("non 8-digit numeric codes:", (~df["hs_code"].str.fullmatch(r"\d{8}")).sum())
print("all zeros / all nines:", df["hs_code"].str.fullmatch(r"0+|9+").sum())
print("chapters present:", sorted(df["hs_code"].str[:2].unique()))
print("crude oil 2709 rows:", df["hs_code"].str.startswith("2709").sum())
print("natural gas 2711 rows:", df["hs_code"].str.startswith("2711").sum())

# 7. جفت‌های کلید تکراری
section("7. business-key duplicate pairs")
key = ["flow", "year", "month", "granularity", "hs_code", "customs", "country"]
d = df[df.duplicated(subset=key, keep=False)].sort_values(key)
chk = ["weight_kg", "value_rial", "value_usd", "hs_desc", "source_file"]
nun = d.groupby(key, dropna=False)[chk].nunique(dropna=False)
print("groups where column differs:\n", (nun > 1).sum())
print(d[key + ["id", "weight_kg", "value_usd", "src"]].head(36))

# 8. شرح خراب
section("8. corrupted descriptions")
bad = df["hs_desc"].notna() & df["hs_desc"].astype(str).str.contains(r"#NAME\?|\?", regex=True)
print("rows:", bad.sum(), "| unique codes:", df.loc[bad, "hs_code"].nunique())
print(df[bad].groupby(["year", "src"]).size().head(20))
print(df[bad][["hs_code", "hs_desc"]].drop_duplicates().head(10))

print("\nDone.")