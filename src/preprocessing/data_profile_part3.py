import sys
from pathlib import Path
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "src" / "data" / "trade-main.parquet"
OUT_DIR = PROJECT_ROOT / "reports" / "data_quality"
OUT_DIR.mkdir(parents=True, exist_ok=True)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)
pd.set_option("display.max_rows", 300)
pd.set_option("display.max_colwidth", None)

df = pd.read_parquet(DATA_PATH)
df["chapter"] = df["hs_code"].str[:2]
df["src"] = df["source_file"].str.slice(0, 45)


def section(t):
    print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)


# A. ردیف‌های با کلید تجاری تکراری
section("A. business-key duplicates")
key = ["flow", "year", "month", "granularity", "hs_code", "customs", "country"]
dup = df[df.duplicated(subset=key, keep=False)].sort_values(key)
print("rows involved:", len(dup))
print(dup[key + ["id", "weight_kg", "value_rial", "value_usd", "src"]])
dup.to_csv(OUT_DIR / "business_key_duplicates.csv", index=False, encoding="utf-8-sig")

# B. هر فایل منبع فقط یک flow دارد؟
section("B. source file x flow")
print(pd.crosstab(df["src"], df["flow"]))

# C. تطبیق ماهانه و سالانه سال 1402
section("C. 1402: monthly vs annual (billions)")
y = df[df["year"] == 1402]


def tot(d):
    return d.groupby(["flow", "granularity"])[["value_usd", "weight_kg"]].sum().div(1e9).round(3)


print("all chapters:\n", tot(y))
print("\nwithout chapter 27:\n", tot(y[y["chapter"] != "27"]))
m_codes = set(y.loc[y.granularity == "monthly", "hs_code"])
a_codes = set(y.loc[y.granularity == "annual", "hs_code"])
print("\nHS codes only in monthly:", len(m_codes - a_codes), "| only in annual:", len(a_codes - m_codes))

# D. شکاف id
section("D. id gaps")
ids = df["id"].sort_values().to_numpy()
gaps = ids[1:] - ids[:-1]
mask = gaps > 1
print("min id:", ids[0], "| max id:", ids[-1])
print("gap count:", mask.sum(), "| missing ids:", (gaps[mask] - 1).sum())
print(pd.DataFrame({"after_id": ids[:-1][mask], "gap_size": gaps[mask] - 1})
      .sort_values("gap_size", ascending=False).head(10))

# E. نسبت ریال/دلار
section("E. rial/usd ratio checks")
d = df[df["value_usd"] > 0].copy()
d["ratio"] = d["value_rial"] / d["value_usd"]
print("median ratio by year x flow:\n", d.groupby(["year", "flow"])["ratio"].median().unstack().round(0))
low = d[d["ratio"] < 30000]
print("\nrows with ratio < 30000:", len(low))
print(low.groupby(["year", "granularity", "flow"]).size())
print(low.sort_values("ratio").head(10)[["id", "year", "month", "hs_code", "weight_kg", "value_rial", "value_usd", "ratio", "src"]])

# F. hs_desc
section("F. hs_desc")
norm = (df["hs_desc"].str.strip().str.replace(r"\s+", " ", regex=True)
        .str.replace("ي", "ی").str.replace("ك", "ک"))
print("unique raw:", df["hs_desc"].nunique(), "| unique normalized:", norm.nunique())
multi = df.groupby("hs_code")["hs_desc"].nunique()
codes = list(multi[multi > 1].index[:3])
print(df[df["hs_code"].isin(codes)].groupby(["hs_code", "hs_desc"])
      .agg(rows=("id", "size"), y_min=("year", "min"), y_max=("year", "max")))
miss = df[df["hs_desc"].isna()]
known = set(df.loc[df["hs_desc"].notna(), "hs_code"])
print("\nmissing desc rows:", len(miss), "| code has desc elsewhere:", miss["hs_code"].isin(known).sum())
print(miss.groupby(["year", "granularity", "flow"]).size())
print(miss.groupby("src").size())

# G. فهرست کشور و گمرک
section("G. country / customs lists")
for c in ["country", "customs"]:
    vals = sorted(df[c].dropna().unique())
    n_norm = (pd.Series(vals).str.strip().str.replace(r"\s+", " ", regex=True)
              .str.replace("ي", "ی").str.replace("ك", "ک").nunique())
    print(f"\n{c}: {len(vals)} unique | after normalization: {n_norm}")
    print(vals)

# H. ارزش کل و سهم فصل 27 (بدون سالانه 1402 تا دوباره‌شماری نشود)
section("H. totals and chapter 27 share")
base = df[~((df["year"] == 1402) & (df["granularity"] == "annual"))]
t = base.groupby(["year", "flow"])["value_usd"].sum()
t27 = base[base["chapter"] == "27"].groupby(["year", "flow"])["value_usd"].sum()
print("total USD (billions):\n", (t / 1e9).unstack().round(1))
print("\nchapter 27 share:\n", (t27 / t).unstack().round(3))

# I. صفرها
section("I. zero rows")
print("zero-weight by chapter:\n", df[df["weight_kg"] == 0].groupby("chapter").size().sort_values(ascending=False).head(10))
print("\nusd == 0 rows:\n", df[df["value_usd"] == 0][["id", "year", "month", "hs_code", "weight_kg", "value_rial", "src"]])

print("\nDone.")