from pathlib import Path
import pandas as pd
import sys
sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "src" / "data" / "trade-main.parquet"
OUT_DIR = PROJECT_ROOT / "reports" / "data_quality"
OUT_DIR.mkdir(parents=True, exist_ok=True)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)
pd.set_option("display.max_rows", 200)

df = pd.read_parquet(DATA_PATH)


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# 1. دسته‌ای‌های اصلی
section("1. flow / granularity / load_ts")
for c in ["flow", "granularity", "load_ts"]:
    print(f"\n--- {c} ---")
    print(df[c].value_counts(dropna=False))

# 2. رابطه granularity و month
section("2. granularity vs month missing")
print(pd.crosstab(df["granularity"], df["month"].isna(), margins=True))
print("\nمقادیر یکتای month:", sorted(df["month"].dropna().unique()))

section("3. year x granularity")
print(pd.crosstab(df["year"], df["granularity"], margins=True))

section("4. year x month (تعداد ردیف)")
print(pd.crosstab(df["year"], df["month"].astype("Int64")))

# 3. تکراری‌ها
section("5. duplicates")
print("ردیف کاملاً تکراری (همه ستون‌ها):", df.duplicated().sum())
print("ردیف تکراری بدون id:", df.drop(columns=["id"]).duplicated().sum())
print("ردیف تکراری بدون id و load_ts و source:",
      df.drop(columns=["id", "load_ts", "source_file", "source_sheet"]).duplicated().sum())
print("id تکراری:", df["id"].duplicated().sum(), "| id یکتا:", df["id"].nunique())
key = ["flow", "year", "month", "granularity", "hs_code", "customs", "country"]
print("کلید تجاری تکراری:", df.duplicated(subset=key).sum())

# 4. صفر و منفی
section("6. zero / negative")
for c in ["weight_kg", "value_rial", "value_usd"]:
    z, n = (df[c] == 0).sum(), (df[c] < 0).sum()
    print(f"{c}: zero={z} ({z/len(df):.4%}) | negative={n} ({n/len(df):.4%})")
print("usd==0 و rial>0:", ((df.value_usd == 0) & (df.value_rial > 0)).sum())
print("weight==0 و value_usd>0:", ((df.weight_kg == 0) & (df.value_usd > 0)).sum())
print("weight>0 و value_usd==0:", ((df.weight_kg > 0) & (df.value_usd == 0)).sum())

# 5. کد تعرفه
section("7. hs_code / hs_desc")
print("طول کدها:\n", df["hs_code"].str.len().value_counts(dropna=False))
desc_per_code = df.groupby("hs_code")["hs_desc"].nunique()
print("\nکدهایی با بیش از یک شرح:", (desc_per_code > 1).sum())
print(desc_per_code[desc_per_code > 1].sort_values(ascending=False).head(10))
print("\nردیف‌های hs_desc خالی (نمونه):")
print(df[df["hs_desc"].isna()][["hs_code", "flow", "year"]].head(10))

# 6. منبع
section("8. source_file / source_sheet")
print(df.groupby(["source_file", "source_sheet", "granularity"]).agg(
    rows=("id", "size"), year_min=("year", "min"), year_max=("year", "max")))
print(pd.crosstab(df["source_file"], df["load_ts"]))

# 7. ردیف‌های بسیار بزرگ (مشکوک به Total)
section("9. top 15 by value_usd")
cols = ["id", "flow", "year", "month", "granularity", "hs_code", "customs",
        "country", "weight_kg", "value_usd", "source_file"]
print(df.nlargest(15, "value_usd")[cols])
print("\nمقادیر مشکوک به Total در country/customs/hs_desc:")
pat = r"total|جمع|کل"
for c in ["country", "customs", "hs_desc"]:
    print(c, df[c].astype(str).str.contains(pat, case=False, regex=True).sum())

# 8. نسبت ریال به دلار در هر سال
section("10. rial/usd ratio per year (median)")
d = df[df["value_usd"] > 0].copy()
d["ratio"] = d["value_rial"] / d["value_usd"]
print(d.groupby("year")["ratio"].describe(percentiles=[0.05, 0.5, 0.95]))

# ذخیره چند خروجی
df["granularity"].value_counts(dropna=False).to_csv(OUT_DIR / "granularity_counts.csv")
pd.crosstab(df["year"], df["granularity"]).to_csv(OUT_DIR / "year_by_granularity.csv")
print("\nDone. CSV files saved to", OUT_DIR)