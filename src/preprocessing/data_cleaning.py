import sys
from pathlib import Path
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT / "src" / "data" / "trade-main.parquet"
INTERIM = ROOT / "data" / "interim"
REPORTS = ROOT / "reports" / "data_quality"
INTERIM.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

# ---- قواعد ثابت و موقت (تا تأیید گروه) ----
LOW_WEIGHT_KG = 1.0
LOW_RATIO = 30000
NON_COUNTRY = ["سایر کشورهای خارجی", "کشورخارجی", "مناطق آزاد", "مناطق ویژه"]
# گروه‌های املایی کشور؛ فقط موارد قطعی. بعد از اجرا country_map.csv را بررسی کن.
COUNTRY_GROUPS = [
    ["آذربایجان", "جمهوری آذربایجان"],
    ["اوروگوئه", "اروگوئه"],
    ["اکراین", "اوکراین"],
    ["ایالات متحده", "ایالات متحده آمریکا"],
    ["روآندا", "رواندا"],
    ["سویس", "سوئیس"],
    ["پرتغال", "پرتقال"],
    ["کره (شمالی)", "جمهوری دموکراتیک خلق کره"],
    ["مالدیوز", "مالدیو"],
    ["جماهیر عربی لیبی", "لیبی"],
    ["جمهوری دمکراتیک خلق لائوس", "لائوس"],
    # گروه‌های جدید
    ["انگلستان", "انگلستان (بریتانیا)"],
    ["بلاروس", "بلوروس"],
    ["برونئی", "برونئی دارالسلام"],
    ["بوسنی هرزگوین", "بوسنی و هرزگوین"],
    ["جمهوری مقدونیه یوگسلاوی سابق", "جمهوری مقدونیه(یوگسلاوی)"],
    ["جمهوری دومنیکن", "جمهوری دومینیکن"],
    ["ساحل عاج", "ساحل عاج (ساحل عاج)"],
    ["سوآزیلند", "سوازیلند"],
    ["سوریه", "جمهوری عربی سوریه"],
    ["تانزانیا", "جمهوری متحده تانزانیا"],
    ["کرواسی", "کرواسی (Hrvatska)"],
    ["کره (جنوبی)", "جمهوری کره"],
    ["کومور", "کوموروس"],
    ["لتونی", "لاتوی"],
    ["مالت", "جزیره مالت"],
    ["موناکو", "مواناکو"],
    ["نیوزیلند (Aotearoa)", "زلاندنو"],
]
PERSIAN = "\u0600-\u06FF"
KEY_CHARS = r"[\s\u200c\-\u0640]"

log = []


def log_step(step, before, after, note=""):
    log.append({"step": step, "rows_before": before, "rows_after": after, "note": note})
    print(f"[{step}] {before:,} -> {after:,} {note}")


def base_norm(s):
    # ي عربی -> ی ، ك عربی -> ک ، فاصله‌های تکراری و حاشیه
    return (s.str.replace("\u064a", "\u06cc", regex=False)
             .str.replace("\u0643", "\u06a9", regex=False)
             .str.replace(r"\s+", " ", regex=True)
             .str.strip())


def standardize(series, groups=()):
    s = base_norm(series)
    counts = s.value_counts()
    group_map = {}
    for g in groups:
        present = [v for v in g if v in counts.index]
        if len(present) > 1:
            best = max(present, key=lambda v: counts[v])
            for v in present:
                group_map[v] = best
    if group_map:
        s = s.replace(group_map)
    counts = s.value_counts()
    vals = pd.Series(counts.index)                       # مرتب‌شده بر اساس فراوانی
    keys = vals.str.replace(KEY_CHARS, "", regex=True)   # کلید مقایسه بدون فاصله/خط تیره
    canon = vals.groupby(keys).first()                   # پرتکرارترین شکل هر کلید
    key_map = {v: canon[k] for v, k in zip(vals, keys)}
    return s.map(key_map)


def save_map(raw, std, year, name):
    t = (pd.DataFrame({"raw": raw, "std": std, "year": year})
         .dropna(subset=["raw"])
         .groupby(["raw", "std"])
         .agg(rows=("year", "size"), y_min=("year", "min"), y_max=("year", "max"))
         .reset_index())
    t["changed"] = t["raw"] != t["std"]
    t.to_csv(REPORTS / f"{name}_map.csv", index=False, encoding="utf-8-sig")
    print(f"{name}: unique raw={t['raw'].nunique()} -> unique std={t['std'].nunique()}, "
          f"changed values={int(t['changed'].sum())}")


def clean_desc(s):
    # علامت ? چسبیده به حروف فارسی = ی خراب‌شده
    t = s.str.replace(rf"(?<=[{PERSIAN}])\?|\?(?=[{PERSIAN}])", "\u06cc", regex=True)
    t = base_norm(t)
    return t.str.replace(r"^[\s\-\u2013\u0640]+", "", regex=True)  # حذف خط‌تیره‌های ابتدای شرح


# ---------------- اجرا ----------------
raw = pd.read_parquet(RAW_PATH)
n0 = len(raw)
df = raw.copy()
log_step("load raw", n0, len(df))

# 1. نوع داده‌ها
df["month"] = df["month"].astype("Int64")
df["load_ts"] = pd.to_datetime(df["load_ts"], errors="coerce")
assert df["load_ts"].notna().all(), "load_ts parse problem"
df["flow"] = df["flow"].astype("category")
df["granularity"] = df["granularity"].astype("category")
log_step("dtypes", n0, len(df), "month->Int64, load_ts->datetime")

# 2. flag کلید تجاری تکراری (حذف نمی‌کنیم)
key = ["flow", "year", "month", "granularity", "hs_code", "customs", "country"]
df["flag_bk_dup"] = df.duplicated(subset=key, keep=False)

# 3. متن‌ها (ستون‌های اصلی دست‌نخورده، ستون جدید می‌سازیم)
df["customs_std"] = standardize(df["customs"])
df["country_std"] = standardize(df["country"], COUNTRY_GROUPS)
save_map(df["customs"], df["customs_std"], df["year"], "customs")
save_map(df["country"], df["country_std"], df["year"], "country")

df["hs_desc_clean"] = clean_desc(df["hs_desc"])
df["flag_desc_missing"] = df["hs_desc"].isna()
df["flag_desc_corrupt"] = df["hs_desc"].str.contains(r"\?", regex=True, na=False)

df["_k"] = df["hs_desc_clean"].str.replace(KEY_CHARS, "", regex=True)
for label, col in [("raw", "hs_desc"), ("clean", "hs_desc_clean"), ("clean, no spaces", "_k")]:
    n = int((df.groupby("hs_code")[col].nunique() > 1).sum())
    print(f"HS codes with >1 description ({label}): {n}")
df = df.drop(columns="_k")


# شرح مرجع هر کد HS (پرتکرارترین شرح تمیزشده). فقط برای خواندن، نه برای گروه‌بندی
cnt = (df.dropna(subset=["hs_desc_clean"])
         .groupby(["hs_code", "hs_desc_clean"]).size()
         .reset_index(name="rows")
         .sort_values(["hs_code", "rows"], ascending=[True, False]))
hs_map = (cnt.drop_duplicates("hs_code")[["hs_code", "hs_desc_clean"]]
             .rename(columns={"hs_desc_clean": "hs_desc_std"}))
hs_map.to_csv(REPORTS / "hs_desc_map.csv", index=False, encoding="utf-8-sig")
df = df.merge(hs_map, on="hs_code", how="left")
df["hs_desc_final"] = df["hs_desc_clean"].fillna(df["hs_desc_std"])
df = df.drop(columns="hs_desc_std")
print("desc still missing after fill:", int(df["hs_desc_final"].isna().sum()))


# 4. flagها و ستون‌های کمکی
df["hs_chapter"] = df["hs_code"].str[:2]
df["ratio_rial_usd"] = df["value_rial"] / df["value_usd"].where(df["value_usd"] > 0)
df["flag_zero_weight"] = df["weight_kg"] == 0
df["flag_low_weight"] = (df["weight_kg"] > 0) & (df["weight_kg"] < LOW_WEIGHT_KG)
df["flag_usd_zero"] = df["value_usd"] == 0
df["flag_ratio_low"] = df["ratio_rial_usd"] < LOW_RATIO
df["flag_non_country"] = base_norm(df["country"]).isin(NON_COUNTRY)
df["flag_uv_ok"] = (df["weight_kg"] >= LOW_WEIGHT_KG) & (df["value_usd"] > 0)

print("\nflag counts:")
for c in [c for c in df.columns if c.startswith("flag_")]:
    print(f"  {c}: {int(df[c].sum()):,}")

# 5. کنترل‌ها: هیچ ردیفی گم نشده و ارزش‌ها دست نخورده‌اند
assert len(df) == n0
assert df["id"].is_unique
assert abs(df["value_usd"].sum() - raw["value_usd"].sum()) < 1
assert abs(df["weight_kg"].sum() - raw["weight_kg"].sum()) < 1
log_step("checks", n0, len(df), "ids unique, sums unchanged")

# 6. جدا کردن ماهانه و سالانه
monthly = df[df["granularity"] == "monthly"].reset_index(drop=True)
annual = df[df["granularity"] == "annual"].reset_index(drop=True)
assert len(monthly) + len(annual) == n0
monthly.to_parquet(INTERIM / "trade_monthly.parquet", index=False)
annual.to_parquet(INTERIM / "trade_annual.parquet", index=False)
log_step("split", n0, len(monthly) + len(annual),
         f"monthly={len(monthly):,} annual={len(annual):,}")

pd.DataFrame(log).to_csv(REPORTS / "cleaning_log.csv", index=False, encoding="utf-8-sig")
print("\nDone. Outputs in", INTERIM, "and", REPORTS)