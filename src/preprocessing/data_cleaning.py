import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from preprocessing.config import load_settings
except ImportError:  # direct script execution
    from config import load_settings

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT / "src" / "data" / "trade-main.parquet"
INTERIM = ROOT / "data" / "interim"
REPORTS = ROOT / "reports" / "data_quality"
INTERIM.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

LOW_WEIGHT_KG = 1.0
LOW_RATIO = 30000.0
RATIO_UNUSUAL_QUANTILE = 0.001
RATIO_MIN_GROUP_ROWS = 100
NON_COUNTRY = ["سایر کشورهای خارجی", "کشورخارجی", "مناطق آزاد", "مناطق ویژه"]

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
PERSIAN = "؀-ۿ"
KEY_CHARS = r"[\s\u200c\-\u0640]"


def log_step(log, step, before, after, note=""):
    log.append({"step": step, "rows_before": before, "rows_after": after, "note": note})
    print(f"[{step}] {before:,} -> {after:,} {note}")


def base_norm(s):
    return (s.str.replace("\u00ad", "", regex=False)
             .str.replace("\u064a", "\u06cc", regex=False)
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
    vals = pd.Series(counts.index)
    keys = vals.str.replace(KEY_CHARS, "", regex=True)
    canon = vals.groupby(keys).first()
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
    pattern = rf"(?<=[{PERSIAN}])\?|\?(?=[{PERSIAN}])"
    t = s
    for _ in range(3):
        new = t.str.replace(pattern, "\u06cc", regex=True)
        if new.equals(t):
            break
        t = new
    t = base_norm(t)
    return t.str.replace(r"^[\s\-\u2013\u0640]+", "", regex=True)


def ratio_bounds(df, quantile, min_rows):
    valid = np.isfinite(df["ratio_rial_usd"]) & (df["ratio_rial_usd"] > 0)
    g = df.loc[valid].groupby(["year", "flow"])["ratio_rial_usd"]
    bounds = pd.concat(
        [g.quantile(quantile), g.quantile(1 - quantile), g.size()],
        axis=1,
    )
    bounds.columns = ["ratio_q_low", "ratio_q_high", "ratio_group_n"]
    return df.join(bounds, on=["year", "flow"])


def run_data_cleaning():
    log = []
    cfg = load_settings().get("preprocessing", {})
    low_weight_kg = float(cfg.get("low_weight_kg", LOW_WEIGHT_KG))
    low_ratio = float(cfg.get("ratio_low_threshold", LOW_RATIO))
    ratio_quantile = float(cfg.get("ratio_unusual_quantile", RATIO_UNUSUAL_QUANTILE))
    ratio_min_rows = int(cfg.get("ratio_min_group_rows", RATIO_MIN_GROUP_ROWS))
    non_country = cfg.get("non_country_values", NON_COUNTRY)

    raw = pd.read_parquet(RAW_PATH)
    n0 = len(raw)
    df = raw.copy()
    log_step(log, "load raw", n0, len(df))

    df["month"] = df["month"].astype("Int64")
    df["load_ts"] = pd.to_datetime(df["load_ts"], errors="coerce")
    assert df["load_ts"].notna().all(), "load_ts parse problem"
    df["flow"] = df["flow"].astype("category")
    df["granularity"] = df["granularity"].astype("category")
    log_step(log, "dtypes", n0, len(df), "month->Int64, load_ts->datetime")

    customs_raw = df["customs"].copy()
    country_raw = df["country"].copy()
    df["customs_std"] = standardize(customs_raw)
    df["country_std"] = standardize(country_raw, COUNTRY_GROUPS)
    save_map(customs_raw, df["customs_std"], df["year"], "customs")
    save_map(country_raw, df["country_std"], df["year"], "country")

    df["customs_raw"] = customs_raw
    df["country_raw"] = country_raw
    df["customs"] = df["customs_std"]
    df["country"] = df["country_std"]
    df = df.drop(columns=["customs_std", "country_std"])

    key = ["flow", "year", "month", "granularity", "hs_code", "customs", "country"]
    df["flag_bk_dup"] = df.duplicated(subset=key, keep=False)

    df["country_key"] = base_norm(df["country"]).str.replace(KEY_CHARS, "", regex=True)
    non_country_keys = set(
        base_norm(pd.Series(non_country)).str.replace(KEY_CHARS, "", regex=True)
    )
    df["flag_non_country"] = df["country_key"].isin(non_country_keys)
    df["country_group"] = "country"
    df.loc[df["country"].isna(), "country_group"] = "unknown"
    df.loc[df["flag_non_country"], "country_group"] = "aggregate_region"

    df["hs_code"] = df["hs_code"].astype("string").str.strip()
    df["hs_desc_clean"] = clean_desc(df["hs_desc"])
    df["flag_desc_missing"] = df["hs_desc"].isna()
    df["flag_desc_corrupt"] = df["hs_desc"].str.contains(r"\?", regex=True, na=False)

    cnt = (df.dropna(subset=["hs_desc_clean"])
            .groupby(["hs_code", "hs_desc_clean"]).size()
            .reset_index(name="rows"))
    cnt["has_q"] = cnt["hs_desc_clean"].str.contains(r"\?", regex=True, na=False)
    cnt = cnt.sort_values(
        ["hs_code", "has_q", "rows"],
        ascending=[True, True, False],
    )
    hs_map = (cnt.drop_duplicates("hs_code")
                .rename(columns={"hs_desc_clean": "hs_desc_std"})
                [["hs_code", "hs_desc_std", "rows", "has_q"]])
    hs_map.to_csv(REPORTS / "hs_desc_map.csv", index=False, encoding="utf-8-sig")
    desc_map = hs_map.set_index("hs_code")["hs_desc_std"]
    df["hs_desc_final"] = df["hs_code"].map(desc_map).fillna(df["hs_desc_clean"])
    df["flag_desc_final_missing"] = df["hs_desc_final"].isna()
    df["flag_desc_final_corrupt"] = df["hs_desc_final"].str.contains(r"\?", regex=True, na=False)
    print("desc still missing after canonical fill:", int(df["hs_desc_final"].isna().sum()))

    df["hs_chapter"] = df["hs_code"].str[:2]
    df["hs_heading"] = df["hs_code"].str[:4]
    df["ratio_rial_usd"] = df["value_rial"] / df["value_usd"].where(df["value_usd"] > 0)

    df = ratio_bounds(df, ratio_quantile, ratio_min_rows)
    ratio = df["ratio_rial_usd"]
    df["flag_ratio_invalid"] = ~np.isfinite(ratio) | (ratio <= 0)
    df["flag_ratio_low"] = (ratio < low_ratio) & ~df["flag_ratio_invalid"]
    df["flag_ratio_unusual"] = (
        np.isfinite(ratio)
        & (ratio > 0)
        & (df["ratio_group_n"].fillna(0) >= ratio_min_rows)
        & ((ratio < df["ratio_q_low"]) | (ratio > df["ratio_q_high"]))
    )
    df = df.drop(columns=["ratio_q_low", "ratio_q_high", "ratio_group_n"])

    df["flag_zero_weight"] = df["weight_kg"] == 0
    df["flag_low_weight"] = (df["weight_kg"] > 0) & (df["weight_kg"] < low_weight_kg)
    df["flag_usd_zero"] = df["value_usd"] == 0
    df["flag_usd_nonpositive"] = df["value_usd"] <= 0
    df["flag_weight_invalid"] = ~np.isfinite(df["weight_kg"]) | (df["weight_kg"] < 0)
    df["flag_value_rial_invalid"] = ~np.isfinite(df["value_rial"]) | (df["value_rial"] < 0)
    df["flag_value_usd_invalid"] = ~np.isfinite(df["value_usd"]) | (df["value_usd"] < 0)
    df["flag_uv_ok"] = (
        (df["weight_kg"] >= low_weight_kg)
        & (df["value_usd"] > 0)
        & ~df["flag_weight_invalid"]
        & ~df["flag_value_usd_invalid"]
    )

    print("\nflag counts:")
    for c in [c for c in df.columns if c.startswith("flag_")]:
        print(f"  {c}: {int(df[c].sum()):,}")

    assert len(df) == n0
    assert df["id"].is_unique
    assert abs(df["value_usd"].sum() - raw["value_usd"].sum()) < 1
    assert abs(df["weight_kg"].sum() - raw["weight_kg"].sum()) < 1
    log_step(log, "checks", n0, len(df), "ids unique, sums unchanged")

    monthly = df[df["granularity"] == "monthly"].reset_index(drop=True)
    annual = df[df["granularity"] == "annual"].reset_index(drop=True)
    assert len(monthly) + len(annual) == n0
    monthly.to_parquet(INTERIM / "trade_monthly.parquet", index=False)
    annual.to_parquet(INTERIM / "trade_annual.parquet", index=False)
    log_step(log, "split", n0, len(monthly) + len(annual),
         f"monthly={len(monthly):,} annual={len(annual):,}")

    pd.DataFrame(log).to_csv(REPORTS / "cleaning_log.csv", index=False, encoding="utf-8-sig")
    print("\nDone. Outputs in", INTERIM, "and", REPORTS)


if __name__ == "__main__":
    run_data_cleaning()
