import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT / "src" / "data" / "trade-main.parquet"
INTERIM = ROOT / "data" / "interim"
CLEAN = ROOT / "data" / "clean"
REPORTS = ROOT / "reports" / "data_quality"

CRITICAL_COLS = [
    "flow", "year", "hs_code", "customs", "country",
    "weight_kg", "value_rial", "value_usd",
]
SUM_COLS = ["value_usd", "weight_kg", "value_rial"]


def check(name, condition):
    if condition:
        print("OK    " + name)
    else:
        print("FAIL  " + name)
        raise AssertionError(f"Validation failed: {name}")


def _flag_cols(df):
    return [c for c in df.columns if c.startswith("flag_")]


def _sum_close(a, b, rtol=1e-12, atol=1.0):
    return abs(a - b) <= max(atol, abs(b) * rtol)


def _check_common(df, label, monthly=False):
    check(f"{label}: no NA in critical columns", df[CRITICAL_COLS].isna().sum().sum() == 0)
    check(f"{label}: flow values valid", df["flow"].isin(["import", "export"]).all())
    check(f"{label}: granularity value valid", df["granularity"].astype(str).isin(["monthly", "annual"]).all())
    check(f"{label}: hs_code 8 digits", df["hs_code"].str.fullmatch(r"\d{8}").all())
    check(f"{label}: hs_chapter consistent", (df["hs_chapter"] == df["hs_code"].str[:2]).all())
    check(f"{label}: hs_heading consistent", (df["hs_heading"] == df["hs_code"].str[:4]).all())
    check(f"{label}: weight/value fields nonnegative", (df["weight_kg"] >= 0).all() and (df["value_rial"] >= 0).all() and (df["value_usd"] >= 0).all())
    check(f"{label}: desc-final missing flag consistent", (df["flag_desc_final_missing"] == df["hs_desc_final"].isna()).all())
    check(f"{label}: non-country flag consistent", (df["flag_non_country"] == (df["country_group"] == "aggregate_region")).all())
    check(f"{label}: no NA in flag columns", df[_flag_cols(df)].isna().sum().sum() == 0)
    if monthly:
        check(f"{label}: month 1..12 no NA", df["month"].notna().all() and df["month"].between(1, 12).all())
    else:
        check(f"{label}: month all NA", df["month"].isna().all())


def validate_interim():
    print("\n" + "=" * 60)
    print("INTERIM DATA VALIDATION")
    print("=" * 60)

    raw = pd.read_parquet(
        RAW_PATH,
        columns=["id", "granularity", "flow", "year", "month", "hs_code"] + SUM_COLS,
    )
    m = pd.read_parquet(INTERIM / "trade_monthly.parquet")
    a = pd.read_parquet(INTERIM / "trade_annual.parquet")

    raw_m = raw[raw["granularity"] == "monthly"]
    raw_a = raw[raw["granularity"] == "annual"]

    check("rows monthly == raw monthly", len(m) == len(raw_m))
    check("rows annual == raw annual", len(a) == len(raw_a))
    check("ids disjoint", set(m["id"]).isdisjoint(set(a["id"])))
    check("ids union == raw ids", set(m["id"]) | set(a["id"]) == set(raw["id"]))

    _check_common(m, "monthly", monthly=True)
    _check_common(a, "annual", monthly=False)

    check("monthly year range matches raw", (m["year"].min(), m["year"].max()) == (raw_m["year"].min(), raw_m["year"].max()))
    check("annual year range matches raw", (a["year"].min(), a["year"].max()) == (raw_a["year"].min(), raw_a["year"].max()))
    check("monthly periods match raw", m.groupby(["year", "month"]).ngroups == raw_m.groupby(["year", "month"]).ngroups)

    for col in SUM_COLS:
        total = m[col].sum() + a[col].sum()
        check(f"{col} sum == raw", _sum_close(total, raw[col].sum()))

    expected_uv = (
        (m["weight_kg"] >= 1.0)
        & (m["value_usd"] > 0)
        & ~m["flag_weight_invalid"]
        & ~m["flag_value_usd_invalid"]
    )
    check("monthly flag_uv_ok consistent", (m["flag_uv_ok"] == expected_uv).all())
    expected_uv_a = (
        (a["weight_kg"] >= 1.0)
        & (a["value_usd"] > 0)
        & ~a["flag_weight_invalid"]
        & ~a["flag_value_usd_invalid"]
    )
    check("annual flag_uv_ok consistent", (a["flag_uv_ok"] == expected_uv_a).all())

    print("\nMonthly dtypes:\n", m.dtypes)
    print("\nMonthly rows per year:\n", m.groupby("year").size())


def _validate_clean_table(name, clean, interim):
    removed_path = REPORTS / f"removed_rows_{name}.csv"
    check(f"{name}: removed-rows report exists", removed_path.exists())
    removed = pd.read_csv(removed_path)

    check(f"{name}: row reconciliation", len(clean) + len(removed) == len(interim))
    check(f"{name}: clean ids unique", clean["id"].is_unique)
    check(
        f"{name}: removed ids == interim-clean ids",
        set(removed["id"]) == set(interim["id"]) - set(clean["id"]),
    )

    for col in SUM_COLS:
        check(
            f"{name}: {col} sum reconciles",
            _sum_close(clean[col].sum() + removed[col].sum(), interim[col].sum()),
        )

    check(f"{name}: value_usd strictly positive", (clean["value_usd"] > 0).all())
    check(f"{name}: no invalid numeric flags remain", not clean[["flag_weight_invalid", "flag_value_rial_invalid", "flag_value_usd_invalid"]].any().any())
    check(f"{name}: no nonpositive USD flag remains", not clean["flag_usd_nonpositive"].any())
    check(f"{name}: price-extreme rows excluded from uv_ok", (clean.loc[clean["flag_price_extreme"], "flag_uv_ok"] == False).all())
    check(f"{name}: uv_ok rows have usable weight/usd", (clean.loc[clean["flag_uv_ok"], "weight_kg"] >= 1.0).all() and (clean.loc[clean["flag_uv_ok"], "value_usd"] > 0).all())
    check(
        f"{name}: strict uv flag consistent",
        (clean["flag_uv_ok_strict"] == (clean["flag_uv_ok"] & ~clean["flag_uv_outlier_20x"])).all(),
    )
    check(
        f"{name}: strict uv is subset of uv_ok",
        clean.loc[clean["flag_uv_ok_strict"], "flag_uv_ok"].all(),
    )

    _check_common(clean, name, monthly=(name == "monthly"))


def validate_clean():
    print("\n" + "=" * 60)
    print("FINAL CLEAN DATA VALIDATION")
    print("=" * 60)

    m = pd.read_parquet(CLEAN / "trade_monthly_clean.parquet")
    a = pd.read_parquet(CLEAN / "trade_annual_clean.parquet")
    im = pd.read_parquet(INTERIM / "trade_monthly.parquet")
    ia = pd.read_parquet(INTERIM / "trade_annual.parquet")

    check("ids disjoint across clean tables", set(m["id"]).isdisjoint(set(a["id"])))
    interim_ids = set(im["id"]) | set(ia["id"])
    clean_ids = set(m["id"]) | set(a["id"])
    check("clean ids are a subset of interim ids", clean_ids <= interim_ids)

    _validate_clean_table("monthly", m, im)
    _validate_clean_table("annual", a, ia)

    check(
        "monthly periods preserved",
        m.groupby(["year", "month"]).ngroups == im.groupby(["year", "month"]).ngroups,
    )
    check(
        "monthly year-month set preserved",
        set(zip(m["year"], m["month"])) == set(zip(im["year"], im["month"])),
    )

    print("\nClean rows:", len(m), len(a), len(m) + len(a))
    print("Monthly desc-final missing:", int(m["flag_desc_final_missing"].sum()))
    print("Annual desc-final missing:", int(a["flag_desc_final_missing"].sum()))
    print("Monthly flag_uv_ok rows:", int(m["flag_uv_ok"].sum()))
    print("Annual flag_uv_ok rows:", int(a["flag_uv_ok"].sum()))
    print("Monthly flag_ratio_unusual rows:", int(m["flag_ratio_unusual"].sum()))
    print("Annual flag_ratio_unusual rows:", int(a["flag_ratio_unusual"].sum()))


if __name__ == "__main__":
    validate_interim()
    validate_clean()
