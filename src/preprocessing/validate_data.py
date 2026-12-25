
import sys
from pathlib import Path
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]


def check(name, condition):
    if condition:
        print("OK    " + name)
    else:
        print("FAIL  " + name)
        raise AssertionError(f"Validation failed: {name}")


def validate_interim():
    print("\n" + "=" * 60)
    print("INTERIM DATA VALIDATION")
    print("=" * 60)

    raw = pd.read_parquet(
        ROOT / "src" / "data" / "trade-main.parquet",
        columns=["id", "value_usd", "weight_kg"]
    )

    m = pd.read_parquet(
        ROOT / "data" / "interim" / "trade_monthly.parquet"
    )

    a = pd.read_parquet(
        ROOT / "data" / "interim" / "trade_annual.parquet"
    )

    flags = [c for c in m.columns if c.startswith("flag_")]

    check(
        "rows monthly + annual == raw",
        len(m) + len(a) == len(raw)
    )

    check(
        "ids disjoint",
        set(m["id"]).isdisjoint(set(a["id"]))
    )

    check(
        "ids union == raw ids",
        set(m["id"]) | set(a["id"]) == set(raw["id"])
    )

    check(
        "monthly: month 1..12, no NA",
        m["month"].notna().all()
        and m["month"].between(1, 12).all()
    )

    check(
        "monthly years 1397..1402",
        m["year"].min() == 1397
        and m["year"].max() == 1402
    )

    check(
        "monthly has 72 distinct year-month",
        m.groupby(["year", "month"]).ngroups == 72
    )

    check(
        "annual: month all NA",
        a["month"].isna().all()
    )

    check(
        "annual years 1402..1404",
        a["year"].min() == 1402
        and a["year"].max() == 1404
    )

    check(
        "hs_code 8 digits (both)",
        m["hs_code"].str.fullmatch(r"\d{8}").all()
        and a["hs_code"].str.fullmatch(r"\d{8}").all()
    )

    check(
        "value_usd sum == raw",
        abs(
            m["value_usd"].sum()
            + a["value_usd"].sum()
            - raw["value_usd"].sum()
        ) < 1
    )

    check(
        "weight_kg sum == raw",
        abs(
            m["weight_kg"].sum()
            + a["weight_kg"].sum()
            - raw["weight_kg"].sum()
        ) < 1
    )

    check(
        "no NaN in flag columns",
        m[flags].isna().sum().sum() == 0
        and a[flags].isna().sum().sum() == 0
    )

    print("\nMonthly dtypes:\n", m.dtypes)

    print("\nMonthly rows per year:\n", m.groupby("year").size())


def validate_clean():
    print("\n" + "=" * 60)
    print("FINAL CLEAN DATA VALIDATION")
    print("=" * 60)

    m = pd.read_parquet(
        ROOT / "data" / "clean" / "trade_monthly_clean.parquet"
    )

    a = pd.read_parquet(
        ROOT / "data" / "clean" / "trade_annual_clean.parquet"
    )

    print(
        "rows:",
        len(m),
        len(a),
        len(m) + len(a),
        "(expected 1909703 346767 2256470)"
    )

    print(
        "usd > 0:",
        bool((m.value_usd > 0).all()),
        bool((a.value_usd > 0).all())
    )

    print(
        "ids unique:",
        m.id.is_unique,
        a.id.is_unique,
        set(m.id).isdisjoint(set(a.id))
    )

    print(
        "months:",
        m.groupby(["year", "month"]).ngroups,
        "(expected 72)"
    )

    print(
        "flag_uv_ok rows:",
        int(m.flag_uv_ok.sum()),
        int(a.flag_uv_ok.sum())
    )


if __name__ == "__main__":
    validate_interim()
    validate_clean()
