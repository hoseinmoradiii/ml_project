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
INTERIM = ROOT / "data" / "interim"
CLEAN = ROOT / "data" / "clean"
REPORTS = ROOT / "reports" / "data_quality"
CLEAN.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)


def process(name, cfg):
    df = pd.read_parquet(INTERIM / f"trade_{name}.parquet")
    df["flow"] = df["flow"].astype(str)
    df["hs_heading"] = df["hs_code"].str[:4]
    n0 = len(df)
    print(f"\n{'=' * 60}\n{name}: {n0:,} rows\n{'=' * 60}")

    uv = (df["value_usd"] / df["weight_kg"]).where(df["flag_uv_ok"])
    work = df.assign(log_uv=np.log(uv))

    min_rows = int(cfg.get("min_rows_code", 10))
    fallback_min_rows = int(cfg.get("fallback_min_rows", 30))
    extreme_ratio = float(cfg.get("outlier_ratio", 1000.0))

    code_stats = (
        work.groupby(["flow", "hs_code"])["log_uv"]
        .agg(code_median="median", code_count="count")
    )
    heading_stats = (
        work.groupby(["flow", "hs_heading"])["log_uv"]
        .agg(head_median="median", head_count="count")
    )
    code_q1 = (
        work.groupby(["flow", "hs_code"])["log_uv"]
        .quantile(0.25)
        .rename("code_q1")
        .reset_index()
    )
    code_q3 = (
        work.groupby(["flow", "hs_code"])["log_uv"]
        .quantile(0.75)
        .rename("code_q3")
        .reset_index()
    )
    code_q = code_q1.merge(code_q3, on=["flow", "hs_code"], how="left")
    head_q1 = (
        work.groupby(["flow", "hs_heading"])["log_uv"]
        .quantile(0.25)
        .rename("head_q1")
        .reset_index()
    )
    head_q3 = (
        work.groupby(["flow", "hs_heading"])["log_uv"]
        .quantile(0.75)
        .rename("head_q3")
        .reset_index()
    )
    heading_q = head_q1.merge(head_q3, on=["flow", "hs_heading"], how="left")
    work = work.join(code_stats, on=["flow", "hs_code"])
    work = work.join(heading_stats, on=["flow", "hs_heading"])
    work = work.merge(code_q, on=["flow", "hs_code"], how="left")
    work = work.merge(heading_q, on=["flow", "hs_heading"], how="left")

    use_heading = work["code_count"].fillna(0) < min_rows
    ref_median = work["head_median"].where(use_heading, work["code_median"])
    ref_count = work["head_count"].where(use_heading, work["code_count"])
    ref_q1 = work["head_q1"].where(use_heading, work["code_q1"])
    ref_q3 = work["head_q3"].where(use_heading, work["code_q3"])
    min_required = pd.Series(np.where(use_heading, fallback_min_rows, min_rows), index=work.index)
    trusted = ref_count.fillna(0) >= min_required
    log_dev = work["log_uv"] - ref_median
    extreme = trusted & (log_dev.abs() >= np.log(extreme_ratio))
    outlier_20x = trusted & (log_dev.abs() >= np.log(20.0))
    iqr = ref_q3 - ref_q1
    outlier_iqr = trusted & (iqr > 0) & (
        (work["log_uv"] < ref_q1 - 3.0 * iqr)
        | (work["log_uv"] > ref_q3 + 3.0 * iqr)
    )

    numeric_cols = ["weight_kg", "value_rial", "value_usd"]
    finite = work[numeric_cols].apply(np.isfinite).all(axis=1)
    negative = (work[numeric_cols] < 0).any(axis=1)
    invalid_numeric = ~(finite & ~negative)
    usd_nonpositive = work["value_usd"] <= 0
    drop = invalid_numeric | usd_nonpositive

    e = work[extreme]
    print(f"price-extreme rows: {len(e):,} | their USD: {e['value_usd'].sum() / 1e6:,.1f}M "
          f"of {df['value_usd'].sum() / 1e9:,.1f}B total")
    print(f"  unit value too HIGH: {int((log_dev.loc[e.index] > 0).sum()):,} "
          f"| too LOW: {int((log_dev.loc[e.index] < 0).sum()):,}")
    print(f"  weight <= 10 kg: {int((e['weight_kg'] <= 10).sum()):,} | weight exactly 1 kg: {int((e['weight_kg'] == 1).sum()):,}")
    print(f"  fallback heading groups used: {int(use_heading.sum()):,} rows | trusted reference rows: {int(trusted.sum()):,}")
    print("  top HS codes:", e["hs_code"].value_counts().head(8).to_dict())

    work["flag_price_extreme"] = extreme
    work["flag_uv_outlier_20x"] = outlier_20x
    work["flag_uv_outlier_iqr"] = outlier_iqr
    work["flag_uv_ok"] = (
        work["flag_uv_ok"]
        & ~extreme
        & finite
        & ~negative
        & (work["value_usd"] > 0)
    )
    work["flag_uv_ok_strict"] = work["flag_uv_ok"] & ~work["flag_uv_outlier_20x"]

    removed = work[drop].copy()
    removed["reason"] = np.select(
        [invalid_numeric.loc[removed.index], usd_nonpositive.loc[removed.index]],
        ["invalid_numeric", "usd_nonpositive"],
        default="",
    )
    removed.drop(columns=[
        "log_uv", "code_median", "code_count", "head_median", "head_count",
        "code_q1", "code_q3", "head_q1", "head_q3",
    ]).to_csv(
        REPORTS / f"removed_rows_{name}.csv", index=False, encoding="utf-8-sig"
    )

    clean = (
        work[~drop]
        .drop(columns=[
            "log_uv", "code_median", "code_count", "head_median", "head_count",
            "code_q1", "code_q3", "head_q1", "head_q3",
        ])
        .reset_index(drop=True)
    )
    assert len(clean) == n0 - int(drop.sum())
    assert clean["id"].is_unique
    clean.to_parquet(CLEAN / f"trade_{name}_clean.parquet", index=False)
    print(f"removed invalid/nonpositive: {int(drop.sum()):,} | flagged price-extreme: {int(extreme.sum()):,} "
          f"| saved {len(clean):,} rows")
    return {
        "table": name,
        "rows_before": n0,
        "removed_invalid_or_nonpositive": int(drop.sum()),
        "flagged_price_extreme": int(extreme.sum()),
        "flagged_uv_outlier_20x": int(clean["flag_uv_outlier_20x"].sum()),
        "flagged_uv_outlier_iqr": int(clean["flag_uv_outlier_iqr"].sum()),
        "flag_uv_ok_strict_rows": int(clean["flag_uv_ok_strict"].sum()),
        "rows_after": len(clean),
    }


def run_final_cleaning():
    cfg = load_settings().get("preprocessing", {})
    summary = pd.DataFrame([
        process(n, cfg) for n in ["monthly", "annual"]
    ])

    summary.to_csv(
        REPORTS / "final_cleaning_log.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n", summary.to_string(index=False))


if __name__ == "__main__":
    run_final_cleaning()
