import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
INTERIM = ROOT / "data" / "interim"
CLEAN = ROOT / "data" / "clean"
REPORTS = ROOT / "reports" / "data_quality"
CLEAN.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

EXTREME_RATIO = 1000   
MIN_ROWS_CODE = 10     


def process(name):
    df = pd.read_parquet(INTERIM / f"trade_{name}.parquet")
    df["flow"] = df["flow"].astype(str)
    n0 = len(df)
    print(f"\n{'=' * 60}\n{name}: {n0:,} rows\n{'=' * 60}")

    uv = (df["value_usd"] / df["weight_kg"]).where(df["flag_uv_ok"])
    df["log_uv"] = np.log(uv)
    g = df.groupby(["flow", "hs_code"])["log_uv"]
    df["log_dev"] = df["log_uv"] - g.transform("median")
    trusted = g.transform("count") >= MIN_ROWS_CODE

    extreme = (df["log_dev"].abs() >= np.log(EXTREME_RATIO)) & trusted
    usd_zero = df["value_usd"] <= 0

    e = df[extreme]
    print(f"price-extreme rows: {len(e):,} | their USD: {e['value_usd'].sum() / 1e6:,.1f}M "
          f"of {df['value_usd'].sum() / 1e9:,.1f}B total")
    print(f"  unit value too HIGH: {int((e['log_dev'] > 0).sum()):,} | too LOW: {int((e['log_dev'] < 0).sum()):,}")
    print(f"  weight <= 10 kg: {int((e['weight_kg'] <= 10).sum()):,} | weight exactly 1 kg: {int((e['weight_kg'] == 1).sum()):,}")
    print("  top HS codes:", e["hs_code"].value_counts().head(8).to_dict())

    df["flag_price_extreme"] = extreme
    df["flag_uv_ok"] = df["flag_uv_ok"] & ~extreme

    #  دلار صفر حذف می‌شود
    drop = usd_zero
    removed = df[drop].copy()
    removed["reason"] = "usd_zero"
    removed.drop(columns=["log_uv", "log_dev"]).to_csv(
        REPORTS / f"removed_rows_{name}.csv", index=False, encoding="utf-8-sig")

    clean = df[~drop].drop(columns=["log_uv", "log_dev"]).reset_index(drop=True)
    assert len(clean) == n0 - int(drop.sum())
    assert clean["id"].is_unique
    clean.to_parquet(CLEAN / f"trade_{name}_clean.parquet", index=False)
    print(f"removed (usd_zero): {int(drop.sum())} | flagged price-extreme: {int(extreme.sum())} "
          f"| saved {len(clean):,} rows")
    return {"table": name, "rows_before": n0, "removed_usd_zero": int(drop.sum()),
            "flagged_price_extreme": int(extreme.sum()), "rows_after": len(clean)}


def run_final_cleaning():
    summary = pd.DataFrame([
        process(n) for n in ["monthly", "annual"]
    ])

    summary.to_csv(
        REPORTS / "final_cleaning_log.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n", summary.to_string(index=False))


if __name__ == "__main__":
    run_final_cleaning()