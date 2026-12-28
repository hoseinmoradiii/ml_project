from __future__ import annotations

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
PROCESSED = ROOT / "data" / "processed"
CLEAN = ROOT / "data" / "clean"
FE_REPORTS = ROOT / "reports" / "feature_engineering"

GROUP_KEYS = ["industry_id", "flow", "hs_heading"]


def check(name, condition):
    if condition:
        print("OK    " + name)
    else:
        print("FAIL  " + name)
        raise AssertionError(f"Feature-engineering validation failed: {name}")


def _rolling_mean_shift1(series: pd.Series, window: int) -> pd.Series:
    return series.shift(1).rolling(window, min_periods=window).mean()


def validate_feature_engineering() -> dict:
    FE_REPORTS.mkdir(parents=True, exist_ok=True)
    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING VALIDATION")
    print("=" * 60)

    panel_path = PROCESSED / "panel_heading_monthly.parquet"
    industry_path = PROCESSED / "panel_industry_monthly.parquet"
    macro_path = PROCESSED / "macro_nerkhara_monthly.parquet"
    for path in (panel_path, industry_path, macro_path):
        check(f"{path.name} exists", path.exists())

    panel = pd.read_parquet(panel_path)
    industry = pd.read_parquet(industry_path)
    macro = pd.read_parquet(macro_path)
    clean_years = pd.read_parquet(CLEAN / "trade_monthly_clean.parquet", columns=["year"])["year"]

    check("heading panel keys unique", not panel.duplicated(GROUP_KEYS + ["ym"]).any())
    check("heading panel flows valid", panel["flow"].isin(["import", "export"]).all())
    check("heading panel ym within clean monthly", panel["ym"].between(clean_years.min() * 100 + 1, clean_years.max() * 100 + 12).all())
    check("heading panel has hs_chapter", panel["hs_chapter"].notna().all())
    check("heading panel n_records nonnegative", (panel["n_records"] >= 0).all())
    check("industry panel keys unique", not industry.duplicated(["industry_id", "ym"]).any())
    check("industry panel ym count", industry["ym"].nunique() == macro["ym"].nunique())

    check("cost targets only on import", panel.loc[panel["flow"] == "export", "target_cost_h1"].isna().all())
    check("export targets only on export", panel.loc[panel["flow"] == "import", "target_export_uv_h1"].isna().all())

    max_ym = panel.groupby(GROUP_KEYS)["ym"].transform("max")
    check(
        "cost target h1 NaN at series end",
        panel.loc[(panel["flow"] == "import") & (panel["ym"] == max_ym), "target_cost_h1"].isna().all(),
    )
    check(
        "export target h1 NaN at series end",
        panel.loc[(panel["flow"] == "export") & (panel["ym"] == max_ym), "target_export_uv_h1"].isna().all(),
    )

    sample = panel[(panel["industry_id"] == "chemicals_petrochem") & (panel["flow"] == "import") & (panel["hs_heading"] == "2901")].sort_values("ym")
    if len(sample) >= 8:
        expected = _rolling_mean_shift1(sample["log_uv_weighted_usd"], 3)
        check(
            "uv_roll_mean_3m uses shift(1).rolling(3)",
            np.allclose(sample["uv_roll_mean_3m"], expected, equal_nan=True),
        )
    else:
        print("SKIP  uv_roll_mean_3m spot check (sample too small)")

    check("macro has 72 Jalali months", len(macro) == 72 and macro["ym"].is_unique)
    check("macro USD populated", macro["usd_mkt_mean"].notna().all())
    check("macro EUR/Brent unavailable for panel years", macro["eur_mkt_mean"].isna().all() and macro["brent_mean"].isna().all())
    check("macro dlog USD populated after first year", macro.loc[macro["ym"] > 139712, "dlog_usd_mkt_1m"].notna().all())

    check("industry margin target formula spot", np.allclose(
        industry["target_margin_h1"],
        (industry.groupby("industry_id")["export_log_uv_weighted_usd"].shift(-1) - industry["export_log_uv_weighted_usd"])
        - (industry.groupby("industry_id")["import_log_uv_weighted_usd"].shift(-1) - industry["import_log_uv_weighted_usd"]),
        equal_nan=True,
    ))

    summary = {
        "heading_rows": len(panel),
        "heading_entities": int(panel.groupby(GROUP_KEYS).ngroups),
        "industry_rows": len(industry),
        "macro_rows": len(macro),
        "usd_mkt_nonnull": int(macro["usd_mkt_mean"].notna().sum()),
        "eur_mkt_nonnull": int(macro["eur_mkt_mean"].notna().sum()),
        "brent_nonnull": int(macro["brent_mean"].notna().sum()),
    }
    pd.Series(summary).to_csv(FE_REPORTS / "feature_engineering_validation.csv")
    print(summary)
    return summary


if __name__ == "__main__":
    validate_feature_engineering()
