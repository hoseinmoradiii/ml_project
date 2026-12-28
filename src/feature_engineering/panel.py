from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from preprocessing.config import load_settings
    from feature_engineering.macro import build_macro_monthly
except ImportError:  # direct script execution
    from config import load_settings
    from macro import build_macro_monthly

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
CLEAN = ROOT / "data" / "clean"
PROCESSED = ROOT / "data" / "processed"
DQ_REPORTS = ROOT / "reports" / "data_quality"
FE_REPORTS = ROOT / "reports" / "feature_engineering"

LOAD_COLS = [
    "id", "flow", "year", "month", "hs_code", "hs_chapter", "hs_heading",
    "country", "customs", "weight_kg", "value_rial", "value_usd",
    "flag_non_country", "flag_bk_dup", "flag_zero_weight",
    "flag_uv_outlier_20x", "flag_uv_ok_strict",
]

GROUP_KEYS = ["industry_id", "flow", "hs_heading"]
AGG_KEYS = GROUP_KEYS + ["ym"]

LAG_BASE_COLS = [
    "log_uv_weighted_usd", "dlog_uv_1m", "log_total_value_usd",
    "log_total_weight_kg", "hhi_country", "dlog_usd_mkt_1m",
    "dlog_brent_1m", "fx_market_to_customs_log_gap",
]

FFILL_COLS = [
    "uv_weighted_usd", "uv_median_usd", "uv_iqr_log", "uv_weighted_vs_median_ratio",
    "log_uv_weighted_usd", "total_value_usd", "total_weight_kg",
    "log_total_value_usd", "log_total_weight_kg",
    "avg_shipment_weight_kg", "avg_shipment_value_usd",
    "hhi_country", "top1_country_share", "top3_country_share",
    "n_active_countries", "non_country_usd_share",
    "hhi_customs", "n_active_customs", "n_active_hs8",
    "implied_customs_fx",
]


def _month_index(ym):
    arr = np.asarray(ym)
    return (arr // 100) * 12 + (arr % 100) - 1


def _ym_from_month_index(mi: int) -> int:
    year, month0 = divmod(int(mi), 12)
    return year * 100 + month0 + 1


def _max_gap_months(ym_values) -> int:
    mi = np.unique(_month_index(np.asarray(ym_values, dtype="int64")))
    if len(mi) <= 1:
        return 0
    return int(np.max(np.diff(mi) - 1))


def _industry_mapping(settings: dict) -> dict[str, str]:
    mapping = {}
    for industry_id, spec in settings.get("industries", {}).items():
        for flow in ("import", "export"):
            chapters = spec.get(f"{flow}_chapters", [])
            for chapter in chapters:
                mapping[f"{flow}|{chapter}"] = industry_id
    return mapping


def _add_industry(df: pd.DataFrame, settings: dict) -> pd.DataFrame:
    mapping = _industry_mapping(settings)
    key = df["flow"].astype(str) + "|" + df["hs_chapter"].astype(str)
    df = df.copy()
    df["industry_id"] = key.map(mapping)
    df["ym"] = df["year"].astype("int64") * 100 + df["month"].astype("int64")
    return df


def _continuity_stats(df: pd.DataFrame, level: str) -> pd.DataFrame:
    keys = ["industry_id", "flow", level]
    meta = "hs_chapter" if level == "hs_heading" else "hs_heading"
    stats = (
        df.groupby(keys, sort=False)
        .agg(
            active_months=("ym", "nunique"),
            min_ym=("ym", "min"),
            max_ym=("ym", "max"),
            total_usd=("value_usd", "sum"),
            **{meta: (meta, "first")},
        )
        .reset_index()
    )
    gaps = (
        df.groupby(keys, sort=False)["ym"]
        .apply(_max_gap_months)
        .rename("max_gap_months")
        .reset_index()
    )
    stats = stats.merge(gaps, on=keys, how="left")
    stats["mi_min"] = _month_index(stats["min_ym"])
    stats["mi_max"] = _month_index(stats["max_ym"])
    stats["full_72"] = stats["active_months"] == 72
    stats["covers_60"] = stats["active_months"] >= 60
    return stats


def build_continuity_reports(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    DQ_REPORTS.mkdir(parents=True, exist_ok=True)
    heading = _continuity_stats(df, "hs_heading")
    heading = heading.rename(columns={"hs_heading": "hs_heading"})
    heading_out = heading[
        ["industry_id", "flow", "hs_chapter", "hs_heading", "active_months",
         "max_gap_months", "min_ym", "max_ym", "full_72", "covers_60", "total_usd"]
    ].sort_values(["industry_id", "flow", "active_months", "hs_heading"], ascending=[True, True, False, True])
    heading_out.to_csv(DQ_REPORTS / "hs_heading_continuity.csv", index=False, encoding="utf-8-sig")

    code = _continuity_stats(df, "hs_code")
    code_out = code[
        ["industry_id", "flow", "hs_heading", "hs_code", "active_months",
         "max_gap_months", "min_ym", "max_ym", "full_72", "covers_60", "total_usd"]
    ].sort_values(["industry_id", "flow", "active_months", "hs_code"], ascending=[True, True, False, True])
    code_out.to_csv(DQ_REPORTS / "hs_code_continuity.csv", index=False, encoding="utf-8-sig")
    return heading, code


def _eligible_headings(heading_stats: pd.DataFrame, panel_cfg: dict) -> pd.DataFrame:
    min_months = int(panel_cfg.get("min_active_months", 60))
    max_gap = int(panel_cfg.get("max_gap_months", 2))
    elig = heading_stats[
        (heading_stats["active_months"] >= min_months)
        & (heading_stats["max_gap_months"] <= max_gap)
    ].copy()
    flows = panel_cfg.get("flows")
    if flows:
        elig = elig[elig["flow"].isin(flows)]
    return elig[["industry_id", "flow", "hs_chapter", "hs_heading", "mi_min", "mi_max"]]


def _skeleton(eligible: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in eligible.itertuples(index=False):
        for mi in range(int(r.mi_min), int(r.mi_max) + 1):
            ym = _ym_from_month_index(mi)
            rows.append((r.industry_id, r.flow, r.hs_heading, r.hs_chapter,
                         ym // 100, ym % 100, ym, mi))
    return pd.DataFrame(
        rows,
        columns=["industry_id", "flow", "hs_heading", "hs_chapter", "year", "month", "ym", "mi"],
    )


def _roll(panel: pd.DataFrame, col: str, window: int, shift: int = 0, how: str = "mean") -> pd.Series:
    def _fn(s: pd.Series) -> pd.Series:
        s = s if shift == 0 else s.shift(shift)
        rolled = s.rolling(window, min_periods=window)
        return getattr(rolled, how)()
    return panel.groupby(GROUP_KEYS, sort=False)[col].transform(_fn)


def _add_lags_rolling_seasonal(panel: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    panel = panel.sort_values(GROUP_KEYS + ["mi"]).reset_index(drop=True)
    g = panel.groupby(GROUP_KEYS, sort=False)
    lags = cfg.get("lags_months", [1, 2, 3, 6])
    windows = cfg.get("rolling_windows_months", [3, 6])

    for base in LAG_BASE_COLS:
        if base not in panel.columns:
            continue
        for lag in lags:
            panel[f"{base}_lag{lag}"] = g[base].shift(lag)

    log_uv = "log_uv_weighted_usd"
    for w in windows:
        panel[f"uv_roll_mean_{w}m"] = _roll(panel, log_uv, w, shift=1, how="mean")
        panel[f"uv_roll_std_{w}m"] = _roll(panel, log_uv, w, shift=1, how="std")
    if "uv_roll_mean_6m" in panel.columns and "uv_roll_std_6m" in panel.columns:
        panel["uv_zscore_6m"] = (
            (panel[log_uv] - panel["uv_roll_mean_6m"])
            / (panel["uv_roll_std_6m"] + 1e-6)
        )

    fx_window = int(cfg.get("fx_volatility_window_months", 3))
    panel["usd_mkt_vol_3m"] = _roll(panel, "dlog_usd_mkt_1m", fx_window, shift=0, how="std")
    panel["brent_vol_3m"] = _roll(panel, "dlog_brent_1m", fx_window, shift=0, how="std")

    panel["weight_roll_mean_3m"] = _roll(panel, "total_weight_kg", 3, shift=1, how="mean")
    panel["weight_momentum_3m"] = (
        panel["total_weight_kg"] / (panel["weight_roll_mean_3m"] + 1e-6) - 1.0
    )

    month = panel["month"].astype(float)
    panel["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    panel["month_cos"] = np.cos(2 * np.pi * month / 12.0)
    panel["is_farvardin"] = panel["month"].astype(int) == 1
    panel["is_esfand"] = panel["month"].astype(int) == 12
    return panel


def _aggregate_heading_panel(df: pd.DataFrame, skeleton: pd.DataFrame, macro: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    panel = skeleton.copy()
    base = (
        df.groupby(AGG_KEYS, sort=False)
        .agg(
            total_value_usd=("value_usd", "sum"),
            total_weight_kg=("weight_kg", "sum"),
            n_records=("id", "size"),
            sum_value_rial=("value_rial", "sum"),
            n_active_hs8=("hs_code", "nunique"),
            share_zero_weight=("flag_zero_weight", "mean"),
            share_uv_outlier_20x=("flag_uv_outlier_20x", "mean"),
            share_bk_dup=("flag_bk_dup", "mean"),
        )
        .reset_index()
    )
    base["implied_customs_fx"] = base["sum_value_rial"] / base["total_value_usd"].replace(0, np.nan)
    base = base.drop(columns="sum_value_rial")

    strict = df.loc[df["flag_uv_ok_strict"]].copy()
    strict["rec_uv"] = strict["value_usd"] / strict["weight_kg"]
    strict["log_rec_uv"] = np.log(strict["rec_uv"])
    sg = strict.groupby(AGG_KEYS, sort=False)
    uv = sg.agg(
        uv_usd_sum=("value_usd", "sum"),
        uv_kg_sum=("weight_kg", "sum"),
        uv_median_usd=("rec_uv", "median"),
    ).reset_index()
    uv_q1 = sg["log_rec_uv"].quantile(0.25).rename("uv_log_q1").reset_index()
    uv_q3 = sg["log_rec_uv"].quantile(0.75).rename("uv_log_q3").reset_index()
    uv = uv.merge(uv_q1, on=AGG_KEYS, how="left").merge(uv_q3, on=AGG_KEYS, how="left")
    uv["uv_weighted_usd"] = uv["uv_usd_sum"] / uv["uv_kg_sum"].replace(0, np.nan)
    uv["uv_iqr_log"] = uv["uv_log_q3"] - uv["uv_log_q1"]
    uv["log_uv_weighted_usd"] = np.log(uv["uv_weighted_usd"])
    uv["uv_weighted_vs_median_ratio"] = uv["uv_weighted_usd"] / uv["uv_median_usd"].replace(0, np.nan)
    uv = uv.drop(columns=["uv_usd_sum", "uv_kg_sum", "uv_log_q1", "uv_log_q3"])

    country = df.loc[~df["flag_non_country"] & df["country"].notna(), AGG_KEYS + ["country", "value_usd"]].copy()
    cs = country.groupby(AGG_KEYS + ["country"], sort=False)["value_usd"].sum().rename("usd").reset_index()
    cs["share"] = cs["usd"] / cs.groupby(AGG_KEYS, sort=False)["usd"].transform("sum")
    country_agg = cs.groupby(AGG_KEYS, sort=False).agg(
        hhi_country=("share", lambda s: float((s * s).sum())),
        top1_country_share=("share", "max"),
        top3_country_share=("share", lambda s: float(s.nlargest(3).sum())),
        n_active_countries=("country", "nunique"),
    ).reset_index()

    non_country = (
        df.loc[df["flag_non_country"]]
        .groupby(AGG_KEYS, sort=False)["value_usd"].sum()
        .rename("non_country_usd")
        .reset_index()
    )

    customs = df.groupby(AGG_KEYS + ["customs"], sort=False)["value_usd"].sum().rename("usd").reset_index()
    customs["share"] = customs["usd"] / customs.groupby(AGG_KEYS, sort=False)["usd"].transform("sum")
    customs_agg = customs.groupby(AGG_KEYS, sort=False).agg(
        hhi_customs=("share", lambda s: float((s * s).sum())),
        n_active_customs=("customs", "nunique"),
    ).reset_index()

    for part in (base, uv, country_agg, customs_agg, non_country):
        panel = panel.merge(part, on=AGG_KEYS, how="left")

    panel["non_country_usd_share"] = panel["non_country_usd"] / panel["total_value_usd"].replace(0, np.nan)
    panel = panel.drop(columns="non_country_usd")
    panel["n_records"] = panel["n_records"].fillna(0).astype("int64")
    panel["avg_shipment_weight_kg"] = panel["total_weight_kg"] / panel["n_records"].where(panel["n_records"] > 0)
    panel["avg_shipment_value_usd"] = panel["total_value_usd"] / panel["n_records"].where(panel["n_records"] > 0)
    panel["log_total_value_usd"] = np.log(panel["total_value_usd"] + 1.0)
    panel["log_total_weight_kg"] = np.log(panel["total_weight_kg"] + 1.0)

    panel = panel.merge(macro.drop(columns=["year", "month"]), on="ym", how="left")

    horizons = [int(h) for h in load_settings().get("targets", {}).get("forecast_horizons_months", [1, 2, 3])]
    panel = panel.sort_values(GROUP_KEYS + ["mi"]).reset_index(drop=True)
    g = panel.groupby(GROUP_KEYS, sort=False)["log_uv_weighted_usd"]
    for h in horizons:
        delta = g.shift(-h) - panel["log_uv_weighted_usd"]
        panel[f"target_cost_h{h}"] = np.where(panel["flow"] == "import", delta, np.nan)
        panel[f"target_export_uv_h{h}"] = np.where(panel["flow"] == "export", delta, np.nan)

    ffill_limit = int(cfg.get("ffill_max_months", 2))
    for col in FFILL_COLS:
        if col in panel.columns:
            panel[col] = panel.groupby(GROUP_KEYS, sort=False)[col].ffill(limit=ffill_limit)

    panel["dlog_uv_1m"] = panel.groupby(GROUP_KEYS, sort=False)["log_uv_weighted_usd"].diff()
    panel["dlog_uv_3m"] = panel["log_uv_weighted_usd"] - panel.groupby(GROUP_KEYS, sort=False)["log_uv_weighted_usd"].shift(3)
    panel["dlog_uv_6m"] = panel["log_uv_weighted_usd"] - panel.groupby(GROUP_KEYS, sort=False)["log_uv_weighted_usd"].shift(6)
    panel["dlog_uv_yoy_12m"] = panel["log_uv_weighted_usd"] - panel.groupby(GROUP_KEYS, sort=False)["log_uv_weighted_usd"].shift(12)
    panel["dlog_implied_customs_fx_1m"] = panel.groupby(GROUP_KEYS, sort=False)["implied_customs_fx"].diff()
    panel["fx_market_to_customs_log_gap"] = np.log(
        panel["usd_mkt_mean"] / panel["implied_customs_fx"].replace(0, np.nan)
    ).where((panel["usd_mkt_mean"] > 0) & (panel["implied_customs_fx"] > 0))

    panel = _add_lags_rolling_seasonal(panel, load_settings().get("features", {}))
    panel = panel.drop(columns=["mi"])
    return panel


def _industry_flow_panel(df: pd.DataFrame, flow: str) -> pd.DataFrame:
    d = df.loc[df["flow"] == flow].copy()
    keys = ["industry_id", "ym"]
    panel = (
        d.groupby(keys, sort=False)
        .agg(
            total_value_usd=("value_usd", "sum"),
            total_weight_kg=("weight_kg", "sum"),
            n_records=("id", "size"),
            sum_value_rial=("value_rial", "sum"),
        )
        .reset_index()
    )
    strict = d.loc[d["flag_uv_ok_strict"]]
    uv = (
        strict.groupby(keys, sort=False)
        .agg(uv_usd=("value_usd", "sum"), uv_kg=("weight_kg", "sum"))
        .reset_index()
    )
    uv["uv_weighted_usd"] = uv["uv_usd"] / uv["uv_kg"].replace(0, np.nan)
    uv["log_uv_weighted_usd"] = np.log(uv["uv_weighted_usd"])
    uv = uv.drop(columns=["uv_usd", "uv_kg"])
    panel = panel.merge(uv, on=keys, how="left")
    panel["implied_customs_fx"] = panel["sum_value_rial"] / panel["total_value_usd"].replace(0, np.nan)
    panel = panel.drop(columns="sum_value_rial")
    panel = panel.rename(columns={
        "total_value_usd": f"{flow}_total_value_usd",
        "total_weight_kg": f"{flow}_total_weight_kg",
        "n_records": f"{flow}_n_records",
        "uv_weighted_usd": f"{flow}_uv_weighted_usd",
        "log_uv_weighted_usd": f"{flow}_log_uv_weighted_usd",
        "implied_customs_fx": f"{flow}_implied_customs_fx",
    })
    return panel


def _build_industry_panel(df: pd.DataFrame, macro: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    imp = _industry_flow_panel(df, "import")
    exp = _industry_flow_panel(df, "export")
    panel = imp.merge(exp, on=["industry_id", "ym"], how="outer")

    all_ym = pd.DataFrame({"ym": sorted(macro["ym"].unique())})
    industries = pd.DataFrame({"industry_id": sorted(panel["industry_id"].dropna().unique())})
    grid = industries.merge(all_ym, how="cross")
    panel = grid.merge(panel, on=["industry_id", "ym"], how="left")
    panel["year"] = panel["ym"] // 100
    panel["month"] = panel["ym"] % 100

    panel = panel.sort_values(["industry_id", "ym"]).reset_index(drop=True)
    panel["trade_balance_usd"] = panel["export_total_value_usd"] - panel["import_total_value_usd"]
    panel["export_to_import_value_ratio"] = np.log(
        (panel["export_total_value_usd"] + 1.0) / (panel["import_total_value_usd"] + 1.0)
    )
    panel["export_to_import_uv_ratio"] = np.log(
        panel["export_uv_weighted_usd"] / panel["import_uv_weighted_usd"].replace(0, np.nan)
    ).where((panel["export_uv_weighted_usd"] > 0) & (panel["import_uv_weighted_usd"] > 0))

    g = panel.groupby("industry_id", sort=False)
    panel["dlog_uv_import_1m"] = g["import_log_uv_weighted_usd"].diff()
    panel["dlog_uv_export_1m"] = g["export_log_uv_weighted_usd"].diff()
    panel["dlog_uv_import_yoy_12m"] = panel["import_log_uv_weighted_usd"] - g["import_log_uv_weighted_usd"].shift(12)
    panel["dlog_uv_export_yoy_12m"] = panel["export_log_uv_weighted_usd"] - g["export_log_uv_weighted_usd"].shift(12)
    panel["dlog_margin_proxy_1m"] = panel["dlog_uv_export_1m"] - panel["dlog_uv_import_1m"]
    panel["dlog_implied_customs_fx_import_1m"] = g["import_implied_customs_fx"].diff()
    panel["dlog_implied_customs_fx_export_1m"] = g["export_implied_customs_fx"].diff()

    panel = panel.merge(macro.drop(columns=["year", "month"]), on="ym", how="left")
    panel["fx_market_to_customs_log_gap_import"] = np.log(
        panel["usd_mkt_mean"] / panel["import_implied_customs_fx"].replace(0, np.nan)
    ).where((panel["usd_mkt_mean"] > 0) & (panel["import_implied_customs_fx"] > 0))
    panel["fx_market_to_customs_log_gap_export"] = np.log(
        panel["usd_mkt_mean"] / panel["export_implied_customs_fx"].replace(0, np.nan)
    ).where((panel["usd_mkt_mean"] > 0) & (panel["export_implied_customs_fx"] > 0))

    g = panel.groupby("industry_id", sort=False)
    horizons = [int(h) for h in load_settings().get("targets", {}).get("forecast_horizons_months", [1, 2, 3])]
    for h in horizons:
        d_imp = g["import_log_uv_weighted_usd"].shift(-h) - panel["import_log_uv_weighted_usd"]
        d_exp = g["export_log_uv_weighted_usd"].shift(-h) - panel["export_log_uv_weighted_usd"]
        panel[f"target_cost_h{h}"] = d_imp
        panel[f"target_margin_h{h}"] = d_exp - d_imp

    month = panel["month"].astype(float)
    panel["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    panel["month_cos"] = np.cos(2 * np.pi * month / 12.0)
    panel["is_farvardin"] = panel["month"].astype(int) == 1
    panel["is_esfand"] = panel["month"].astype(int) == 12
    return panel


def run_feature_engineering() -> dict:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    FE_REPORTS.mkdir(parents=True, exist_ok=True)
    settings = load_settings()
    panel_cfg = settings.get("features", {}).get("panel", {})

    print("Loading clean monthly data for feature engineering...")
    clean = pd.read_parquet(CLEAN / "trade_monthly_clean.parquet", columns=LOAD_COLS)
    clean["month"] = clean["month"].astype("int64")
    clean["year"] = clean["year"].astype("int64")
    clean = _add_industry(clean, settings)
    clean = clean.loc[clean["industry_id"].notna()].copy()
    print(f"  industry-mapped rows: {len(clean):,}")

    heading_stats, code_stats = build_continuity_reports(clean)
    eligible = _eligible_headings(heading_stats, panel_cfg)
    print(f"  eligible headings: {len(eligible):,}")

    df_elig = clean.merge(
        eligible[["industry_id", "flow", "hs_heading"]].drop_duplicates(),
        on=["industry_id", "flow", "hs_heading"],
        how="inner",
    )
    skeleton = _skeleton(eligible)
    years = sorted(int(y) for y in clean["year"].unique())
    macro = build_macro_monthly(years=years, settings=settings)

    panel = _aggregate_heading_panel(df_elig, skeleton, macro, panel_cfg)
    panel_path = PROCESSED / "panel_heading_monthly.parquet"
    panel.to_parquet(panel_path, index=False)

    industry_panel = _build_industry_panel(clean, macro, panel_cfg)
    industry_path = PROCESSED / "panel_industry_monthly.parquet"
    industry_panel.to_parquet(industry_path, index=False)

    summary = {
        "panel_heading_rows": len(panel),
        "panel_heading_entities": int(panel.groupby(GROUP_KEYS).ngroups),
        "panel_industry_rows": len(industry_panel),
        "macro_rows": len(macro),
        "eligible_headings": len(eligible),
        "continuity_heading_rows": len(heading_stats),
        "continuity_code_rows": len(code_stats),
    }
    pd.Series(summary).to_csv(FE_REPORTS / "feature_engineering_summary.csv")
    print(summary)
    return summary


if __name__ == "__main__":
    run_feature_engineering()
