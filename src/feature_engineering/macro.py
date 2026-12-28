from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import jdatetime
import numpy as np
import pandas as pd
import requests

try:
    from preprocessing.config import load_settings
except ImportError:  # direct script execution
    from config import load_settings

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "raw" / "nerkhara"
PROCESSED_DIR = ROOT / "data" / "processed"

DEFAULT_YEARS = list(range(1397, 1403))

SERIES = [
    {"out": "usd_mkt", "slug": "dollar", "id": "usd", "to_rial": True},
    {"out": "eur_mkt", "slug": "euro", "id": "eur", "to_rial": True},
    {"out": "brent", "slug": "naft-brent", "id": "brent", "to_rial": False},
]

ID_KEYS = {
    "usd_mkt": "usd_free_market",
    "eur_mkt": "eur_free_market",
    "brent": "brent_oil",
}


def _series_defs(settings: dict) -> list[dict]:
    nk = settings.get("data_sources", {}).get("nerkhara", {})
    slugs = nk.get("day_slugs", {}) or {}
    ids = nk.get("series_ids", {}) or {}
    defs = []
    for base in SERIES:
        d = dict(base)
        d["slug"] = slugs.get(d["out"], d["slug"])
        d["id"] = ids.get(ID_KEYS[d["out"]], d["id"])
        defs.append(d)
    return defs


def _cache_path(name: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / name


def _fetch_text(url: str, cache_name: str, refresh: bool = False) -> str:
    path = _cache_path(cache_name)
    if path.exists() and not refresh:
        return path.read_text(encoding="utf-8")
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    path.write_text(resp.text, encoding="utf-8")
    return resp.text


def _fetch_json(url: str, cache_name: str, refresh: bool = False) -> dict:
    return json.loads(_fetch_text(url, cache_name, refresh=refresh))


def _scalar(value):
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    if value is None:
        return np.nan
    try:
        value = float(value)
    except (TypeError, ValueError):
        return np.nan
    return value if np.isfinite(value) else np.nan


def _days_calendar(years: list[int], settings: dict, refresh: bool = False) -> pd.DataFrame:
    nk = settings.get("data_sources", {}).get("nerkhara", {})
    template = nk.get("days_url_template", "https://nerkhara.com/data/days-{jalali_year}.json")
    series = _series_defs(settings)
    records = []

    for year in years:
        url = template.format(jalali_year=year)
        payload = _fetch_json(url, f"days-{year}.json", refresh=refresh)
        instruments = [inst["slug"] for inst in payload.get("instruments", [])]
        pos = {slug: i for i, slug in enumerate(instruments)}

        for mmdd, entry in payload.get("days", {}).items():
            month, day = (int(x) for x in mmdd.split("-"))
            values = entry[1] if isinstance(entry, (list, tuple)) and len(entry) == 2 else []
            row = {"year": int(year), "month": month, "day": day}
            for s in series:
                idx = pos.get(s["slug"])
                raw = _scalar(values[idx]) if idx is not None and idx < len(values) else np.nan
                row[s["out"]] = raw * 10.0 if s["to_rial"] and np.isfinite(raw) else raw
            records.append(row)

    daily = pd.DataFrame(records)
    return daily.set_index(["year", "month", "day"]).sort_index()


def _history_url(settings: dict, series_id: str) -> str:
    nk = settings.get("data_sources", {}).get("nerkhara", {})
    endpoint = nk.get("history_endpoint", "/api/v1/history/{id}.csv")
    if endpoint.startswith("http"):
        return endpoint.format(id=series_id)
    if endpoint.startswith("/"):
        return f"https://nerkhara.com{endpoint.format(id=series_id)}"
    base = nk.get("base_url", "https://nerkhara.com/api/v1").rstrip("/")
    return f"{base}/{endpoint.format(id=series_id)}"


def _history_daily(years: list[int], settings: dict, refresh: bool = False) -> dict[str, pd.Series]:
    panel_years = set(int(y) for y in years)
    out = {}
    for s in _series_defs(settings):
        text = _fetch_text(_history_url(settings, s["id"]), f"history_{s['id']}.csv", refresh=refresh)
        raw = pd.read_csv(io.StringIO(text))
        raw.columns = [c.strip().lower() for c in raw.columns]
        raw = raw.dropna(subset=["date", "value"])
        if raw.empty:
            out[s["out"]] = pd.Series(dtype=float)
            continue

        gregorian = pd.to_datetime(raw["date"], errors="coerce")
        jalali = [
            jdatetime.datetime.fromgregorian(date=d.date())
            for d in gregorian.dropna()
        ]
        values = raw.loc[gregorian.notna(), "value"].astype(float)
        idx = pd.MultiIndex.from_arrays(
            [
                [d.year for d in jalali],
                [d.month for d in jalali],
                [d.day for d in jalali],
            ],
            names=["year", "month", "day"],
        )
        ser = pd.Series(values.to_numpy(), index=idx, name=s["out"]).sort_index()
        ser = ser[ser.index.get_level_values("year").isin(panel_years)]
        ser = ser[~ser.index.duplicated(keep="last")]
        if s["to_rial"]:
            ser = ser * 10.0
        out[s["out"]] = ser
    return out


def build_daily(years: list[int], settings: dict, refresh: bool = False) -> pd.DataFrame:
    daily = _days_calendar(years, settings, refresh=refresh)
    history = _history_daily(years, settings, refresh=refresh)
    for s in _series_defs(settings):
        hist = history.get(s["out"])
        if hist is not None and len(hist):
            daily[s["out"]] = daily[s["out"]].fillna(hist.reindex(daily.index))
    return daily.reset_index()


def _monthly_from_daily(daily: pd.DataFrame, series: list[dict]) -> pd.DataFrame:
    daily = daily.sort_values(["year", "month", "day"]).copy()
    rows = []
    for (year, month), g in daily.groupby(["year", "month"], sort=True):
        row = {"year": int(year), "month": int(month), "ym": int(year) * 100 + int(month)}
        for s in series:
            col = s["out"]
            vals = g[col]
            mean = vals.mean()
            std = vals.std(ddof=1)
            row[f"{col}_mean"] = mean
            row[f"{col}_eom"] = vals.dropna().iloc[-1] if vals.notna().any() else np.nan
            row[f"{col}_std"] = std
            row[f"{col}_cv"] = std / mean if np.isfinite(mean) and mean != 0 else np.nan
            row[f"{col}_range_pct"] = (
                (vals.max() - vals.min()) / mean
                if np.isfinite(mean) and mean != 0
                else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows).sort_values("ym").reset_index(drop=True)


def _add_changes(monthly: pd.DataFrame) -> pd.DataFrame:
    monthly = monthly.sort_values("ym").reset_index(drop=True).copy()
    for col in ["usd_mkt", "eur_mkt", "brent"]:
        log_mean = np.log(monthly[f"{col}_mean"])
        monthly[f"dlog_{col}_1m"] = log_mean.diff(1)
        monthly[f"dlog_{col}_12m"] = log_mean.diff(12)
    monthly["eur_usd_cross"] = monthly["eur_mkt_mean"] / monthly["usd_mkt_mean"].replace(0, np.nan)
    return monthly


def build_macro_monthly(
    years: list[int] | None = None,
    settings: dict | None = None,
    refresh: bool = False,
    out_path: Path | None = None,
) -> pd.DataFrame:
    settings = settings or load_settings()
    years = list(years) if years is not None else DEFAULT_YEARS
    daily = build_daily(years, settings, refresh=refresh)
    monthly = _add_changes(_monthly_from_daily(daily, _series_defs(settings)))

    out_path = Path(out_path) if out_path is not None else PROCESSED_DIR / "macro_nerkhara_monthly.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    monthly.to_parquet(out_path, index=False)
    return monthly


if __name__ == "__main__":
    df = build_macro_monthly()
    print(df.head())
    print(df.tail())
    print("rows", len(df), "cols", len(df.columns))
