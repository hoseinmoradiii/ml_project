
import sys
from pathlib import Path

import numpy as np
import pandas as pd


sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "data_quality"

OUT.mkdir(parents=True, exist_ok=True)

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 60)


# ============================================================
# LOAD DATA
# ============================================================

m = None
ALL_YM = None


def _ensure_data():
    global m, ALL_YM
    if m is not None:
        return

    m = pd.read_parquet(
        ROOT / "data" / "clean" / "trade_monthly_clean.parquet",
        columns=[
            "id", "flow", "year", "month", "hs_code",
            "hs_chapter", "hs_desc_final",
            "value_usd", "weight_kg", "flag_uv_ok"
        ]
    )

    m["flow"] = m["flow"].astype(str)
    m["ym"] = m["year"] * 100 + m["month"].astype(int)
    m["hs_heading"] = m["hs_code"].str[:4]
    ALL_YM = sorted(m["ym"].unique())


# ============================================================
# A. CHAPTER AND HEADING ANALYSIS
# ============================================================

def summarize(level):
    t = (
        m.groupby([level, "flow"])
        .agg(
            usd=("value_usd", "sum"),
            months=("ym", "nunique"),
            rows=("ym", "size"),
            uv_ok_share=("flag_uv_ok", "mean")
        )
        .reset_index()
    )

    t["usd_B"] = (t["usd"] / 1e9).round(3)

    t["share_in_flow"] = (
        t["usd"] /
        t.groupby("flow")["usd"].transform("sum")
    ).round(4)

    t["uv_ok_share"] = t["uv_ok_share"].round(3)

    return (
        t.drop(columns="usd")
        .sort_values(
            ["flow", "usd_B"],
            ascending=[True, False]
        )
    )


def analyze_chapters_and_headings():
    _ensure_data()
    print("\n" + "=" * 70)
    print("A. CHAPTER AND HEADING ANALYSIS")
    print("=" * 70)

    ch = summarize("hs_chapter")
    hd = summarize("hs_heading")

    ch.to_csv(
        OUT / "chapter_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    hd.to_csv(
        OUT / "heading_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print(
        "\nTop 12 chapters by USD, per flow "
        "(months = months with any trade, max 72):"
    )

    for f in ["import", "export"]:
        print("\n", f)
        print(
            ch[ch.flow == f]
            .head(12)
            .to_string(index=False)
        )

    full = hd[hd.months == 72].groupby("flow").size()

    print(
        "\n4-digit headings with trade in all 72 months:\n",
        full
    )

    print(
        "4-digit headings total per flow:\n",
        hd.groupby("flow").size()
    )

    print("\nShare of chapters 27 and 71 in monthly value:")

    print(
        ch[ch.hs_chapter.isin(["27", "71"])][
            ["hs_chapter", "flow", "usd_B", "share_in_flow"]
        ]
    )


# ============================================================
# B. INDUSTRY ANALYSIS
# ============================================================

INDUSTRIES = {
    "chemicals_petrochem": {
        "import": ["28", "29", "39"],
        "export": ["29", "31", "39"]
    },

    "basic_metals": {
        "import": ["26", "72", "74", "76"],
        "export": ["72", "74", "76"]
    },

    "food_oils": {
        "import": ["10", "12", "15", "17"],
        "export": ["15", "19", "20", "21"]
    }
}


def section(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def monthly_series(df):
    g = (
        df.groupby("ym")
        .agg(
            usd=("value_usd", "sum"),
            kg=("weight_kg", "sum"),
            rows=("id", "size")
        )
    )

    ok = (
        df[df["flag_uv_ok"]]
        .groupby("ym")
        .agg(
            usd_ok=("value_usd", "sum"),
            kg_ok=("weight_kg", "sum")
        )
    )

    g = g.join(ok).reindex(ALL_YM)

    g["unit_value"] = (
        g["usd_ok"] /
        g["kg_ok"].where(g["kg_ok"] > 0)
    )

    return g


def analyze_industries():
    _ensure_data()
    print("\n" + "=" * 70)
    print("B. INDUSTRY ANALYSIS")
    print("=" * 70)

    section("A. export by year: all vs chapter 27")

    for flow in ["export", "import"]:
        x = m[m.flow == flow]

        a = (
            x.groupby("year")
            .agg(
                rows=("id", "size"),
                usd_B=(
                    "value_usd",
                    lambda s: round(s.sum() / 1e9, 1)
                )
            )
        )

        c27 = x[x.hs_chapter == "27"]

        a["ch27_rows"] = c27.groupby("year").size()

        a["ch27_usd_B"] = (
            c27.groupby("year")["value_usd"].sum() / 1e9
        ).round(1)

        print(f"\n{flow}:\n", a.fillna(0))

    section("B. candidate industries (monthly series quality)")

    summary = []
    parts = []

    for name, d in INDUSTRIES.items():
        for flow, chs in d.items():

            s = monthly_series(
                m[
                    (m.flow == flow) &
                    m.hs_chapter.isin(chs)
                ]
            )

            uv = s["unit_value"]
            mom = np.log(uv).diff().abs()

            summary.append({
                "industry": name,
                "flow": flow,
                "chapters": ",".join(chs),
                "months_with_trade": int(s["rows"].notna().sum()),
                "total_usd_B": round(s["usd"].sum() / 1e9, 1),
                "min_rows_month": s["rows"].min(),
                "median_rows_month": s["rows"].median(),
                "uv_cv": round(uv.std() / uv.mean(), 3),
                "uv_mom_p95_abs_log": round(
                    mom.quantile(0.95), 3
                )
            })

            parts.append(
                s.reset_index()
                .rename(columns={"index": "ym"})
                .assign(industry=name, flow=flow)
            )

    print(pd.DataFrame(summary).to_string(index=False))

    pd.concat(parts).to_csv(
        OUT / "industry_candidates_monthly.csv",
        index=False,
        encoding="utf-8-sig"
    )

    section("C. chapter 98 imports: top codes")

    c98 = m[
        (m.hs_chapter == "98") &
        (m.flow == "import")
    ]

    t = (
        c98.groupby("hs_code")
        .agg(
            usd_B=(
                "value_usd",
                lambda s: round(s.sum() / 1e9, 2)
            ),
            rows=("id", "size"),
            desc=("hs_desc_final", "first")
        )
        .sort_values("usd_B", ascending=False)
        .head(10)
    )

    print(t)


# ============================================================
# MAIN
# ============================================================

def run_analysis():
    _ensure_data()
    analyze_chapters_and_headings()
    analyze_industries()
    print("\nDone.")


if __name__ == "__main__":
    run_analysis()
