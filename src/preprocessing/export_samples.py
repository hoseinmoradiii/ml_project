import sys
from pathlib import Path
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
df = pd.read_parquet(ROOT / "src" / "data" / "trade-main.parquet")
OUT = ROOT / "reports" / "data_quality" / "samples"
OUT.mkdir(parents=True, exist_ok=True)


def save(d, name):
    # utf-8-sig باعث می‌شود اکسل فارسی را درست نشان دهد
    d.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(f"{name}: {len(d)} rows")


key = ["flow", "year", "month", "granularity", "hs_code", "customs", "country"]
save(df[df.duplicated(subset=key, keep=False)].sort_values(key), "business_key_dups")
save(df[df["weight_kg"] == 0].sort_values("value_usd", ascending=False), "zero_weight")
save(df[df["value_usd"] == 0], "zero_usd")
save(df[df["hs_desc"].isna()], "missing_desc")

n = df.groupby("hs_code")["hs_desc"].nunique()
multi = n[n > 1].index
save(df[df["hs_code"].isin(multi)]
     .drop_duplicates(["hs_code", "hs_desc"])
     .sort_values(["hs_code", "year"])[["hs_code", "hs_desc", "year", "flow", "source_file"]],
     "hs_multiple_desc")

d = df[df["value_usd"] > 0].copy()
d["ratio"] = d["value_rial"] / d["value_usd"]
save(d[d["ratio"] < 30000].sort_values("ratio"), "low_ratio")

save(df.groupby("source_file", group_keys=False).sample(50, random_state=42)
       .sort_values(["source_file", "id"]), "sample_50_per_source")

save(pd.DataFrame({"country": sorted(df["country"].dropna().unique())}), "countries")
save(pd.DataFrame({"customs": sorted(df["customs"].dropna().unique())}), "customs_list")


save(df[df["id"].isin([731219, 731239])], "dup_pair_check")
c = df[df["hs_code"].str.startswith("2709")]
save(c, "crude_oil_2709")
print((c.groupby(["year", "flow"])["value_usd"].sum() / 1e6).round(1))