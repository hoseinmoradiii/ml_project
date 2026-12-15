
from pathlib import Path
import pandas as pd


# ==================================================
# 1. PROJECT PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "src" / "data" / "trade-main.parquet"

REPORT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "data_quality"
    / "samples"
)

REPORT_PATH.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. CHECK DATASET
# ==================================================

print("=" * 60)
print("DATASET INITIAL INSPECTION")
print("=" * 60)

print(f"\nDataset path: {DATA_PATH}")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset file was not found: {DATA_PATH}"
    )


# ==================================================
# 3. LOAD DATASET
# ==================================================

print("\nLoading dataset...")

df = pd.read_parquet(DATA_PATH)

print("Dataset loaded successfully!")


# ==================================================
# 4. DATASET DIMENSIONS
# ==================================================

print("\n" + "=" * 60)
print("DATASET DIMENSIONS")
print("=" * 60)

print(f"Number of rows: {df.shape[0]:,}")
print(f"Number of columns: {df.shape[1]:,}")


# ==================================================
# 5. COLUMN NAMES
# ==================================================

print("\n" + "=" * 60)
print("COLUMN NAMES")
print("=" * 60)

print(df.columns.tolist())


# ==================================================
# 6. DATA TYPES
# ==================================================

print("\n" + "=" * 60)
print("DATA TYPES")
print("=" * 60)

print(df.dtypes)


# ==================================================
# 7. FIRST FIVE ROWS
# ==================================================

print("\n" + "=" * 60)
print("FIRST FIVE ROWS")
print("=" * 60)

print(df.head().to_string())


# ==================================================
# 8. STATISTICAL SUMMARY
# ==================================================

print("\n" + "=" * 60)
print("STATISTICAL SUMMARY")
print("=" * 60)

print(df.describe(include="all").to_string())


# ==================================================
# 9. MISSING VALUES
# ==================================================

print("\n" + "=" * 60)
print("MISSING VALUES")
print("=" * 60)

missing_values = pd.DataFrame({
    "missing_count": df.isnull().sum(),
    "missing_percentage": df.isnull().mean() * 100
})

print(missing_values.to_string())


# ==================================================
# 10. CATEGORICAL VALUES ANALYSIS
# ==================================================

print("\n" + "=" * 60)
print("CATEGORICAL VALUES ANALYSIS")
print("=" * 60)

print("\nTrade flow distribution:")
print(df["flow"].value_counts(dropna=False).to_string())

print("\nGranularity distribution:")
print(df["granularity"].value_counts(dropna=False).to_string())


# ==================================================
# 11. MISSING MONTH ANALYSIS
# ==================================================

print("\n" + "=" * 60)
print("MISSING MONTH ANALYSIS")
print("=" * 60)

month_analysis = pd.crosstab(
    df["granularity"],
    df["month"].isna(),
    margins=True
)

print(month_analysis.to_string())


# ==================================================
# 12. YEAR RANGE ANALYSIS
# ==================================================

print("\n" + "=" * 60)
print("YEAR RANGE ANALYSIS")
print("=" * 60)

year_analysis = df.groupby("granularity")["year"].agg(
    ["min", "max", "count", "nunique"]
)

print(year_analysis.to_string())


# ==================================================
# 13. DUPLICATE ID AND EXACT ROW ANALYSIS
# ==================================================

print("\n" + "=" * 60)
print("DUPLICATE ANALYSIS")
print("=" * 60)

print("Duplicated IDs:", df["id"].duplicated().sum())

print("Exact duplicated rows:", df.duplicated().sum())


# ==================================================
# 14. ZERO AND NEGATIVE VALUE ANALYSIS
# ==================================================

print("\n" + "=" * 60)
print("NUMERICAL VALUE CHECK")
print("=" * 60)

numeric_columns = [
    "weight_kg",
    "value_rial",
    "value_usd"
]

for column in numeric_columns:

    print(f"\n{column}")

    print("Zero values:", (df[column] == 0).sum())

    print("Negative values:", (df[column] < 0).sum())


# Zero USD report

zero_usd_report = (
    df[df["value_usd"] == 0]
    .groupby(["source_file", "flow", "granularity", "year"])
    .agg(
        record_count=("id", "count"),
        total_weight=("weight_kg", "sum"),
        total_value_rial=("value_rial", "sum")
    )
    .reset_index()
)

print("\nZero USD records by source:")
print(zero_usd_report.to_string(index=False))


# ==================================================
# 15. HS CODE LENGTH ANALYSIS
# ==================================================

print("\n" + "=" * 60)
print("HS CODE LENGTH ANALYSIS")
print("=" * 60)

hs_lengths = df["hs_code"].astype("string").str.len()

print("\nHS Code Length Distribution:")
print(hs_lengths.value_counts(dropna=False).sort_index())

invalid_hs_codes = df.loc[
    hs_lengths != 8,
    ["hs_code", "hs_desc", "year", "source_file"]
]

print("\nHS Codes with length different from 8:")
print(invalid_hs_codes.head(30).to_string(index=False))


# ==================================================
# 16. SAME DATA, DIFFERENT DESCRIPTION
# ==================================================

print("\n" + "=" * 60)
print("DUPLICATES WITH DIFFERENT DESCRIPTIONS")
print("=" * 60)

# ID is unique per record and is excluded from comparison.
# hs_desc is excluded to identify records that differ only
# in their product descriptions.

compare_columns = [
    column
    for column in df.columns
    if column not in ["id", "hs_desc"]
]

# Find all rows belonging to groups with identical
# values in comparison columns.

duplicate_mask = df.duplicated(
    subset=compare_columns,
    keep=False
)

duplicate_candidates = df.loc[duplicate_mask].copy()

# Keep only groups having more than one distinct description.

description_counts = (
    duplicate_candidates
    .groupby(compare_columns, dropna=False)["hs_desc"]
    .nunique(dropna=False)
)

different_description_groups = description_counts[
    description_counts > 1
]

# Extract the original rows for those groups.

if not different_description_groups.empty:

    candidate_index = pd.MultiIndex.from_frame(
        duplicate_candidates[compare_columns]
    )

    selected_mask = candidate_index.isin(
        different_description_groups.index
    )

    final_candidates = duplicate_candidates.loc[selected_mask].copy()

else:
    final_candidates = duplicate_candidates.iloc[0:0].copy()


# Save report

output_file = REPORT_PATH / "same_records_different_desc.csv"

final_candidates.sort_values(
    compare_columns,
    kind="stable"
).to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig"
)


# Print results

candidate_groups = len(different_description_groups)

extra_rows = (
    len(final_candidates)
    - candidate_groups
)

print(f"Candidate groups: {candidate_groups:,}")
print(f"Total rows involved: {len(final_candidates):,}")
print(f"Extra rows: {extra_rows:,}")

print(f"\nReport saved to: {output_file}")


# ==================================================
# 17. COMPLETION
# ==================================================

print("\n" + "=" * 60)
print("DATA QUALITY INSPECTION COMPLETED")
print("=" * 60)



# ==========================================
# 17. بررسی مقادیر مشکوک و احتمالی Total
# ==========================================

print("\n" + "=" * 60)
print("POSSIBLE TOTAL / AGGREGATE RECORDS")
print("=" * 60)

for col in ["country", "customs", "hs_desc"]:
    print(f"\n--- {col} ---")

    values = (
        df[col]
        .dropna()
        .astype(str)
        .unique()
    )

    suspicious = [
        value for value in values
        if any(word in value.lower() for word in [
            "total", "جمع", "کل", "مجموع", "سایر", "نامشخص"
        ])
    ]

    print("Count:", len(suspicious))

    for value in sorted(suspicious)[:100]:
        print(repr(value))



# ==========================================
# 18. بررسی دقیق رکوردهای تجمیعی
# ==========================================

print("\n" + "=" * 60)
print("AGGREGATE RECORD INVESTIGATION")
print("=" * 60)

patterns = [
    "جمع کل",
    "مجموع کل",
    "کل صادرات",
    "کل واردات",
    "جمع صادرات",
    "جمع واردات",
    "total",
    "grand total"
]

for col in ["country", "customs", "hs_desc"]:
    print(f"\n--- {col} ---")

    values = df[col].dropna().astype(str)

    mask = values.str.strip().str.lower().isin(patterns)

    result = df.loc[mask.index[mask], [
        "flow", "year", "month", "granularity",
        "hs_code", "hs_desc", "country", "customs",
        "weight_kg", "value_usd", "source_file"
    ]].drop_duplicates()

    print("Matched rows:", len(result))

    if len(result) > 0:
        print(result.head(30).to_string(index=False))



# ==========================================
# 19. بررسی هم پوشانی داده های سال 1402
# ==========================================

print("\n" + "=" * 60)
print("YEAR 1402 MONTHLY VS ANNUAL COMPARISON")
print("=" * 60)

data_1402 = df[df["year"] == 1402].copy()

for flow in data_1402["flow"].dropna().unique():

    print(f"\nFLOW: {flow}")

    subset = data_1402[data_1402["flow"] == flow]

    for granularity in subset["granularity"].dropna().unique():

        part = subset[subset["granularity"] == granularity]

        print(f"\nGranularity: {granularity}")
        print("Rows:", len(part))
        print("Unique HS Codes:", part["hs_code"].nunique())
        print("Total Weight:", part["weight_kg"].sum())
        print("Total USD:", part["value_usd"].sum())

        print("Source files:")
        print(part["source_file"].value_counts().head(10).to_string())
