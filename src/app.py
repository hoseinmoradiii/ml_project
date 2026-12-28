import sys

sys.stdout.reconfigure(encoding="utf-8")

from preprocessing.data_cleaning import run_data_cleaning
from preprocessing.data_cleaning_final import run_final_cleaning
from preprocessing.validate_data import validate_interim, validate_clean


def main():
    print("\n" + "=" * 70)
    print("STARTING ML PROJECT PIPELINE")
    print("=" * 70)

    print("\n[1/6] RUNNING DATA CLEANING")
    run_data_cleaning()

    print("\n[2/6] VALIDATING INTERIM DATA")
    validate_interim()

    print("\n[3/6] RUNNING FINAL CLEANING")
    run_final_cleaning()

    print("\n[4/6] VALIDATING CLEAN DATA")
    validate_clean()

    print("\n[5/6] RUNNING INDUSTRY ANALYSIS")
    from preprocessing.industry_analysis import run_analysis
    run_analysis()

    print("\n[6/6] RUNNING FEATURE ENGINEERING")
    from feature_engineering.panel import run_feature_engineering
    from feature_engineering.validate_fe import validate_feature_engineering
    run_feature_engineering()
    validate_feature_engineering()

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 70)


if __name__ == "__main__":
    main()
