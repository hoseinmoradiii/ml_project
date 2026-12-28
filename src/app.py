import sys

sys.stdout.reconfigure(encoding="utf-8")

from preprocessing.data_cleaning import run_data_cleaning
from preprocessing.data_cleaning_final import run_final_cleaning
from preprocessing.validate_data import validate_interim, validate_clean


def main():
    print("\n" + "=" * 70)
    print("STARTING ML PROJECT PIPELINE")
    print("=" * 70)

    print("\n[1/5] RUNNING DATA CLEANING")
    run_data_cleaning()

    print("\n[2/5] VALIDATING INTERIM DATA")
    validate_interim()

    print("\n[3/5] RUNNING FINAL CLEANING")
    run_final_cleaning()

    print("\n[4/5] VALIDATING CLEAN DATA")
    validate_clean()

    print("\n[5/5] RUNNING INDUSTRY ANALYSIS")
    from preprocessing.industry_analysis import run_analysis
    run_analysis()

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 70)


if __name__ == "__main__":
    main()
