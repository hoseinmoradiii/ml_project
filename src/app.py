import sys

sys.stdout.reconfigure(encoding="utf-8")

from preprocessing.data_cleaning import run_data_cleaning
from preprocessing.data_cleaning_final import run_final_cleaning
from preprocessing.validate_data import validate_interim, validate_clean


def main():
    print("\n" + "=" * 70)
    print("STARTING ML PROJECT PIPELINE")
    print("=" * 70)

    #  Initial data cleaning
    print("\n[1/4] RUNNING DATA CLEANING")
    run_data_cleaning()

    #  Validate interim data
    print("\n[2/4] VALIDATING INTERIM DATA")
    validate_interim()

    #  Final data cleaning
    print("\n[3/4] RUNNING FINAL CLEANING")
    run_final_cleaning()

    #  Validate final data
    print("\n[4/4] VALIDATING CLEAN DATA")
    validate_clean()

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 70)


if __name__ == "__main__":
    main()