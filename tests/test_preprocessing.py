import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from preprocessing.data_cleaning import COUNTRY_GROUPS, clean_desc, standardize


class TestPreprocessingHelpers(unittest.TestCase):
    def test_clean_desc_repairs_repeated_question_marks(self):
        result = clean_desc(pd.Series(["نخ\u00adها??"])).iloc[0]
        self.assertNotIn("?", result)
        self.assertNotIn("\u00ad", result)

    def test_standardize_merges_known_country_aliases(self):
        s = pd.Series(["آذربایجان", "جمهوری آذربایجان", "آلمان"])
        result = standardize(s, COUNTRY_GROUPS)
        self.assertEqual(result.iloc[0], result.iloc[1])
        self.assertNotEqual(result.iloc[0], result.iloc[2])

    def test_standardize_merges_punctuation_only_variants(self):
        s = pd.Series(["اروند کنار", "اروندکنار", "پرویز خان"])
        result = standardize(s)
        self.assertEqual(result.iloc[0], result.iloc[1])
        self.assertNotEqual(result.iloc[0], result.iloc[2])


if __name__ == "__main__":
    unittest.main()
