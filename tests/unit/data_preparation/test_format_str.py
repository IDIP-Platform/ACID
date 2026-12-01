"""Check literal formatting, replacement order, and Series preservation."""

import pandas as pd
import pytest

from acid.data_preparation.format_str import format_series_str


@pytest.mark.parametrize(
    ("value", "options", "expected"),
    [
        ("Drug A+B", {}, "DrugA_B"),
        (
            "A.B+",
            {"symb_ols": [".", "+"], "spa_ces": []},
            "A_B_",
        ),
        ("ab", {"symb_ols": ["a", "ab"], "symb_ol_replace": "X"}, "Xb"),
        ("ab", {"symb_ols": ["ab", "a"], "symb_ol_replace": "X"}, "X"),
        (
            "A+B C",
            {
                "symb_ols": ["+"],
                "symb_ol_replace": " ",
                "spa_ces": [" "],
                "spa_ce_replace": "_",
            },
            "A_B_C",
        ),
        ("Drug A+B", {"symb_ols": [], "spa_ces": []}, "Drug A+B"),
    ],
)
def test_format_series_str_preserves_input_and_applies_ordered_replacements(
    value, options, expected
):
    """Keep case, missing values, and metadata while applying both passes."""
    series = pd.Series([value, pd.NA], index=[7, 7], name="treatment", dtype="string")
    original = series.copy(deep=True)

    result = format_series_str(series, **options)

    pd.testing.assert_series_equal(
        result,
        pd.Series([expected, pd.NA], index=[7, 7], name="treatment", dtype="string"),
    )
    pd.testing.assert_series_equal(series, original)
    assert result is not series
