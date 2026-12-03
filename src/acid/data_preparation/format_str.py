"""Format string Series by replacing symbols and spaces."""

import pandas as pd


def _replace_literals(
    series: pd.Series,
    patterns: list[str],
    replacement: str,
) -> pd.Series:
    """Return a Series with literal replacements applied in order.

    Parameters
    ----------
    series : pd.Series
        String values to transform.
    patterns : list[str]
        Literal strings to replace, in order.
    replacement : str
        Text to substitute for each match.

    Returns
    -------
    pd.Series
        The transformed Series, or the input if patterns is empty.

    Examples
    --------
    >>> _replace_literals(pd.Series(["A.B", "AxB"]), ["."], "_").tolist()
    ['A_B', 'AxB']
    """
    for pattern in patterns:
        series = series.str.replace(pattern, replacement, regex=False)
    return series


def format_series_str(
    input_series: pd.Series,
    symb_ols: list[str] | None = None,
    spa_ces: list[str] | None = None,
    symb_ol_replace: str | None = None,
    spa_ce_replace: str | None = None,
) -> pd.Series:
    """Replace selected text in a string Series without changing letter case.

    By default, replace the built-in symbols with "_" and remove ordinary
    spaces. The symbol list includes punctuation and "°", "§", and "ß"; it
    does not cover every nonletter character. Tabs, newlines, and letter case
    are preserved by default.

    Replacements are literal and run in list order, symbols before spaces.
    Later replacements may change text inserted by earlier ones. The input
    Series is unchanged.

    Parameters
    ----------
    input_series : pd.Series
        Series of strings to format.
    symb_ols : list[str] | None
        Literal strings to replace in the first pass. None uses the
        built-in symbol list; an empty list disables this pass.
    spa_ces : list[str] | None
        Literal strings to replace in the second pass. None uses
        [" ", "  ", "   "]; an empty list disables this pass.
    symb_ol_replace : str | None
        Replacement for every entry in symb_ols. None uses
        "_"; an empty string removes matches.
    spa_ce_replace : str | None
        Replacement for every entry in spa_ces. None uses an
        empty string, removing matches.

    Returns
    -------
    pd.Series
        A Series with replacements applied, preserving the index and name.

    Examples
    --------
    Replace symbols and remove spaces with the default settings:

    >>> treatments = pd.Series(["Drug A+B", "NITD-688"])
    >>> format_series_str(treatments).tolist()
    ['DrugA_B', 'NITD_688']

    Customize both passes. Symbols outside the supplied list stay intact:

    >>> format_series_str(
    ...     pd.Series(["Drug A+B", "NITD-688"]),
    ...     symb_ols=["+"],
    ...     spa_ces=[" "],
    ...     symb_ol_replace="_plus_",
    ...     spa_ce_replace="_",
    ... ).tolist()
    ['Drug_A_plus_B', 'NITD-688']

    Remove selected symbols while keeping spaces and letter case:

    >>> format_series_str(
    ...     pd.Series(["Drug A+B", "NITD-688"]),
    ...     symb_ols=["+", "-"],
    ...     spa_ces=[],
    ...     symb_ol_replace="",
    ... ).tolist()
    ['Drug AB', 'NITD688']
    """
    if symb_ols is None:
        symb_ols = [
            "~",
            "!",
            "@",
            "#",
            "$",
            "%",
            "^",
            "&",
            "*",
            "(",
            ")",
            "`",
            ";",
            "<",
            ">",
            ".",
            "?",
            ",",
            "[",
            "]",
            "{",
            "}",
            "|",
            "°",
            "§",
            "/",
            "ß",
            "+",
            "-",
        ]

    if spa_ces is None:
        spa_ces = [" ", "  ", "   "]

    if symb_ol_replace is None:
        symb_ol_replace = "_"

    if spa_ce_replace is None:
        spa_ce_replace = ""

    formatted_series = _replace_literals(input_series.copy(), symb_ols, symb_ol_replace)
    formatted_series = _replace_literals(formatted_series, spa_ces, spa_ce_replace)

    return formatted_series
