"""Map plate-layout treatments and parse condition labels."""

import warnings
from collections.abc import Sequence

import pandas as pd
from omegaconf import DictConfig

from acid.data_preparation.format_str import format_series_str
from acid.utils.str_utils import extract_number, split_text_and_number


def map_fov_categories(
    plate_layout_df: pd.DataFrame,
    well: int,
    experiment: str,
    well_column: str | None = None,
    experiment_column: str | None = None,
    treatment_column: str | None = None,
) -> object:
    """Look up the first treatment for an experiment and well.

    Parameters
    ----------
    plate_layout_df : pd.DataFrame
        Layout containing experiment, well, and treatment columns.
    well : int
        Numeric well identifier to match.
    experiment : str
        Experiment identifier to match.
    well_column : str | None
        Well column name; defaults to ``"well"``.
    experiment_column : str | None
        Experiment column name; defaults to ``"experiment"``.
    treatment_column : str | None
        Treatment column name; defaults to ``"treatment"``.

    Returns
    -------
    object
        Treatment value from the first matching layout row.

    Raises
    ------
    KeyError
        A required layout column is missing.
    IndexError
        No layout row matches the experiment and well.

    Examples
    --------
    Look up a treatment using numeric wells from the layout:

    >>> layout = pd.DataFrame({
    ...     "experiment": ["A"], "well": [1], "treatment": ["control"]
    ... })
    >>> str(map_fov_categories(layout, well=1, experiment="A"))
    'control'
    """
    # set defaults
    if well_column is None:
        well_column = "well"

    if experiment_column is None:
        experiment_column = "experiment"

    if treatment_column is None:
        treatment_column = "treatment"

    # copy input dataframe
    original_plate_layout_df = plate_layout_df.copy()

    return original_plate_layout_df[
        (original_plate_layout_df[experiment_column] == experiment)
        & (original_plate_layout_df[well_column] == well)
    ][treatment_column].values[0]


def map_fov_categories_df(
    metadata_df: pd.DataFrame,
    plate__layout_df: pd.DataFrame,
    well__column: str | None = None,
    experiment__column: str | None = None,
    treatment__column: str | None = None,
    wellasint_column: str | None = None,
) -> pd.DataFrame:
    """Add plate-layout treatments to field-of-view metadata.

    Match each metadata row to the first layout row with the same experiment
    and numeric well. For example, "well01" matches layout well 1. Treatment
    values are copied unchanged; the numeric well column is retained.

    Parameters
    ----------
    metadata_df : pd.DataFrame
        Metadata with experiment identifiers and string well
        names ending in digits.
    plate__layout_df : pd.DataFrame
        Layout containing experiment, numeric well, and
        treatment columns.
    well__column : str | None
        Well column name in both frames; defaults to ``"well"``.
    experiment__column : str | None
        Experiment column name in both frames; defaults
        to ``"experiment"``.
    treatment__column : str | None
        Treatment column name in the layout and output;
        defaults to ``"treatment"``.
    wellasint_column : str | None
        Output column for numeric wells; defaults to
        ``"int_well"``.

    Returns
    -------
    pd.DataFrame
        Copy of the metadata with numeric well and treatment columns added
        or replaced, preserving its index and row order.

    Raises
    ------
    KeyError
        A required metadata or layout column is missing.
    IndexError
        A metadata row has no matching layout row.

    Examples
    --------
    Match a metadata well's numeric suffix to a layout well:

    >>> metadata = pd.DataFrame({"experiment": ["A"], "well": ["well1"]})
    >>> layout = pd.DataFrame({
    ...     "experiment": ["A"], "well": [1], "treatment": ["control"]
    ... })
    >>> mapped = map_fov_categories_df(metadata, layout)
    >>> mapped[["int_well", "treatment"]].to_dict("list")
    {'int_well': [1], 'treatment': ['control']}
    """
    # set defaults
    if well__column is None:
        well__column = "well"

    if experiment__column is None:
        experiment__column = "experiment"

    if treatment__column is None:
        treatment__column = "treatment"

    if wellasint_column is None:
        wellasint_column = "int_well"

    # copy input dataframes
    original_metadata_df = metadata_df.copy()
    original_plate_layout_df = plate__layout_df.copy()

    # add a column transforming wells in numbers
    original_metadata_df[wellasint_column] = original_metadata_df.apply(
        lambda row: extract_number(s=row[well__column]), axis=1
    )

    # add a column with the treatment
    original_metadata_df[treatment__column] = original_metadata_df.apply(
        lambda row: map_fov_categories(
            plate_layout_df=original_plate_layout_df,
            well=row[wellasint_column],
            experiment=row[experiment__column],
            well_column=well__column,
            experiment_column=experiment__column,
            treatment_column=treatment__column,
        ),
        axis=1,
    )

    return original_metadata_df


def map_layout_condition(
    condition_list: Sequence,
    number_type: type[int] | type[float] | None = None,
    regex: str | None = None,
    null_value: tuple = (None, None),
    return_unique: bool = True,
) -> tuple:
    """Split condition labels into prefix and numeric-suffix lists.

    Warning: Deprecated
        Use ``split_text_and_number`` for individual condition labels.

    By default, deduplicate prefixes and suffixes independently, losing their
    pairing. Set ``return_unique=False`` to retain one pair per input label.

    Parameters
    ----------
    condition_list : Sequence
        Labels to parse, each expected to end in digits.
    number_type : type[int] | type[float] | None
        ``int`` or ``float`` for suffix conversion; None leaves
        matching suffixes as strings.
    regex : str | None
        Pattern with prefix and suffix capture groups; defaults to a
        pattern that separates text from trailing digits.
    null_value : tuple
        Prefix and suffix pair used when a label does not match;
        defaults to ``(None, None)``.
    return_unique : bool
        Deduplicate each output list independently; defaults
        to True. Use False to retain input order and pairing.

    Returns
    -------
    tuple
        Two lists: prefixes and suffixes. With ``return_unique=True``, order
        is unspecified and matching positions need not form an original pair.

    Raises
    ------
    ValueError
        A matched suffix cannot be converted to ``number_type``.

    Examples
    --------
    Preserve label order and convert suffixes to integers in legacy code:

    >>> with warnings.catch_warnings():
    ...     warnings.simplefilter("ignore", DeprecationWarning)
    ...     prefixes, suffixes = map_layout_condition(
    ...         ["drug2", "control1"], number_type=int, return_unique=False
    ...     )
    >>> prefixes, suffixes
    (['drug', 'control'], [2, 1])
    """
    warnings.warn(
        "map_layout_condition is deprecated; use split_text_and_number for "
        "individual condition labels instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    if regex is None:
        regex = r"^(.*?)(\d+)$"

    prefixes = []
    suffixes = []
    for condition in condition_list:
        prefix, suffix = split_text_and_number(
            condition, regex=regex, number_type=number_type, null_value=null_value
        )
        prefixes.append(prefix)
        suffixes.append(suffix)

    if return_unique:
        unique_prefixes = list(set(prefixes))
        unique_suffixes = list(set(suffixes))
        return unique_prefixes, unique_suffixes
    else:
        return prefixes, suffixes


def map_treatments(
    metadata_df: pd.DataFrame, plate_layout_df: pd.DataFrame, cfg: DictConfig
) -> pd.DataFrame:
    """Add formatted plate-layout treatments to field-of-view metadata.

    Use the defaults of ``format_series_str`` to replace selected symbols with
    underscores and remove ordinary spaces, preserving letter case. Match
    metadata rows by experiment and numeric well suffix: "well01" matches
    layout well 1. If several layout rows match, use the first.

    Parameters
    ----------
    metadata_df : pd.DataFrame
        One row per field of view, with experiment identifiers
        and string well names ending in digits.
    plate_layout_df : pd.DataFrame
        Layout with experiment, numeric well, and treatment
        columns.
    cfg : DictConfig
        Dataset-splitting section (`config.dataset_splitting`), with
        these keys under `metadata.dataframe_columns`:

        - `experiment_column_name`: Experiment column in both frames.
        - `well_column_name`: Well column in both frames; metadata uses
          string well names ending in digits and the layout uses numbers.
        - `treatment_column_name`: Treatment column in the layout and
          output metadata.

    Returns
    -------
    pd.DataFrame
        Copy of the metadata with treatment and ``"int_well"`` columns added
        or replaced, preserving its index and row order.

    Raises
    ------
    KeyError
        A required metadata or layout column is missing.
    IndexError
        A metadata row has no matching layout row.

    Examples
    --------
    Format a layout treatment before assigning it to metadata:

    >>> cfg = DictConfig({"metadata": {"dataframe_columns": {
    ...     "experiment_column_name": "experiment",
    ...     "well_column_name": "well",
    ...     "treatment_column_name": "treatment",
    ... }}})
    >>> metadata = pd.DataFrame({"experiment": ["A"], "well": ["well1"]})
    >>> layout = pd.DataFrame({
    ...     "experiment": ["A"], "well": [1], "treatment": ["Drug A+B"]
    ... })
    >>> map_treatments(metadata, layout, cfg)["treatment"].tolist()
    ['DrugA_B']
    """
    columns = cfg.metadata.dataframe_columns
    layout = plate_layout_df.copy()
    layout[columns.treatment_column_name] = format_series_str(
        layout[columns.treatment_column_name]
    )
    return map_fov_categories_df(
        metadata_df=metadata_df,
        plate__layout_df=layout,
        well__column=columns.well_column_name,
        experiment__column=columns.experiment_column_name,
        treatment__column=columns.treatment_column_name,
    )
