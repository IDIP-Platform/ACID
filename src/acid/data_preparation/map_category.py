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

    Args:
        plate_layout_df: Layout containing experiment, well, and treatment columns.
        well: Numeric well identifier to match.
        experiment: Experiment identifier to match.
        well_column: Well column name; defaults to ``"well"``.
        experiment_column: Experiment column name; defaults to ``"experiment"``.
        treatment_column: Treatment column name; defaults to ``"treatment"``.

    Returns:
        object: Treatment value from the first matching layout row.

    Raises:
        KeyError: A required layout column is missing.
        IndexError: No layout row matches the experiment and well.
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

    Extract the numeric suffix of each metadata well, then match it with a
    layout row by experiment and well. The numeric well column is retained.

    Args:
        metadata_df: Metadata containing experiment and well columns.
        plate__layout_df: Layout containing experiment, numeric well, and
            treatment columns.
        well__column: Well column name in both frames; defaults to ``"well"``.
        experiment__column: Experiment column name in both frames; defaults
            to ``"experiment"``.
        treatment__column: Treatment column name in the layout and output;
            defaults to ``"treatment"``.
        wellasint_column: Output column for numeric wells; defaults to
            ``"int_well"``.

    Returns:
        pd.DataFrame: Copy of the metadata with numeric well and treatment
            columns added or replaced.

    Raises:
        KeyError: A required metadata or layout column is missing.
        IndexError: A metadata row has no matching layout row.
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

    Deprecated: Use ``split_text_and_number`` for individual condition labels.

    Args:
        condition_list: Labels to parse, each expected to end in digits.
        number_type: ``int`` or ``float`` for suffix conversion; None leaves
            matching suffixes as strings.
        regex: Pattern with prefix and suffix capture groups; defaults to a
            pattern that separates text from trailing digits.
        null_value: Prefix and suffix pair used when a label does not match;
            defaults to ``(None, None)``.
        return_unique: Remove duplicates from each list independently when
            True; the resulting order is unspecified.

    Returns:
        tuple: Prefix and suffix lists. When ``return_unique`` is False, each
            position corresponds to the same input label.

    Raises:
        ValueError: A matched suffix cannot be converted to ``number_type``.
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

    Format layout treatments with ``format_series_str`` and match metadata
    rows by experiment and numeric well suffix. For example, ``"well2"``
    matches layout well ``2``.

    Args:
        metadata_df: Field-of-view metadata from the extraction stage.
        plate_layout_df: Layout with experiment, numeric well, and treatment
            columns.
        cfg: Dataset-splitting settings specifying the experiment, well, and
            treatment column names for both frames.

    Returns:
        pd.DataFrame: Copy of the metadata with treatment and ``"int_well"``
            columns added or replaced.

    Raises:
        KeyError: A required metadata or layout column is missing.
        IndexError: A metadata row has no matching layout row.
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
