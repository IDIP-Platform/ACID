"""Assign train and test labels to DataFrame rows."""

import pandas as pd
from omegaconf import DictConfig, OmegaConf
from sklearn.model_selection import train_test_split


def add_train_test_split_clm(
    df: pd.DataFrame,
    test_size: float = 0.3,
    is_train_column: str | None = None,
    train_val: int = 1,
    test_val: int = 0,
    train_test_split_kwargs: dict | None = None,
    concat_kwargs: dict | None = None,
) -> pd.DataFrame:
    """Add a column identifying each row's train or test assignment.

    The combined rows are sorted by index. A unique, ascending input index and
    concat options that retain index labels are needed to preserve row order.

    Args:
        df: DataFrame whose rows are assigned to train or test.
        test_size: Fraction of rows assigned to the test set.
        is_train_column: Output column name; defaults to ``"is_train"``.
        train_val: Value assigned to training rows.
        test_val: Value assigned to test rows.
        train_test_split_kwargs: Additional scikit-learn split arguments;
            defaults to ``{"random_state": 42}``. Must not include ``test_size``.
        concat_kwargs: Additional arguments passed to ``pandas.concat``.

    Returns:
        pd.DataFrame: Copy of the input with a split column, sorted by index.

    Raises:
        AssertionError: The split column already exists, ``test_size`` is
            duplicated, or the combined index differs from the input index.
    """
    if is_train_column is None:
        is_train_column = "is_train"

    if train_test_split_kwargs is None:
        train_test_split_kwargs = {"random_state": 42}

    if concat_kwargs is None:
        concat_kwargs = {}

    assert "test_size" not in train_test_split_kwargs, (
        "test_size can't be passed in train_test_split_kwargs. Use the dedicated argument instead."
    )

    assert is_train_column not in df.columns, (
        f"Column '{is_train_column}' already exists in dataframe."
    )

    working_dataframe = df.copy()

    train_dataframe, test_dataframe = train_test_split(
        working_dataframe, test_size=test_size, **train_test_split_kwargs
    )

    train_dataframe = train_dataframe.copy()
    test_dataframe = test_dataframe.copy()

    train_dataframe[is_train_column] = train_val
    test_dataframe[is_train_column] = test_val

    labeled_dataframe = pd.concat(
        [train_dataframe, test_dataframe], **concat_kwargs
    ).sort_index()

    assert set(labeled_dataframe.index) == set(working_dataframe.index), (
        "Index values differ."
    )

    assert labeled_dataframe.index.equals(working_dataframe.index), (
        "Index order differs — result is not aligned to original."
    )

    return labeled_dataframe


def split_dataset_train_test(
    metadata_df: pd.DataFrame, cfg: DictConfig
) -> pd.DataFrame:
    """Add a reproducible train/test split column to metadata.

    Assign each metadata row to train or test using the configured random seed.
    Only row-level splitting is supported.

    Args:
        metadata_df: Metadata with one row per field of view.
        cfg: Dataset-splitting settings for the split unit, test fraction,
            random seed, concat options, output column, and train/test labels.

    Returns:
        pd.DataFrame: Metadata with the split column added.

    Raises:
        ValueError: The split unit is not ``"metadata_row"``, the test fraction
            is outside ``(0, 1)``, or the train and test labels are equal.
        AssertionError: The split column already exists or the combined index
            differs from the input index.
    """
    if cfg.processing.split_unit != "metadata_row":
        raise ValueError("Only metadata_row splitting is implemented")
    if not 0 < cfg.processing.test_fraction < 1:
        raise ValueError("test_fraction must be between zero and one")
    split_labels = cfg.dataset_split.labels
    if split_labels.train == split_labels.test:
        raise ValueError("Train and test labels must differ")
    return add_train_test_split_clm(
        df=metadata_df,
        test_size=cfg.processing.test_fraction,
        is_train_column=cfg.dataset_split.column,
        train_val=split_labels.train,
        test_val=split_labels.test,
        train_test_split_kwargs={"random_state": cfg.processing.random_state},
        concat_kwargs=OmegaConf.to_container(
            cfg.processing.concat_kwargs, resolve=True
        ),
    )
