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

    Rows are recombined and sorted by index. Use a unique, ascending input
    index and concat options that retain index labels to preserve row order.
    An assertion fails if the final index differs from the input index.

    Related rows are not grouped. Split sizes depend on row count and rounding;
    a fixed integer seed reproduces assignments for the same input row order.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame whose rows are assigned to train or test.
    test_size : float
        Fraction of rows assigned to the test set.
    is_train_column : str | None
        Output column name; defaults to ``"is_train"``.
    train_val : int
        Value assigned to training rows.
    test_val : int
        Value assigned to test rows.
    train_test_split_kwargs : dict | None
        Extra scikit-learn split options. None uses
        ``{"random_state": 42}``; an explicit dictionary replaces that
        default. Must not contain ``test_size``.
    concat_kwargs : dict | None
        Options passed to ``pandas.concat``; None uses no
        extra options.

    Returns
    -------
    pd.DataFrame
        Copy of the input with a split column, sorted by index.

    Raises
    ------
    ValueError
        The split size is invalid, the input has insufficient
        rows, or scikit-learn split options are incompatible.
    AssertionError
        The split column already exists, ``test_size`` is
        duplicated, or the combined index differs from the input index.

    Examples
    --------
    Split four rows equally while retaining their index order:

    >>> metadata = pd.DataFrame({"fov": ["a", "b", "c", "d"]})
    >>> labeled = add_train_test_split_clm(metadata, test_size=0.5)
    >>> labeled["is_train"].value_counts().sort_index().to_dict()
    {0: 2, 1: 2}
    >>> labeled.index.tolist()
    [0, 1, 2, 3]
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

    Split metadata rows without grouping wells or balancing treatment classes.
    Fields of view from the same well may enter different splits. Split sizes
    depend on row count and rounding; a fixed integer seed reproduces
    assignments for the same input row order.

    Rows are recombined and sorted by index. Use a unique, ascending input
    index and concat options that retain index labels to preserve row order.
    An assertion fails if the final index differs from the input index.

    Parameters
    ----------
    metadata_df : pd.DataFrame
        Metadata with one row per field of view.
    cfg : DictConfig
        Dataset-splitting section (`config.dataset_splitting`), containing:

        - `processing.split_unit`: Must be `"metadata_row"`.
        - `processing.test_fraction`: Test fraction strictly between
          zero and one.
        - `processing.random_state`: Seed for reproducible assignments.
        - `processing.concat_kwargs`: Options passed to `pandas.concat`.
        - `dataset_split.column`: Name of the new split column.
        - `dataset_split.labels.train` and `dataset_split.labels.test`:
          Distinct labels assigned to the two splits.

    Returns
    -------
    pd.DataFrame
        Copy of the metadata with the split column added, sorted by index.

    Raises
    ------
    ValueError
        The split unit is not ``"metadata_row"``, the test fraction
        is outside ``(0, 1)``, the train and test labels are equal, or the
        input has insufficient rows for the split.
    AssertionError
        The split column already exists or the combined index
        differs from the input index.

    Examples
    --------
    Configure equal train/test splits with numeric labels:

    >>> cfg = DictConfig({
    ...     "processing": {
    ...         "split_unit": "metadata_row", "test_fraction": 0.5,
    ...         "random_state": 42, "concat_kwargs": {},
    ...     },
    ...     "dataset_split": {
    ...         "column": "split", "labels": {"train": 1, "test": 0},
    ...     },
    ... })
    >>> metadata = pd.DataFrame({"fov": ["a", "b", "c", "d"]})
    >>> labeled = split_dataset_train_test(metadata, cfg)
    >>> labeled["split"].value_counts().sort_index().to_dict()
    {0: 2, 1: 2}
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
