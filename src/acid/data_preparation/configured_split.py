"""Assign reproducible train, validation, and test labels to metadata rows.

Configured fractions apply per row, so fields of view from one well may receive
different labels. The input and row order are preserved.
"""

import math
import warnings

import numpy as np
import pandas as pd
from omegaconf import DictConfig
from sklearn.model_selection import train_test_split


def split_dataset(dataframe: pd.DataFrame, config: DictConfig) -> pd.DataFrame:
    """Assign train, validation, and test labels to metadata rows.

    Warning: Deprecated
        The packaged configuration does not support this helper.

    Split metadata rows without grouping wells or balancing treatment classes.
    Fields of view from the same well may enter different splits. Requested
    fractions are subject to row-count rounding; a fixed integer seed
    reproduces assignments for the same input row order.

    Args:
        dataframe: Metadata rows to split.
        config: Legacy three-way split settings:

            - `processing.split_unit`: Must be `"metadata_row"`.
            - `processing.train_fraction`, `processing.validation_fraction`,
              and `processing.test_fraction`: Finite, nonnegative fractions
              summing to one. Zero fractions leave a split empty.
            - `processing.random_state`: Seed for reproducible assignments.
            - `dataset_split.column`: Name of the new split column.
            - `dataset_split.labels`: Distinct, hashable labels keyed by
              `train`, `validation`, and `test`.

    Returns:
        Metadata copy with the configured split column added, preserving the
            index and row order.

    Raises:
        ValueError: The split cannot be assigned:

            - The split unit or fractions are invalid, or labels are not distinct.
            - The output column already exists.
            - Metadata is empty or too small for a requested split.

    Examples:
        Supply explicit three-way settings when maintaining legacy code:

        >>> config = DictConfig({
        ...     "processing": {
        ...         "split_unit": "metadata_row", "train_fraction": 0.5,
        ...         "validation_fraction": 0.25, "test_fraction": 0.25,
        ...         "random_state": 42,
        ...     },
        ...     "dataset_split": {
        ...         "column": "split",
        ...         "labels": {
        ...             "train": "train", "validation": "validation", "test": "test",
        ...         },
        ...     },
        ... })
        >>> metadata = pd.DataFrame({"fov": range(8)})
        >>> with warnings.catch_warnings():
        ...     warnings.simplefilter("ignore", DeprecationWarning)
        ...     labeled = split_dataset(metadata, config)
        >>> labeled["split"].value_counts().sort_index().to_dict()
        {'test': 2, 'train': 4, 'validation': 2}
    """
    warnings.warn(
        "split_dataset is deprecated: the packaged configuration does not support "
        "three-way splits.",
        DeprecationWarning,
        stacklevel=2,
    )
    processing = config.processing
    if processing.split_unit != "metadata_row":
        raise ValueError("Only metadata_row splitting is supported")
    fractions = [
        processing.train_fraction,
        processing.validation_fraction,
        processing.test_fraction,
    ]
    if any(
        not math.isfinite(fraction) or fraction < 0 for fraction in fractions
    ) or not math.isclose(sum(fractions), 1):
        raise ValueError("Split fractions must be nonnegative and sum to 1")
    labels = [
        config.dataset_split.labels[name] for name in ("train", "validation", "test")
    ]
    if len(set(labels)) != 3:
        raise ValueError("Split labels must be distinct")
    split_column = config.dataset_split.column
    if split_column in dataframe:
        raise ValueError(f"Split column already exists: {split_column}")
    if dataframe.empty:
        raise ValueError("Cannot split empty metadata")
    labeled_dataframe = dataframe.copy()
    assignments = np.empty(len(labeled_dataframe), dtype=object)
    remaining_indices = np.arange(len(labeled_dataframe))
    active_splits = [
        (fraction, label)
        for fraction, label in zip(fractions, labels, strict=True)
        if fraction > 0
    ]
    remaining_fraction = 1.0
    for fraction, label in active_splits[:-1]:
        selected_indices, remaining_indices = train_test_split(
            remaining_indices,
            train_size=fraction / remaining_fraction,
            random_state=processing.random_state,
        )
        assignments[selected_indices] = label
        remaining_fraction -= fraction
    assignments[remaining_indices] = active_splits[-1][1]
    labeled_dataframe[split_column] = assignments
    return labeled_dataframe
