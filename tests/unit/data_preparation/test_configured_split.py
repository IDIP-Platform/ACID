"""Check legacy three-way split assignments and metadata preservation."""

import pandas as pd
import pytest
from omegaconf import OmegaConf

from acid.data_preparation.configured_split import split_dataset


@pytest.fixture
def legacy_split_config():
    """Return the settings required by the deprecated three-way splitter."""
    return OmegaConf.create(
        {
            "processing": {
                "split_unit": "metadata_row",
                "train_fraction": 0.6,
                "validation_fraction": 0.2,
                "test_fraction": 0.2,
                "random_state": 42,
            },
            "dataset_split": {
                "column": "split",
                "labels": {"train": "train", "validation": "val", "test": "test"},
            },
        }
    )


@pytest.mark.parametrize(
    ("fractions", "expected_counts"),
    [
        ((0.6, 0.2, 0.2), {"train": 12, "val": 4, "test": 4}),
        ((1.0, 0.0, 0.0), {"train": 20}),
        ((0.0, 0.5, 0.5), {"val": 10, "test": 10}),
    ],
)
def test_split_preserves_metadata_and_assigns_reproducible_labels(
    legacy_split_config, fractions, expected_counts
):
    """Preserve duplicate indices, row order, and input values across splits."""
    metadata = pd.DataFrame({"value": range(20)}, index=[3, 1, 3, 2] * 5)
    original = metadata.copy(deep=True)
    (
        legacy_split_config.processing.train_fraction,
        legacy_split_config.processing.validation_fraction,
        legacy_split_config.processing.test_fraction,
    ) = fractions

    with pytest.warns(DeprecationWarning, match="three-way splits"):
        first = split_dataset(metadata, legacy_split_config)
    with pytest.warns(DeprecationWarning, match="three-way splits"):
        second = split_dataset(metadata, legacy_split_config)

    assert first["split"].value_counts().to_dict() == expected_counts
    pd.testing.assert_frame_equal(first.drop(columns="split"), original)
    pd.testing.assert_frame_equal(metadata, original)
    pd.testing.assert_frame_equal(first, second)


@pytest.mark.parametrize("fraction", [-0.1, float("nan"), float("inf"), 0.5])
def test_split_rejects_invalid_fractions(legacy_split_config, fraction):
    """Reject nonfinite, negative, and incorrectly summed fractions."""
    legacy_split_config.processing.train_fraction = fraction

    with (
        pytest.warns(DeprecationWarning),
        pytest.raises(ValueError, match="fractions"),
    ):
        split_dataset(pd.DataFrame({"value": range(20)}), legacy_split_config)
