"""Test structure tensor naming fallbacks and per-axis scale generation."""

import numpy as np
import pytest

from acid.feature_extraction.measure_structure_tensor import MeasureStructureTensor


@pytest.mark.parametrize("axis", [None, -1], ids=["single-image", "multichannel"])
def test_scalar_property_keeps_name_without_ratio_index(axis):
    """Retain scalar property names when no numeric suffix is present."""
    image = np.arange(25, dtype=float).reshape(5, 5)
    labels = np.zeros((5, 5), dtype=np.int64)
    labels[1:4, 1:4] = 1
    if axis is not None:
        image = np.stack([image, image * 2], axis=axis)

    table = MeasureStructureTensor(image).measure_object_anisotropy(
        labels,
        axis=axis,
        erosion_kwargs={"footprint": np.ones((1, 1), dtype=bool)},
        erosion_warning=False,
        regionprops_kwargs={"properties": ["label", "area"], "separator": "-"},
    )

    suffixes = [""] if axis is None else ["-0", "-1"]
    assert set(table.columns) == {"label"} | {
        f"anisotropy_area{suffix}" for suffix in suffixes
    }
    assert table["label"].tolist() == [1]
    for suffix in suffixes:
        assert table[f"anisotropy_area{suffix}"].tolist() == [9]


@pytest.mark.parametrize("axis", [None, -1], ids=["single-image", "multichannel"])
def test_component_index_outside_ratio_pairs_keeps_original_suffix(axis):
    """Retain component suffixes that exceed the number of ratio maps."""
    image = np.arange(25, dtype=float).reshape(5, 5)
    labels = np.zeros((5, 5), dtype=np.int64)
    labels[1:4, 1:4] = 1
    if axis is not None:
        image = np.stack([image, image * 2], axis=axis)

    table = MeasureStructureTensor(image).measure_object_anisotropy(
        labels,
        axis=axis,
        erosion_kwargs={"footprint": np.ones((1, 1), dtype=bool)},
        erosion_warning=False,
        regionprops_kwargs={"properties": ["label", "bbox"], "separator": "-"},
    )

    suffixes = [""] if axis is None else ["-0", "-1"]
    expected = {"label": [1]}
    for suffix in suffixes:
        expected.update(
            {
                f"anisotropy_bbox_1_2{suffix}": [1],
                f"anisotropy_bbox-1{suffix}": [1],
                f"anisotropy_bbox-2{suffix}": [4],
                f"anisotropy_bbox-3{suffix}": [4],
            }
        )
    assert table.to_dict(orient="list") == expected


def test_missing_pair_separator_keeps_ratio_map_indices():
    """Preserve map indices when the optional pair-name separator is absent."""
    image = np.arange(64, dtype=float).reshape(4, 4, 4)
    labels = np.ones_like(image, dtype=np.int64)

    table = MeasureStructureTensor(image).measure_object_anisotropy(
        labels,
        erosion_kwargs={"footprint": np.ones((1, 1, 1), dtype=bool)},
        erosion_warning=False,
        regionprops_kwargs={"properties": ["label", "intensity_mean"]},
        eigen_ratio_kwargs={"kwargs": {}},
    )

    assert set(table.columns) == {
        "label",
        "anisotropy_intensity_mean-0",
        "anisotropy_intensity_mean-1",
        "anisotropy_intensity_mean-2",
    }
    assert table["label"].tolist() == [1]
    assert np.isfinite(table.drop(columns="label").to_numpy()).all()


@pytest.mark.parametrize(
    ("num_sigma", "expected"),
    [
        (0, []),
        (1, [[1, 2]]),
        (3, [[1, 2], [2, 3], [3, 4]]),
    ],
)
def test_per_axis_interpolation_pairs_corresponding_samples(num_sigma, expected):
    """Pair samples from equally sized per-axis scale sequences."""
    image = np.zeros((2, 3))

    scales = MeasureStructureTensor(image).generate_sigma_collection(
        image, min_sigma=[1, 2], max_sigma=[3, 4], num_sigma=num_sigma
    )

    assert scales == expected
