"""List custom intensity callbacks for scikit-image regionprops."""

from collections.abc import Callable

from acid.feature_extraction.measure_object_instensity import (
    integrated_intensity,
    lower_quartile_intensity,
    mad_intensity,
    median_intensity,
    skew_intensity,
    upper_quartile_intensity,
)


def regionpros_extra_props() -> list[Callable[..., object]]:
    """Return extra intensity measurements for scikit-image regionprops.

    Returns functions, not measured values. Scikit-image calls them for each
    object and channel when supplied through extra_properties.

    Returns:
    -------
    props : list[Callable[..., object]]
        Functions for median, skewness, lower and upper quartiles, median
        absolute deviation, and summed intensity, in that order.

    Examples:
    --------
    >>> import numpy as np
    >>> from skimage.measure import regionprops_table
    >>> from acid.feature_extraction.extra_regionprops import regionpros_extra_props
    >>> labels = np.array([[0, 1], [0, 1]])
    >>> image = np.array([[0., 2.], [0., 6.]])
    >>> measurements = regionprops_table(
    ...     labels, intensity_image=image, properties=("label",),
    ...     extra_properties=regionpros_extra_props(),
    ... )
    >>> measurements["median_intensity"].tolist()
    [4.0]
    """
    props = [
        median_intensity,
        skew_intensity,
        lower_quartile_intensity,
        upper_quartile_intensity,
        mad_intensity,
        integrated_intensity,
    ]
    return props
