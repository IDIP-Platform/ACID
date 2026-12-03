"""Measure intensity distributions within Boolean image masks.

Use these functions directly on a masked region or pass them through
`extra_properties` to `skimage.measure.regionprops` or
`skimage.measure.regionprops_table` for measurements per labelled object.

Notes
-----
Each function selects values using `intensity_image[mask_image]`. Use a
Boolean `mask_image`: `True` selects pixels, including zero-valued
intensities, and `False` excludes them. Arrays with `uint8` or other integer
dtypes perform integer indexing, including zeros, rather than selecting
positive pixels. For a direct measurement of one label, form a mask such
as `labels == 1`.

Boolean selection flattens the axes covered by the mask and retains any
trailing axes. Reducer defaults determine whether those axes are combined
or measured separately; no channel axis is detected automatically.

Boolean selection creates a copy. A reducer's `overwrite_input=True` option,
where supported, acts on that copy; an `out` buffer can overwrite an input
array it aliases.

For `regionprops` integration, pass the integer label image to scikit-image;
label `0` is background and is ignored. The intensity image must match the
label image's shape, with an optional final channel axis. Scikit-image
supplies a cropped Boolean object mask and, for multichannel intensities,
calls each callback once per channel with that channel's intensity image.
Callbacks registered directly use their defaults; use a wrapper callback
for other `q` or reducer options. See the
[`regionprops` documentation](https://scikit-image.org/docs/stable/api/skimage.measure.html#skimage.measure.regionprops).

Examples
--------
>>> import numpy as np
>>> from skimage.measure import regionprops_table
>>> from acid.feature_extraction.measure_object_instensity import (
...     integrated_intensity, median_intensity,
... )
>>> labels = np.array([[0, 1], [2, 1]])
>>> image = np.array([[0., 2.], [7., 6.]])
>>> channels = np.stack([image, image * 10], axis=-1)
>>> table = regionprops_table(
...     labels, intensity_image=channels, properties=("label",),
...     extra_properties=(median_intensity, integrated_intensity),
... )
>>> table["label"].tolist()
[1, 2]
>>> table["median_intensity-0"].tolist()
[4.0, 7.0]
>>> table["median_intensity-1"].tolist()
[40.0, 70.0]
>>> table["integrated_intensity-0"].tolist()
[8.0, 7.0]
"""

import numpy as np
from scipy.stats import median_abs_deviation, skew


def median_intensity(
    mask_image: np.array, intensity_image: np.array, **kwargs: object
) -> float:
    """Compute the median of the intensity distribution within a masked region.

    Parameters
    ----------
    mask_image : numpy.ndarray of bool
        Boolean mask defining the region of interest. For a direct call,
        match the shape of `intensity_image` or its leading dimensions.
        Integer masks and label arrays are not converted to Boolean masks.
    intensity_image : numpy.ndarray
        Pixel intensities indexed by `mask_image`. Trailing axes not covered
        by the mask remain in the selected array. When used with
        `regionprops`, this is the cropped intensity image for one channel.
    **kwargs
        Keyword arguments passed to `numpy.median`, such as `axis`,
        `keepdims`, and `out`. The default `axis=None` reduces all selected
        values, including retained channel axes.

    Returns
    -------
    median : scalar or numpy.ndarray
        Median of the selected intensity values. With default options, return
        one scalar. Use `axis` and `keepdims` to control the output shape.

    Notes
    -----
    See the
    [module Notes][acid.feature_extraction.measure_object_instensity]
    for Boolean-mask selection and the `regionprops` callback protocol.

    With default options, an empty selection returns `NaN`.
    """
    return np.median(intensity_image[mask_image], **kwargs)


def skew_intensity(
    mask_image: np.array, intensity_image: np.array, **kwargs: object
) -> float:
    """Compute the skewness of the intensity distribution within a masked region.

    This function is taken from
    https://stackoverflow.com/questions/63481913/add-extra-properties-to-regionprops-in-skimage

    Parameters
    ----------
    mask_image : numpy.ndarray of bool
        Boolean mask defining the region of interest. For a direct call,
        match the shape of `intensity_image` or its leading dimensions.
        Integer masks and label arrays are not converted to Boolean masks.
    intensity_image : numpy.ndarray
        Pixel intensities indexed by `mask_image`. Trailing axes not covered
        by the mask remain in the selected array. When used with
        `regionprops`, this is the cropped intensity image for one channel.
    **kwargs
        Keyword arguments passed to `scipy.stats.skew`, such as `axis`,
        `bias`, `nan_policy`, and `keepdims`. Defaults include `axis=0`,
        `bias=True`, and `nan_policy='propagate'`.

    Returns
    -------
    skewness : scalar or numpy.ndarray
        Skewness of the selected intensity values. With a Boolean mask
        covering every axis, return one scalar by default. If direct selection
        retains a channel axis with shape `(pixels, channels)`, the default
        `axis=0` returns one value per channel.

    Notes
    -----
    See the
    [module Notes][acid.feature_extraction.measure_object_instensity]
    for Boolean-mask selection and the `regionprops` callback protocol.

    With default options, empty selections and constant values return `NaN`.
    """
    return skew(intensity_image[mask_image], **kwargs)


def quantile_intensity(
    mask_image: np.array, intensity_image: np.array, q: float = 0.5, **kwargs: object
) -> float:
    """Compute a quantile of the intensity distribution within a masked region.

    Parameters
    ----------
    mask_image : numpy.ndarray of bool
        Boolean mask defining the region of interest. For a direct call,
        match the shape of `intensity_image` or its leading dimensions.
        Integer masks and label arrays are not converted to Boolean masks.
    intensity_image : numpy.ndarray
        Pixel intensities indexed by `mask_image`. Trailing axes not covered
        by the mask remain in the selected array. When used with
        `regionprops`, this is the cropped intensity image for one channel.
    q : float, optional
        Probability of the quantile to compute, between `0` and `1` inclusive.
        Default: `0.5`.
    **kwargs
        Additional keyword arguments passed to `numpy.quantile`, such as
        `axis`, `method`, `keepdims`, and `out`. Defaults are `method='linear'`
        and `axis=None`, which reduces all selected values, including retained
        channel axes.

    Returns
    -------
    quantile : scalar or numpy.ndarray
        The `q`-th quantile of the selected intensity values. With default
        options, return one scalar: the median. Use `axis` and `keepdims`
        to control the output shape; `method` and `out` can affect the dtype.

    Raises
    ------
    AssertionError
        If `q` is outside `[0, 1]`.
    IndexError
        If no pixels are selected for the default reduction.

    Notes
    -----
    See the
    [module Notes][acid.feature_extraction.measure_object_instensity]
    for Boolean-mask selection and the `regionprops` callback protocol.

    Examples
    --------
    >>> import numpy as np
    >>> from acid.feature_extraction.measure_object_instensity import quantile_intensity
    >>> image = np.array([[1., 2.], [3., 10.]])
    >>> mask = np.array([[True, True], [True, False]])
    >>> float(quantile_intensity(mask, image, q=0.75))
    2.5
    """
    assert q not in kwargs, "q should not be passed as a keyword argument"
    assert 0 <= q <= 1, "Quantile must be between 0 and 1 inclusive"
    return np.quantile(intensity_image[mask_image], q=q, **kwargs)


def lower_quartile_intensity(
    mask_image: np.array, intensity_image: np.array, q: float = 0.25, **kwargs: object
) -> float:
    """Compute the lower quartile of the intensity distribution in a masked region.

    Specify `q` to compute a different quantile.

    Parameters
    ----------
    mask_image : numpy.ndarray of bool
        Boolean mask defining the region of interest. For a direct call,
        match the shape of `intensity_image` or its leading dimensions.
        Integer masks and label arrays are not converted to Boolean masks.
    intensity_image : numpy.ndarray
        Pixel intensities indexed by `mask_image`. Trailing axes not covered
        by the mask remain in the selected array. When used with
        `regionprops`, this is the cropped intensity image for one channel.
    q : float, optional
        Probability of the quantile to compute, between `0` and `1` inclusive.
        Default: `0.25`, which gives the lower quartile.
    **kwargs
        Additional keyword arguments passed to `numpy.quantile`, such as
        `axis`, `method`, `keepdims`, and `out`. Defaults are `method='linear'`
        and `axis=None`, which reduces all selected values, including retained
        channel axes.

    Returns
    -------
    quantile : scalar or numpy.ndarray
        The `q`-th quantile of the selected intensity values. With default
        options, return one scalar: the lower quartile. Use `axis` and
        `keepdims` to control the output shape; `method` and `out` can affect
        the dtype.

    Raises
    ------
    AssertionError
        If `q` is outside `[0, 1]`.
    IndexError
        If no pixels are selected for the default reduction.

    Notes
    -----
    See the
    [module Notes][acid.feature_extraction.measure_object_instensity]
    for Boolean-mask selection and the `regionprops` callback protocol.
    """
    assert q not in kwargs, "q should not be passed as a keyword argument"
    assert 0 <= q <= 1, "Quantile must be between 0 and 1 inclusive"
    return np.quantile(intensity_image[mask_image], q=q, **kwargs)


def upper_quartile_intensity(
    mask_image: np.array, intensity_image: np.array, q: float = 0.75, **kwargs: object
) -> float:
    """Compute the upper quartile of the intensity distribution in a masked region.

    Specify `q` to compute a different quantile.

    Parameters
    ----------
    mask_image : numpy.ndarray of bool
        Boolean mask defining the region of interest. For a direct call,
        match the shape of `intensity_image` or its leading dimensions.
        Integer masks and label arrays are not converted to Boolean masks.
    intensity_image : numpy.ndarray
        Pixel intensities indexed by `mask_image`. Trailing axes not covered
        by the mask remain in the selected array. When used with
        `regionprops`, this is the cropped intensity image for one channel.
    q : float, optional
        Probability of the quantile to compute, between `0` and `1` inclusive.
        Default: `0.75`, which gives the upper quartile.
    **kwargs
        Additional keyword arguments passed to `numpy.quantile`, such as
        `axis`, `method`, `keepdims`, and `out`. Defaults are `method='linear'`
        and `axis=None`, which reduces all selected values, including retained
        channel axes.

    Returns
    -------
    quantile : scalar or numpy.ndarray
        The `q`-th quantile of the selected intensity values. With default
        options, return one scalar: the upper quartile. Use `axis` and
        `keepdims` to control the output shape; `method` and `out` can affect
        the dtype.

    Raises
    ------
    AssertionError
        If `q` is outside `[0, 1]`.
    IndexError
        If no pixels are selected for the default reduction.

    Notes
    -----
    See the
    [module Notes][acid.feature_extraction.measure_object_instensity]
    for Boolean-mask selection and the `regionprops` callback protocol.
    """
    assert "q" not in kwargs, "q should not be passed as a keyword argument"
    assert 0 <= q <= 1, "Quantile must be between 0 and 1 inclusive"
    return np.quantile(intensity_image[mask_image], q=q, **kwargs)


def mad_intensity(
    mask_image: np.array, intensity_image: np.array, **kwargs: object
) -> float:
    """Compute the median absolute deviation of masked intensity values.

    Parameters
    ----------
    mask_image : numpy.ndarray of bool
        Boolean mask defining the region of interest. For a direct call,
        match the shape of `intensity_image` or its leading dimensions.
        Integer masks and label arrays are not converted to Boolean masks.
    intensity_image : numpy.ndarray
        Pixel intensities indexed by `mask_image`. Trailing axes not covered
        by the mask remain in the selected array. When used with
        `regionprops`, this is the cropped intensity image for one channel.
    **kwargs
        Keyword arguments passed to `scipy.stats.median_abs_deviation`, such
        as `axis`, `center`, `scale`, and `nan_policy`. Defaults include
        `axis=0`, `center=numpy.median`, `scale=1.0`, and
        `nan_policy='propagate'`.

    Returns
    -------
    mad : scalar or numpy.ndarray
        Median absolute deviation of the selected intensity values. With a
        Boolean mask covering every axis, return one scalar by default.
        If direct selection retains shape `(pixels, channels)`, the default
        `axis=0` returns one value per channel.

    Notes
    -----
    Compute the median of the absolute deviations from the selected center,
    divided by `scale`. The default `scale=1.0` returns the unscaled MAD;
    normal-distribution scaling is available with `scale='normal'`. See the
    [`median_abs_deviation` documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.median_abs_deviation.html).

    See the
    [module Notes][acid.feature_extraction.measure_object_instensity]
    for Boolean-mask selection and the `regionprops` callback protocol.

    With default options, an empty selection returns `NaN`.

    Examples
    --------
    >>> import numpy as np
    >>> from acid.feature_extraction.measure_object_instensity import mad_intensity
    >>> image = np.array([1., 2., 3., 100.])
    >>> mask = np.array([True, True, True, False])
    >>> float(mad_intensity(mask, image))
    1.0
    >>> float(mad_intensity(mask, image, scale=2.0))
    0.5
    """
    return median_abs_deviation(intensity_image[mask_image], **kwargs)


def integrated_intensity(
    mask_image: np.array, intensity_image: np.array, **kwargs: object
) -> float:
    """Sum the pixel intensities within a masked region.

    Parameters
    ----------
    mask_image : numpy.ndarray of bool
        Boolean mask defining the region of interest. For a direct call,
        match the shape of `intensity_image` or its leading dimensions.
        Integer masks and label arrays are not converted to Boolean masks.
    intensity_image : numpy.ndarray
        Pixel intensities indexed by `mask_image`. Trailing axes not covered
        by the mask remain in the selected array. When used with
        `regionprops`, this is the cropped intensity image for one channel.
    **kwargs
        Keyword arguments passed to `numpy.sum`, such as `axis`, `dtype`,
        `keepdims`, `initial`, and `out`. The default `axis=None` sums all
        selected values, including retained channel axes.

    Returns
    -------
    intensity_sum : scalar or numpy.ndarray
        Sum of the selected intensity values. With default options, return one
        scalar. The dtype depends on the input and `dtype` or `out` options;
        integer inputs commonly produce an integer result. Use `axis` and
        `keepdims` to control the output shape.

    Notes
    -----
    See the
    [module Notes][acid.feature_extraction.measure_object_instensity]
    for Boolean-mask selection and the `regionprops` callback protocol.

    With default options, an empty selection returns zero.
    """
    return np.sum(intensity_image[mask_image], **kwargs)
