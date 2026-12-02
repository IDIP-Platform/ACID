"""Measure image texture using gray-level co-occurrence matrices (GLCMs).

Compute texture measurements for whole images, create local texture maps,
and summarize those maps within labeled objects. Multichannel images are
processed one channel at a time.

Use `measure_haralick_image` for whole-image measurements,
`glcm_feature_map` for local texture maps, and
`measure_haralick_features` for measurements per labeled object.

The original module was reused from the nef_screen project and later
extended in ACID. GLCMs are built with scikit-image; texture properties
are calculated with ACID's Numba-adapted `graycoprops` implementation.

### Summary of Functions:

- `measure_haralick_image`: measures haralick features on an entire image.

- `glcm_feature_map_ch`: computes a Haralick feature map for one object (mask)
    and a one image channel.
    If a mask is passed, the feature map is only computed inside the mask.
    If no mask is passed, the feature map is computed on the entire image.

- `glcm_feature_map`: computes a Haralick feature map for one object (mask, ref to glcm_feature_map_ch)
    and a multi-channel image, by iterating glcm_feature_map_ch per each channel and concatenating the results.

- `parallel_glcm_feature_map`: computes a Haralick feature map for all the label objects in a label_image.
    If the input image has multiple channels, the feature maps can be computed per each channel independently.
    Takes advantage of Dask to parallelize the computation of feature maps per each object and (eventually)
    per each channel.

- `measure_haralick_features`: uses parallel_glcm_feature_map to compute the haralick feature maps of all the label objects
    in a label_image, then measures the regionprops for all the label objects in a label_image based on the computed
    haralick feature maps.


### Haralick Features:

Haralick features are texture features based on the gray-level co-occurrence matrix (GLCM) of an image.
The basic idea is to quantify how often different combinations of pixel brightness values (gray levels) occur in an image,
by comparing pairs of pixels separated by a certain distance and angle.

- **Contrast:** Local intensity variation — how much neighboring pixels differ.
    - **High when:** The image has strong edges or sharp transitions (high texture contrast).
    - **Low when:** The image is smooth or uniform, with little gray-level variation.

- **Dissimilarity:** Average gray-level difference between neighboring pixels (like contrast, but linear rather than squared).
    - **High when:** Adjacent pixels have large intensity differences.
    - **Low when:** Neighboring pixels have similar intensities.

- **Homogeneity (also called Inverse Difference Moment):** Closeness of GLCM elements to the diagonal — i.e., similarity of neighboring pixels.
    - **High when:** Texture is smooth, with little contrast and gradual transitions.
    - **Low when:** Texture is rough or has strong contrasts (values far from diagonal).

- **Energy:** Square root of ASM — same interpretation, just rescaled.
    - **High when:** Texture is consistent or periodic.
    - **Low when:** Texture is noisy or heterogeneous.

- **Correlation:** Linear relationship between neighboring gray levels — the degree to which a pixel's intensity can be predicted from its neighbor.
    - **High when:** There's structured, repetitive texture or gradients (predictable intensity relationships).
    - **Low when:** Texture is random, or gray levels vary without relation.

- **ASM (Angular Second Moment):** Uniformity / orderliness of texture; based on squared GLCM values.
    - **High when:** Texture is highly uniform (repeating pattern, single tone).
    - **Low when:** Texture is random or varied (many co-occurring gray levels).

- **Mean:** Average value of the GLCM.

- **Variance:** Spread of the gray-level distribution around the mean; indicates overall intensity dispersion.

- **Std:** Standard deviation of the GLCM.

- **Entropy:** Texture randomness or complexity.
    - **High when:** The image has irregular, heterogeneous patterns and many gray-level combinations (noisy, complex texture).
    - **Low when:** The texture is regular or uniform, with few dominant gray-level relationships.


**For details on Haralick features and their computation, see:**

- https://scikit-image.org/docs/0.25.x/api/skimage.feature.html#skimage.feature.graycomatrix
- https://scikit-image.org/docs/0.25.x/api/skimage.feature.html#skimage.feature.graycoprops
- https://scikit-image.org/docs/0.25.x/auto_examples/features_detection/plot_glcm.html).


!!! note "IMPORTANT NOTE:"
    As for CellProfiler (https://cellprofiler-manual.s3.amazonaws.com/CPmanual/MeasureTexture.html)
    by default the gray intensity levels are min-max normalized per object bounding box to
    8 levels (0-7) before calculating the GLCM and the haralick features.
    This behavior falls back to the function glcm_feature_map_ch. The behaviour can be
    changed by passing the 'levels' argument in graycomtx_kwargs.
    Ref to the documentation of the functions glcm_feature_map_ch and
    parallel_glcm_feature_map for more details.

"""

from collections.abc import Sequence

import dask.bag as db
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix
from skimage.measure import regionprops, regionprops_table
from skimage.morphology import disk, erosion
from skimage.util.shape import view_as_windows

from acid.image_processing.rescale_intensity import quantize_image

# from skimage.exposure import rescale_intensity
from acid.utils.miscellaneous_utils import _normalize_to_list

from .graycoprops_compiled import graycoprops


def name_column(
    measurement: str,
    prefix: str | None = None,
    suffix: str | None = None,
    prefix_sep: str | None = None,
    suffix_sep: str | None = None,
) -> str:
    """Build a measurement column name from optional name components.

    Parameters
    ----------
    measurement : str
        Base measurement name.
    prefix : str or None, optional
        Text to place before the measurement when a suffix is also given.
    suffix : str or None, optional
        Text to place after the measurement.
    prefix_sep : str or None, optional
        Separator between the prefix and measurement. Defaults to "_".
    suffix_sep : str or None, optional
        Separator between the measurement and suffix. Defaults to "_".

    Returns
    -------
    new_col : str
        The assembled column name. Without a suffix, the current implementation
        returns ``measurement`` unchanged, even if a prefix is provided.

    Examples
    --------
    >>> from acid.feature_extraction.measure_haralick import name_column
    >>> name_column("contrast", suffix="0")
    'contrast_0'
    >>> name_column("contrast", prefix="cell", suffix="0")
    'cell_contrast_0'
    """
    if prefix_sep is None:
        prefix_sep = "_"

    if suffix_sep is None:
        suffix_sep = "_"

    if prefix != None and suffix == None:
        if prefix_sep != None:
            new_col = f"{prefix}{prefix_sep}{measurement}"
        else:
            new_col = f"{prefix}_{measurement}"
    if prefix == None and suffix != None:
        if suffix_sep != None:
            new_col = f"{measurement}{suffix_sep}{suffix}"
        else:
            new_col = f"{measurement}_{suffix}"
    elif prefix != None and suffix != None:
        if prefix_sep != None and suffix_sep == None:
            new_col = f"{prefix}{prefix_sep}{measurement}_{suffix}"
        elif prefix_sep == None and suffix_sep != None:
            new_col = f"{prefix}_{measurement}{suffix_sep}{suffix}"
        elif prefix_sep != None and suffix_sep != None:
            new_col = f"{prefix}{prefix_sep}{measurement}{suffix_sep}{suffix}"
        else:
            new_col = f"{prefix}_{measurement}_{suffix}"
    else:
        new_col = measurement

    return new_col


def measure_haralick_image(
    image: np.ndarray,
    prop: str | Sequence | None = None,
    distances: float | tuple | list | Sequence | None = None,
    angles: float | tuple | list | Sequence | None = None,
    graycomtx_kwargs: dict | None = None,
    sep: str | None = None,
) -> pd.Series:
    """Measure GLCM texture properties across an entire two-dimensional image.

    Build one GLCM for each requested distance and angle with scikit-image, then
    calculate each property with ACID's compiled graycoprops function.

    !!! note "Historical notes (verbatim; may not describe current behavior)"
        Measure haralick features on an entire image.

        Measurements are based on skimage.feature.graycomatrix and skimage.feature.graycoprops (see their documentation for details
        https://scikit-image.org/docs/0.25.x/api/skimage.feature.html#skimage.feature.graycomatrix
        https://scikit-image.org/docs/0.25.x/api/skimage.feature.html#skimage.feature.graycoprops
        https://scikit-image.org/docs/0.25.x/auto_examples/features_detection/plot_glcm.html).

        Image must be 2D (as a corollary, the image is single channel). If 'levels' is
        passed to graycomtx_kwargs, only integer typed input images are supported and only
        positive valued images are supported.

        Returns a pandas Series with haralick measurements.

        NOTE: by default, the image is rescaled to 8 intensity levels (0-7) before calculating the GLCM. To change this behaviour,
        set pass the 'levels' argument in graycomtx_kwargs. For example, if an image
        has pixel values in the range 0-255, setting 'levels' to 256 in graycomtx_kwargs
        will avoid rescaling and use the original pixel values for GLCM calculation.
        Note that 0 is always assumed to be the lowest intensity value and that no
        rescaling is performed if 'levels' is specified. 'levels' is simply the number of
        intensity levels used for GLCM calculation, starting from 0.
        The "levels" argument is passed to graycomatrix, ref to the documentation
        for additional details (https://scikit-image.org/docs/0.25.x/api/skimage.feature.html#skimage.feature.graycomatrix).

        Inputs:
        - image: 2D numpy array. The input image for which the haralick features have to be computed.
        If 'levels' is passed to graycomtx_kwargs, only integer typed input images are supported and only
        positive valued images are supported.

        - prop: str, list of str or None. Single haralick feature (if str) or list of haralick features (if list) to measure. Optional.
        Default: ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation', 'ASM', 'mean', 'variance', 'std', 'entropy'])

        - distances: int, float, tuple, list, sequence or None. The distance (if int or float) or list of distances to use for haralick
        features measurement. Optional. Default: [1].

        - angles: int, float, tuple, list, sequence or None. The angle (if int or float) or list of angles to use for haralick
        features measurement. Optional. Default: [0].

        - graycomtx_kwargs: dict or None. Additional arguments to pass to graycomatrix. Optional. Default: {'levels':8,'symmetric':True,'normed':True})
        NOTE: 'distances' and 'angles' can't be passed here, use the dedicated arguments instead.

        - sep: str or None. The separator to use for column names. Optional. Default: '_'.

        Outputs:
        - haralick_measurements: pandas Series. Series with haralick measurements as values and measurement names as index. Measurements
        per each distance and angle are included. The name of the measurements follow the pattern: {property}{sep}{distance_index}{sep}{angle_index}.
        As a consequence, neither distance nor angle values are included in the measurement names, only their index in the list of distances/angles.
        This is done to avoid problems with special characters or float numbers in column names. Note that when only one distance or angle is
        used, their index is still indicated, as 0, in the measurement name.

    Args:
        image: Two-dimensional grayscale image. If levels is supplied in
            graycomtx_kwargs, values must be nonnegative integers below levels.
        prop: Property name or sequence of names. By default, computes contrast,
            dissimilarity, homogeneity, energy, correlation, ASM, mean, variance,
            std, and entropy. The compiled entropy calculation is unreliable.
        distances: Distance or sequence of distances passed to graycomatrix.
            Defaults to [1].
        angles: Angle or sequence of angles in radians passed to graycomatrix.
            Defaults to [0].
        graycomtx_kwargs: Extra graycomatrix arguments. When None, symmetric and
            normed are True. If levels is absent, clip the image at its 1st and
            99th percentiles, quantize it to levels 0 through 7, and use levels=8.
            Supplying levels skips this quantization; for an 8-bit image with
            values from 0 to 255, levels=256 uses the original values. A
            supplied mapping does not inherit the symmetric or normed defaults.
            Pass distances and angles through their dedicated arguments.
            Mean, variance, and std require normed=True for reliable results.
        sep: Separator used in measurement names. Defaults to "_".

    Returns:
        A pandas Series of measurements in property, distance, then angle order.

    Raises:
        AssertionError: If distances or angles are also in graycomtx_kwargs.
        ValueError: If graycomatrix rejects the image or levels, or graycoprops
            rejects a property.

    Notes:
        Measurement names use positional indices rather than distance or angle
        values. Components are joined with sep to avoid float values and special
        characters in the index:

        - One distance and one angle: property name alone.
        - Multiple distances and one angle: property and distance index.
        - One distance and multiple angles: property, 0, and angle index.
        - Multiple distances and angles: property, distance index, and angle index.

        The GLCM is built with [scikit-image graycomatrix](https://scikit-image.org/docs/0.26.x/api/skimage.feature.html#skimage.feature.graycomatrix), while properties are evaluated with [ACID graycoprops][acid.feature_extraction.graycoprops_compiled.graycoprops]. See [scikit-image graycoprops](https://scikit-image.org/docs/0.26.x/api/skimage.feature.html#skimage.feature.graycoprops) for property definitions and the [GLCM texture example](https://scikit-image.org/docs/0.26.x/auto_examples/features_detection/plot_glcm.html) for an illustration.

    Examples:
        >>> from acid.feature_extraction.measure_haralick import measure_haralick_image
        >>> import numpy as np
        >>> image = np.array([[0, 1], [0, 1]], dtype=np.uint8)
        >>> result = measure_haralick_image(
        ...     image, prop="contrast",
        ...     graycomtx_kwargs={"levels": 2, "symmetric": True, "normed": True},
        ... )
        >>> float(result["contrast"])
        1.0
    """
    # set default properties
    if prop is None:
        prop = [
            "contrast",
            "dissimilarity",
            "homogeneity",
            "energy",
            "correlation",
            "ASM",
            "mean",
            "variance",
            "std",
            "entropy",
        ]
    else:
        # if prop is str, store it in a list, for compatibility with following iteration
        if isinstance(prop, str):
            prop = [prop]

    # set default distances
    if distances is None:
        distances = [1]
    else:
        # if distances are int or float
        # store distances in a list, for compatibility with skimage.feature.graycomatrix
        if isinstance(distances, int) or isinstance(distances, float):
            distances = [distances]

    # set default angles
    if angles is None:
        angles = [0]

    else:
        # if angles are int or float
        # store angles in a list, for compatibility with skimage.feature.graycomatrix
        if isinstance(angles, int) or isinstance(angles, float):
            angles = [angles]

    # set default graycomtx_kwargs
    if graycomtx_kwargs is None:
        graycomtx_kwargs = {"symmetric": True, "normed": True}

    # Rescale image in a 8 steps intensity level, if nothing is indicated in graycomtx_kwargs
    # NOTE: this is the default behaviour of CellProfiler
    if "levels" not in graycomtx_kwargs:
        print(
            "Default: Rescaling image to 8 intensity levels - indicate levels in graycomtx_kwargs to avoid this"
        )
        image = quantize_image(
            image,
            levels=8,
            pmin=1,
            pmax=99,
            out_bottom=0,
            out_dtype=np.uint8,
            percentile_kwargs=None,
            clip_kwargs=None,
            rescale_kwargs=None,
            floor_kwargs=None,
        )

        # image = rescale_intensity(image,out_range=(0,7)).astype(np.uint8)
        graycomtx_kwargs = (
            graycomtx_kwargs.copy()
        )  # to avoid modifying the input dictionary
        graycomtx_kwargs["levels"] = 8

    if sep is None:
        sep = "_"

    assert "distances" not in graycomtx_kwargs, (
        "distances can't be passed to graycomtx_kwargs, use the dedicated argument instead"
    )
    assert "angles" not in graycomtx_kwargs, (
        "angles can't be passed to graycomtx_kwargs, use the dedicated argument instead"
    )

    # Compute GLCM at different angles/distances
    glcm = graycomatrix(image, distances=distances, angles=angles, **graycomtx_kwargs)

    # initialize a collection list
    haralick_measurements_list = []

    # iterate through the properties to measure
    for p in prop:
        # Extract Haralick feature
        haralick_feature = graycoprops(glcm, p)

        # Link measurements to their names in a dictionary
        # haralick_feature_df_val = []
        haralick_feature_df_val = haralick_feature.flatten()
        haralick_feature_df_col = []
        i = 0
        for d in distances:
            j = 0
            for a in angles:
                # Add distance and angle only if more than one is present
                if len(distances) == 1 and len(angles) == 1:
                    full_measurement_name = p
                elif len(distances) > 1 and len(angles) == 1:
                    da_name = f"{i}"
                    full_measurement_name = name_column(
                        measurement=p, suffix=da_name, suffix_sep=sep
                    )
                elif len(distances) == 1 and len(angles) == 1:
                    da_name = f"{j}"
                    full_measurement_name = name_column(
                        measurement=p, suffix=da_name, suffix_sep=sep
                    )
                else:
                    da_name = f"{i}{sep}{j}"
                    full_measurement_name = name_column(
                        measurement=p, suffix=da_name, suffix_sep=sep
                    )

                # haralick_feature_df_val.append(haralick_feature[i][j])
                haralick_feature_df_col.append(full_measurement_name)

                j = j + 1

            i = i + 1

        # Form a dataframe for the measurement
        haralick_feature_df = pd.Series(
            data=haralick_feature_df_val, index=haralick_feature_df_col
        )

        # Collect the dataframe in the collection list
        haralick_measurements_list.append(haralick_feature_df)

    # Concatenate all measurments
    haralick_measurements = pd.concat(haralick_measurements_list, axis=0)

    return haralick_measurements


def glcm_feature_map_ch(
    image: np.typing.ArrayLike,
    props: str | Sequence | None = None,
    distances: float | tuple | list | Sequence | None = None,
    angles: float | tuple | list | Sequence | None = None,
    mask: np.typing.ArrayLike | None = None,
    window_shape: int | tuple = 11,
    graycomtx_kwargs: dict | None = None,
    pad_kwargs: dict | None = None,
    windows_kwargs: dict | None = None,
    zeros_kwargs: dict | None = None,
    concat_kwargs: dict | None = None,
) -> np.ndarray:
    """Compute a Haralick feature map for one object.

    Image must be 2D (as a corollary, the image is single channel). If
    'levels' is passed to graycomtx_kwargs, the image must contain
    nonnegative integer values below 'levels'.

    Mask is assumed to have 0 as background. Everything which is non-zero
    in the mask is considered foreground and part of a single object/region.

    Per each pixel in the object, a patch of the input image centered on the
    pixel and of size window_shape is extracted and the gray-level
    co-occurrence matrix (GLCM) is computed for that patch. Then, the
    Haralick features indicated in props are measured from the GLCM and
    stored in the output feature map at the pixel position. Pixels outside
    the mask remain zero.

    Haralick features are based on `skimage.feature.graycomatrix`; ACID's
    [`graycoprops`][acid.feature_extraction.graycoprops_compiled.graycoprops]
    implementation measures the properties from each GLCM.
    See their documentation for details:

    - [`skimage.feature.graycomatrix`](https://scikit-image.org/docs/0.25.x/api/skimage.feature.html#skimage.feature.graycomatrix)
    - [`skimage.feature.graycoprops`](https://scikit-image.org/docs/0.25.x/api/skimage.feature.html#skimage.feature.graycoprops)
    - [`GLCM Texture Features`](https://scikit-image.org/docs/0.25.x/auto_examples/features_detection/plot_glcm.html)

    The image is padded before extracting patches, to allow feature map
    computation on borders. By default, the padding width is half of the
    window size in all dimensions. The padding behaviour can be changed
    by passing arguments to pad_kwargs.

    By default, the image is rescaled to 8 intensity levels (0-7) before
    calculating the GLCM. To change this behaviour, pass the 'levels'
    argument in graycomtx_kwargs. For example, if an image has pixel
    values in the range 0-255, setting 'levels' to 256 in
    graycomtx_kwargs will avoid rescaling and use the original pixel
    values for GLCM calculation. Note that 0 is always assumed to be the
    lowest intensity value and that no rescaling is performed if 'levels'
    is specified. 'levels' is simply the number of intensity levels used
    for GLCM calculation, starting from 0. Without 'levels', the image
    is clipped at its 1st and 99th percentiles before rescaling.
    The "levels" argument is passed to graycomatrix; refer to its
    documentation for additional details.

    Parameters
    ----------
    image : numpy.ndarray
        2D numpy array. The input image for which the Haralick feature map
        has to be computed. If 'levels' is passed to graycomtx_kwargs,
        the image must contain nonnegative integer values below 'levels'.
    props : str, sequence of str, or None, optional
        Single Haralick feature (if str) or sequence of Haralick features
        to measure. Default: 'contrast'.
    distances : int, float, tuple, list, sequence, or None, optional
        The distance (if int or float) or sequence of distances to use for
        Haralick features measurement. Default: [1].
    angles : int, float, tuple, list, sequence, or None, optional
        The angle (if int or float) or sequence of angles in radians to use
        for Haralick features measurement. Default: [0].
    mask : array_like or None, optional
        2D mask indicating the object/region for which the Haralick feature
        map has to be computed. Nonzero values form one region; labels are
        not processed separately. If None, the entire image is considered
        as the object/region. Default: None.
    window_shape : int or tuple, optional
        The size of the patch to extract around each pixel for GLCM
        computation. If int, the same size is used for all dimensions.
        Default: 11. The window size must allow the requested distances
        and angles. A warning is printed if any window dimension is
        smaller than the maximum distance; the function still attempts
        the calculation and could raise an error.
    graycomtx_kwargs : dict or None, optional
        Additional arguments to pass to graycomatrix. If None, defaults
        to {'symmetric': True, 'normed': True}. A supplied dictionary does
        not inherit these defaults. 'distances' and 'angles' cannot be
        passed here; use the dedicated arguments instead.
    pad_kwargs : dict or None, optional
        Additional arguments to pass to np.pad for image padding before
        patch extraction. If None, defaults to {'mode': 'reflect'}.
        Unless pad_width is supplied, the padding width is set to half
        of the window size in all dimensions.
    windows_kwargs : dict or None, optional
        Additional arguments to pass to skimage.util.shape.view_as_windows
        for patch extraction. Default: {}. 'window_shape' cannot be
        passed here; use its dedicated argument instead.
    zeros_kwargs : dict or None, optional
        Additional arguments to pass to np.zeros for feature map array
        initialization. If None, defaults to {'dtype': float}. 'a'
        cannot be passed here; the shape of the array is hard coded.
    concat_kwargs : dict or None, optional
        Additional arguments to pass to np.concatenate for concatenating
        multiple Haralick measurements per pixel. Default: {}. 'axis'
        cannot be passed here; it is fixed at 0.

    Returns
    -------
    feature_map : numpy.ndarray
        The output Haralick feature map. Its shape is the same as the
        input image, plus an extra dimension of size: number of distances
        calculated * number of angles calculated * number of properties
        measured. This extra dimension, which is always in position -1,
        is where the feature maps per each distance, angle and property
        are stacked. Values outside the mask are zero.

    Raises
    ------
    AssertionError
        If distances or angles are also passed in graycomtx_kwargs,
        window_shape in windows_kwargs, a in zeros_kwargs, or axis
        in concat_kwargs.
    ValueError
        If graycomatrix rejects a window or a requested property is
        invalid for graycoprops.

    Notes
    -----
    In the output array feature maps are stacked on the last dimension
    (position -1). Their order is: measured property, then distance,
    then angle. In other words, when iterating over props, distances,
    and angles in that order, successive feature_map[..., c] slices
    match those properties, distances, and angles.

    Mean, variance, and std require normed=True for reliable results.
    The compiled entropy property is unreliable for some inputs.

    Examples
    --------
    >>> from acid.feature_extraction.measure_haralick import glcm_feature_map_ch
    >>> import numpy as np
    >>> image = np.array([[0, 1, 0], [0, 1, 0], [0, 1, 0]], dtype=np.uint8)
    >>> mask = np.zeros_like(image, dtype=bool)
    >>> mask[1, 1] = True
    >>> feature_map = glcm_feature_map_ch(
    ...     image, mask=mask, window_shape=3,
    ...     graycomtx_kwargs={"levels": 2, "symmetric": True, "normed": True},
    ... )
    >>> feature_map.shape
    (3, 3, 1)
    >>> float(feature_map[1, 1, 0]), float(feature_map[0, 0, 0])
    (1.0, 0.0)
    """
    # use default properties
    if props is None:
        props = ["contrast"]
    else:
        # if prop is str, store it in a list, for compatibility with following iteration
        if isinstance(props, str):
            props = [props]

    # use default distances
    if distances is None:
        distances = [1]
    else:
        # if distances are int or float
        # store distances in a list, for compatibility with skimage.feature.graycomatrix
        if isinstance(distances, int) or isinstance(distances, float):
            distances = [distances]

    # use default angles
    if angles is None:
        angles = [0]
    else:
        # if angles are int or float
        # store angles in a list, for compatibility with skimage.feature.graycomatrix
        if isinstance(angles, int) or isinstance(angles, float):
            angles = [angles]

    # if mask is None, get the entire image as a mask
    if hasattr(mask, "__len__"):
        mask = mask.copy()
    else:
        mask = np.ones(image.shape)

    # if windows_shape is an integer, form a tuple with as many integers as the dimensions of image
    if isinstance(window_shape, int):
        window_shape = tuple(window_shape for d in image.shape)

    # print a warning if the any of the window dimension is smaller than distance, as this could lead to the
    # impossibility of actually measuring the value
    if min(window_shape) < max(distances):
        print(
            f"WARNING: using a window with at least one dimension of size smaller than the max distance to caluculate could lead to errors. Min window dim: {min(window_shape)}. Max distance: {max(distances)}"
        )

    # use defaults
    if graycomtx_kwargs is None:
        graycomtx_kwargs = {"symmetric": True, "normed": True}

    if pad_kwargs is None:
        pad_kwargs = {"mode": "reflect"}

    if windows_kwargs is None:
        windows_kwargs = {}

    if zeros_kwargs is None:
        zeros_kwargs = {"dtype": float}

    if concat_kwargs is None:
        concat_kwargs = {}

    # Rescale image in a 8 steps intensity level, if nothing is indicated in graycomtx_kwargs
    # NOTE: this is the default behaviour of CellProfiler
    if "levels" not in graycomtx_kwargs:
        print(
            "Default: Rescaling image to 8 intensity levels - indicate levels in graycomtx_kwargs to avoid this"
        )
        image = quantize_image(
            image,
            levels=8,
            pmin=1,
            pmax=99,
            out_bottom=0,
            out_dtype=np.uint8,
            percentile_kwargs=None,
            clip_kwargs=None,
            rescale_kwargs=None,
            floor_kwargs=None,
        )

        # image = rescale_intensity(image,out_range=(0,7)).astype(np.uint8)
        graycomtx_kwargs = (
            graycomtx_kwargs.copy()
        )  # to avoid modifying the input dictionary
        graycomtx_kwargs["levels"] = 8

    # Pad image to allow feature map computation on boarders - NOTE: the default, hard coded behavior of using half
    # of the window size (in all dimensions) as pad
    if "pad_width" not in pad_kwargs:
        pad_kwargs = pad_kwargs.copy()  # to avoid modifying the input dictionary
        pad_kwargs["pad_width"] = tuple([(ws // 2, ws // 2) for ws in window_shape])

    assert "window_shape" not in windows_kwargs, (
        "window_shape can't be passed to windows_kwargs, use window_shape argument instead"
    )
    assert "a" not in zeros_kwargs, "image is the input of numpy zeros array"
    assert "distances" not in graycomtx_kwargs, (
        "distances can't be passed to graycomtx_kwargs, use the dedicated argument instead"
    )
    assert "angles" not in graycomtx_kwargs, (
        "angles can't be passed to graycomtx_kwargs, use the dedicated argument instead"
    )
    assert "axis" not in concat_kwargs, (
        "axis can't be passed to concat kwargs as it is hard coded to be in position 0"
    )

    padded = np.pad(image, **pad_kwargs)

    # get indexed patches of the input image
    windows = view_as_windows(padded, window_shape, **windows_kwargs)

    # Initialize a zero array to be updated for storing the feature map
    # NOTE: the feature array has the same shape of the input image, plus an extra dimension of
    # size: number of distances calculated * number of angles calculated. This extra dimension, which is always
    # in position -1, is where the feature maps per each distance and angle are stacked
    feature_map_shape = list(image.shape)
    feature_map_shape.append(len(distances) * len(angles) * len(props))
    feature_map = np.zeros(feature_map_shape, **zeros_kwargs)

    # === === ===
    # === THIS IS WERE THE FUNCTION STARTS TO ONLY WORK IN 2D ===
    # === THIS CAN'T BE AVOIDED AS graycomatrix ONLY ACCEPTS 2D IMAGES ===
    # === === ===

    # Get the coordinates of the mask (NOTE: if a mask is not passed, the mask becomes the entire image)
    rows, cols = np.nonzero(mask)  # only compute inside object
    # Iterate through the coordinates of the mask's pixels
    for i, j in zip(rows, cols):
        # Get a patch of the input image centered on the pixel coordinate and of size window_shape
        patch = windows[i, j]

        # Compute the gray-level co-occurrence matrix of the patch
        glcm = graycomatrix(
            patch, distances=distances, angles=angles, **graycomtx_kwargs
        )

        # Initialize a collection list
        val_l = []

        # Iterate through the properties to measure:
        for p in props:
            # Get the haralick measurement for all distances and angles
            prop_i = graycoprops(glcm, p)

            # Flatten the value
            prop = prop_i.flatten()

            # Collect flatten property in collection list
            val_l.append(prop)

        # Concatenate measurements for multiple features - NOTE: When a single feature is measured, np.concatenate has
        # no effect
        val = np.concatenate(
            val_l, axis=0, **concat_kwargs
        )  # it is known that axis is 0 since prop measurements have been flatten

        # Store haralick measurement in the feature map array
        feature_map[i, j, ...] = val

    return feature_map


def glcm_feature_map(
    image: np.typing.ArrayLike,
    props: str | Sequence | None = None,
    distances: float | tuple | list | Sequence | None = None,
    angles: float | tuple | list | Sequence | None = None,
    mask: np.typing.ArrayLike | None = None,
    channel_axis: int | None = None,
    window_shape: int | tuple = 11,
    graycomtx_kwargs: dict | None = None,
    pad_kwargs: dict | None = None,
    windows_kwargs: dict | None = None,
    zeros_kwargs: dict | None = None,
    glcm_concat_kwargs: dict | None = None,
    stack_channels: bool = True,
    stack_axis: int = -1,
    stack_kwargs: dict | None = None,
    feature_concat_axis: int = -1,
    feature_concat_kwargs: dict | None = None,
) -> np.ndarray:
    """Wrap glcm_feature_map_ch to support multi-channel images.

    If channel_axis is None, behaves exactly like glcm_feature_map_ch.
    If channel_axis is provided, iterates over sub-arrays along
    channel_axis and computes glcm_feature_map_ch for each channel
    independently. The image must have two spatial dimensions and,
    when channel_axis is provided, one channel dimension. The mask is
    shared across channels.

    If stack_channels=True (default), the output shape is (Y, X, F, C),
    where F is the number of features per channel and C is the number
    of channels. By default the channel dimension is in the last
    position, but it can be moved using stack_axis. If
    stack_channels=False, feature maps are flattened across channels
    into an axis of length F * C. By default this axis is last, but it
    can be moved using feature_concat_axis. Within the flattened axis,
    features come first and channels second.

    By default, None is passed to graycomtx_kwargs. If no channel axis
    is specified, the entire image is rescaled to 8 intensity levels
    (0-7) before calculating the GLCM. If a channel axis is specified,
    each channel is independently rescaled to 8 intensity levels (0-7)
    before calculating the GLCM for that channel. Supplying 'levels'
    in graycomtx_kwargs skips this rescaling. Refer to
    glcm_feature_map_ch for more details.

    Parameters
    ----------
    image : numpy.ndarray
        Input image. Must be 2D when channel_axis is None or 3D with
        two spatial dimensions and one channel dimension otherwise.
        If 'levels' is passed to graycomtx_kwargs, the image must
        contain nonnegative integer values below 'levels'.
    props : str, sequence of str, or None, optional
        Haralick properties to measure; same as glcm_feature_map_ch.
        Default: 'contrast'.
    distances : int, float, tuple, list, sequence, or None, optional
        Pixel distances for the GLCM; same as glcm_feature_map_ch.
        Default: [1].
    angles : int, float, tuple, list, sequence, or None, optional
        Angles in radians for the GLCM; same as glcm_feature_map_ch.
        Default: [0].
    mask : array_like or None, optional
        Shared 2D mask for all channels; same as glcm_feature_map_ch.
        Nonzero pixels are measured. If None, all pixels are measured.
        Default: None.
    channel_axis : int or None, optional
        Axis corresponding to channels. If None, the image is treated
        as single-channel. Default: None.
    window_shape : int or tuple, optional
        If channel_axis is None, same as glcm_feature_map_ch. Otherwise,
        an int applies to both spatial dimensions; a tuple must match
        the number of spatial dimensions (image.ndim - 1). Default: 11.
    graycomtx_kwargs : dict or None, optional
        Additional arguments for graycomatrix, forwarded to each
        glcm_feature_map_ch call. Default: None.
    pad_kwargs : dict or None, optional
        Additional np.pad arguments forwarded to glcm_feature_map_ch.
        Default: None.
    windows_kwargs : dict or None, optional
        Additional view_as_windows arguments forwarded to
        glcm_feature_map_ch. Default: None.
    zeros_kwargs : dict or None, optional
        Additional np.zeros arguments forwarded to glcm_feature_map_ch.
        Default: None.
    glcm_concat_kwargs : dict or None, optional
        Same as concat_kwargs in glcm_feature_map_ch. These arguments
        combine properties within each channel. Default: None.
    stack_channels : bool, optional
        If True, keeps the channel dimension separate (recommended).
        If False, flattens channel features into one axis.
        Default: True. Ignored when channel_axis is None.
    stack_axis : int, optional
        Axis along which the channel dimension is placed when
        stack_channels=True. Default: -1. Ignored when channel_axis
        is None.
    stack_kwargs : dict or None, optional
        Intended as additional np.stack arguments. The current
        implementation checks that 'axis' is absent but does not pass
        this dictionary to np.stack. Default: None. Ignored when
        channel_axis is None.
    feature_concat_axis : int, optional
        Axis along which the flattened feature dimension is placed
        when stack_channels=False. Default: -1. Ignored when
        channel_axis is None.
    feature_concat_kwargs : dict or None, optional
        Intended as additional np.concatenate arguments. The current
        implementation checks that 'axis' is absent but reshapes the
        stacked array instead of calling np.concatenate. Default:
        None. Ignored when channel_axis is None.

    Returns
    -------
    feature_map : numpy.ndarray
        Array containing Haralick feature maps. With no channel_axis,
        the shape is (Y, X, F), as for glcm_feature_map_ch. With
        stack_channels=True, the shape is (Y, X, F, C) before any
        stack_axis move. With stack_channels=False, the function
        returns the locally named flattened array of shape
        (Y, X, F * C) before any feature_concat_axis move.

    Raises
    ------
    AssertionError
        If a tuple window_shape does not match the number of spatial
        dimensions, or if 'axis' is supplied in stack_kwargs or
        feature_concat_kwargs. glcm_feature_map_ch may also reject
        reserved forwarded arguments.
    ValueError
        If a requested property or GLCM window is invalid, as raised
        by glcm_feature_map_ch.

    Notes
    -----
    F is len(props) * len(distances) * len(angles), after defaults and
    scalar arguments are normalized by glcm_feature_map_ch. The
    feature axis is ordered by property, distance, then angle.
    For the flattened result, channels vary fastest within each
    feature. A supplied graycomtx_kwargs dictionary without 'levels'
    still triggers independent rescaling of each channel.

    Examples
    --------
    >>> from acid.feature_extraction.measure_haralick import glcm_feature_map
    >>> import numpy as np
    >>> image = np.zeros((3, 3, 2), dtype=np.uint8)
    >>> image[1, :, :] = 1
    >>> mask = np.zeros((3, 3), dtype=bool)
    >>> mask[1, 1] = True
    >>> feature_map = glcm_feature_map(
    ...     image, mask=mask, window_shape=3, channel_axis=-1,
    ...     graycomtx_kwargs={"levels": 2, "symmetric": True, "normed": True},
    ... )
    >>> feature_map.shape
    (3, 3, 1, 2)
    >>> flattened = glcm_feature_map(
    ...     image, mask=mask, window_shape=3, channel_axis=-1,
    ...     graycomtx_kwargs={"levels": 2, "symmetric": True, "normed": True},
    ...     stack_channels=False,
    ... )
    >>> flattened.shape
    (3, 3, 2)
    """
    # Single-channel case → delegate directly
    if channel_axis is None:
        return glcm_feature_map_ch(
            image=image,
            props=props,
            distances=distances,
            angles=angles,
            mask=mask,
            window_shape=window_shape,
            graycomtx_kwargs=graycomtx_kwargs,
            pad_kwargs=pad_kwargs,
            windows_kwargs=windows_kwargs,
            zeros_kwargs=zeros_kwargs,
            concat_kwargs=glcm_concat_kwargs,
        )

    # Set defaults
    if stack_kwargs is None:
        stack_kwargs: dict = {}
    else:
        assert "axis" not in stack_kwargs, (
            "axis can't be passed to stack_kwargs. Use stack_axis argument instead."
        )

    if feature_concat_kwargs is None:
        feature_concat_kwargs: dict = {}
    else:
        assert "axis" not in feature_concat_kwargs, (
            "axis can't be passed to feature_concat_kwargs. Use feature_concat_axis argument instead."
        )

    # ensure that window_shape is specific for channels, if channel axis is passed and
    # window shape is a tuple
    if not isinstance(window_shape, int):
        assert len(window_shape) == image.ndim - 1, (
            "If channel axis is passed and window_shape is a tuple, window_shape must match spatial dims (excluding channel axis)"
        )

    # Prepare image
    image = np.asarray(image)
    image_moved = np.moveaxis(image, channel_axis, 0)  # (C, ...)

    # Handle mask (shared across channels)
    if hasattr(mask, "__len__"):
        mask = mask.copy()

    feature_maps = []

    # Compute per-channel feature maps
    for ch in image_moved:
        fm = glcm_feature_map_ch(
            image=ch,
            props=props,
            distances=distances,
            angles=angles,
            mask=mask,
            window_shape=window_shape,
            graycomtx_kwargs=graycomtx_kwargs,
            pad_kwargs=pad_kwargs,
            windows_kwargs=windows_kwargs,
            zeros_kwargs=zeros_kwargs,
            concat_kwargs=glcm_concat_kwargs,
        )
        feature_maps.append(fm)

    # Stack channels → shape (..., F, C)
    feature_map = np.stack(feature_maps, axis=-1)

    # return stacked channels by default
    if stack_channels:
        # If stack_axis is not last, move axis
        if stack_axis != -1:
            feature_map = np.moveaxis(feature_map, -1, stack_axis)
        return feature_map

    # Flatten channels into feature axis
    # Move channel axis next to feature axis, then reshape
    *spatial_dims, F, C = feature_map.shape

    # reshape to (..., F*C)
    flattened = feature_map.reshape(*spatial_dims, F * C)

    # If feature_concat_axis is not last, move axis
    if feature_concat_axis != -1:
        flattened = np.moveaxis(flattened, -1, feature_concat_axis)

    return flattened


def glcm_object(
    region,
    channel_index: int = -1,
    props: str | Sequence | None = None,
    distances: float | tuple | list | Sequence | None = None,
    angles: float | tuple | list | Sequence | None = None,
    window_shape: int | tuple = 11,
    graycomtx_kwargs: dict | None = None,
    pad_kwargs: dict | None = None,
    windows_kwargs: dict | None = None,
    zeros_kwargs: dict | None = None,
    glcm_concat_kwargs: dict | None = None,
) -> tuple:
    """Compute a feature map for a segmented object in a given channel.

    Wrapper for Dask: select one channel from the region's cropped
    intensity image, use the region image as its mask, and compute a
    local Haralick feature map. See
    [glcm_feature_map][acid.feature_extraction.measure_haralick.glcm_feature_map]
    for details.

    Parameters
    ----------
    region : RegionProperties
        Segmented object returned by skimage.measure.regionprops with an
        intensity image. The intensity image must have its channel axis in
        position -1, and the region image must be a two-dimensional mask.
    channel_index : int, optional
        Index of the channel to select from the last axis of the region's
        intensity image. Default: -1, the last channel.
    props : str, sequence of str, or None, optional
        Haralick properties to measure; passed to glcm_feature_map.
        Default: 'contrast'.
    distances : int, float, tuple, list, sequence, or None, optional
        Pixel distances for the GLCM; passed to glcm_feature_map.
        Default: [1].
    angles : int, float, tuple, list, sequence, or None, optional
        Angles in radians for the GLCM; passed to glcm_feature_map.
        Default: [0].
    window_shape : int or tuple, optional
        Window size for the selected two-dimensional channel; passed to
        glcm_feature_map. Default: 11.
    graycomtx_kwargs : dict or None, optional
        Additional graycomatrix arguments; passed to glcm_feature_map.
        Default: None. Supplying 'levels' skips the default rescaling.
    pad_kwargs : dict or None, optional
        Additional np.pad arguments; passed to glcm_feature_map.
        Default: None.
    windows_kwargs : dict or None, optional
        Additional view_as_windows arguments; passed to glcm_feature_map.
        Default: None.
    zeros_kwargs : dict or None, optional
        Additional np.zeros arguments for the local feature map; passed to
        glcm_feature_map. Default: None.
    glcm_concat_kwargs : dict or None, optional
        Additional np.concatenate arguments for combining properties;
        passed to glcm_feature_map. Default: None.

    Returns
    -------
    label : int
        The region's label.
    bbox : tuple of int
        The region's bounding box as (min_row, min_col, max_row, max_col).
    channel_index : int
        The selected channel index, as passed to this function.
    fmap_local : numpy.ndarray
        Haralick feature map for the selected channel within the region's
        bounding box. Its shape is (height, width, F), where F is the
        number of requested properties times distances times angles.
        Pixels outside the region mask are zero.

    Raises
    ------
    IndexError
        If channel_index is outside the region's channel axis.
    AssertionError
        If glcm_feature_map rejects reserved forwarded arguments.
    ValueError
        If a requested property or GLCM window is invalid, as raised by
        glcm_feature_map.

    Notes
    -----
    The channel axis is expected in position -1. A channel axis is
    always expected: if a region has a single channel, it still needs
    an axis of size 1 in position -1.

    By default, None is passed to graycomtx_kwargs. As a consequence,
    the cropped channel image is rescaled to 8 intensity levels (0-7)
    before calculating the GLCM. Refer to the documentation of
    [glcm_feature_map_ch][acid.feature_extraction.measure_haralick.glcm_feature_map_ch]
    for more details.

    Examples
    --------
    >>> from acid.feature_extraction.measure_haralick import glcm_object
    >>> import numpy as np
    >>> from skimage.measure import regionprops
    >>> image = np.zeros((3, 3, 1), dtype=np.uint8)
    >>> image[1, :, 0] = 1
    >>> region = regionprops(
    ...     np.ones((3, 3), dtype=np.uint8), intensity_image=image
    ... )[0]
    >>> label, bbox, channel_index, fmap_local = glcm_object(
    ...     region, channel_index=0, window_shape=3,
    ...     graycomtx_kwargs={"levels": 2, "symmetric": True, "normed": True},
    ... )
    >>> label, bbox, channel_index, fmap_local.shape
    (1, (0, 0, 3, 3), 0, (3, 3, 1))
    """
    # Get the region/object bounding box for the intensity image
    # (aka - the image for which haralick feature map has to be computed cropped to contain the region/object)
    sub_image = region.intensity_image[..., channel_index]  # pick channel

    # Get the region/object for the segmentation mask
    # (aka - the labelled image with object segmentation cropped to contain the region/object)
    mask = region.image

    # Compute glcm_feature_map for the region/segmented object
    fmap_local = glcm_feature_map(
        image=sub_image,
        mask=mask,
        props=props,
        distances=distances,
        angles=angles,
        channel_axis=None,  # channel axis is already handled by picking the channel in sub_image
        window_shape=window_shape,
        graycomtx_kwargs=graycomtx_kwargs,
        pad_kwargs=pad_kwargs,
        windows_kwargs=windows_kwargs,
        zeros_kwargs=zeros_kwargs,
        glcm_concat_kwargs=glcm_concat_kwargs,
    )

    return (region.label, region.bbox, channel_index, fmap_local)


def parallel_glcm_feature_map(
    image: np.ndarray,
    label_image: np.ndarray,
    props: str | Sequence | None = None,
    distances: float | tuple | list | Sequence | None = None,
    angles: float | tuple | list | Sequence | None = None,
    channel_axis: int | None = -1,
    window_shape: int | tuple = 11,
    regionprops_kwargs: dict | None = None,
    daskbag_kwargs: dict | None = None,
    graycomtx_kwargs: dict | None = None,
    pad_kwargs: dict | None = None,
    windows_kwargs: dict | None = None,
    zeros_kwargs: dict | None = None,
    glcm_concat_kwargs: dict | None = None,
) -> np.ndarray:
    """Compute a Haralick feature map for all labeled objects.

    If the input image has multiple channels, the feature maps are
    computed for each channel independently. The function uses Dask to
    process each object and channel as a separate task.

    Image must be 2D or 3D (multi-channel). For a 2D image, pass
    channel_axis=None; the signature's default of -1 treats the last
    image dimension as channels. If 'levels' is passed to
    graycomtx_kwargs, the image must contain nonnegative integer values
    below 'levels'. A time axis is not supported as a channel axis.

    label_image is assumed to have 0 as background and positive
    integers for label objects. Feature maps are only computed inside
    the label objects. Pixels not belonging to any object have value 0
    in the output feature map. For each object pixel, a patch centered
    on that pixel and of size window_shape is extracted. A gray-level
    co-occurrence matrix (GLCM) is computed for the patch, and the
    Haralick features indicated in props are stored at that pixel.

    Haralick features are based on
    [skimage.feature.graycomatrix](https://scikit-image.org/docs/0.25.x/api/skimage.feature.html#skimage.feature.graycomatrix).
    Properties are measured by
    [ACID graycoprops][acid.feature_extraction.graycoprops_compiled.graycoprops];
    see [skimage.feature.graycoprops](https://scikit-image.org/docs/0.25.x/api/skimage.feature.html#skimage.feature.graycoprops)
    for property definitions and the
    [GLCM texture example](https://scikit-image.org/docs/0.25.x/auto_examples/features_detection/plot_glcm.html)
    for an illustration.

    In the output array, a channel axis is always added in position
    -2, before the feature maps axis. The shape is (Y, X, C, FM),
    where Y and X are the image height and width, C is the number of
    channels, and FM is the number of properties times distances times
    angles. The feature maps on the final axis are ordered by measured
    property, then distance, then angle.

    The image is padded before extracting patches, to allow feature
    map computation on borders. By default, the padding width is half
    of the window size in all dimensions. The padding behaviour can
    be changed by passing arguments to pad_kwargs.

    Parameters
    ----------
    image : numpy.ndarray
        2D or 3D image for which to compute the Haralick feature map.
        A 3D image must have two spatial dimensions and one channel
        dimension. If 'levels' is supplied in graycomtx_kwargs, values
        must be nonnegative integers below 'levels'.
    label_image : numpy.ndarray
        2D image indicating the objects/regions. Pixels with value 0
        are background; positive integers indicate label objects.
        Its shape must match the spatial shape of image.
    props : sequence of str
        Haralick properties to measure. Pass a nonempty sequence, such
        as ['contrast']. Although the signature defaults to None and
        accepts a string, None fails during result allocation and a
        string gives an incorrect feature-axis size.
    distances : sequence of int or float
        Distances to use for GLCM measurement. Pass a nonempty sequence,
        such as [1]. The signature's None and scalar alternatives fail
        when the result shape is assembled.
    angles : sequence of int or float
        Angles in radians for GLCM measurement. Pass a nonempty
        sequence, such as [0]. The signature's None and scalar
        alternatives fail when the result shape is assembled.
    channel_axis : int or None, optional
        Axis of the input image corresponding to channels. If None,
        the image is treated as single-channel and a channel axis of
        length 1 is added to the output. Pass None for a 2D image.
        Default: -1.
    window_shape : int or tuple, optional
        Patch size for each GLCM calculation; passed to
        glcm_feature_map_ch. Default: 11. If a window dimension is
        smaller than the maximum distance, the downstream function
        prints a warning and still attempts the calculation.
    regionprops_kwargs : dict or None, optional
        Additional arguments passed to skimage.measure.regionprops.
        Default: {}.
    daskbag_kwargs : dict or None, optional
        Additional arguments passed to dask.bag.from_sequence.
        Default: {'npartitions': 8}. The number of tasks is the number
        of objects times the number of channels.
    graycomtx_kwargs : dict or None, optional
        Additional graycomatrix arguments passed to
        glcm_feature_map_ch. If None, symmetric and normed default to
        True, and each object's cropped channel image is quantized to
        8 intensity levels. A supplied dictionary does not inherit
        those symmetric and normed defaults. Pass distances and angles
        through their dedicated arguments.
    pad_kwargs : dict or None, optional
        Additional np.pad arguments passed to glcm_feature_map_ch.
        If None, padding defaults to reflect mode.
    windows_kwargs : dict or None, optional
        Additional view_as_windows arguments passed to
        glcm_feature_map_ch. Default: None.
    zeros_kwargs : dict
        Additional np.zeros arguments for allocating the output map;
        pass a mapping such as {'dtype': float}. Although the
        signature defaults to None, that value fails during output
        allocation. The same mapping is forwarded to each object map.
    glcm_concat_kwargs : dict or None, optional
        Additional np.concatenate arguments for combining properties
        within each object and channel; passed to glcm_feature_map_ch.
        Default: None. 'axis' is reserved by the downstream function.

    Returns
    -------
    fmap : numpy.ndarray
        Haralick feature map of shape (Y, X, C, FM). FM equals
        len(props) * len(distances) * len(angles) for valid sequence
        inputs. The feature axis is last and the channel axis is
        second to last, including for a 2D single-channel image.
        Background pixels are zero. With no label objects, the result
        is a zero-filled map when the required arguments are supplied.

    Raises
    ------
    AssertionError
        If channel_axis is neither an integer nor None, or if a
        downstream function rejects a reserved forwarded argument.
    TypeError
        If props, distances, or angles is None; if distances or angles
        is scalar; or if zeros_kwargs is None at output allocation.
    ValueError
        If regionprops, graycomatrix, or graycoprops rejects an input.

    Notes
    -----
    By default, None is passed to graycomtx_kwargs downstream. Each
    individual object bounding box is then rescaled to 8 intensity
    levels (0-7). With multiple channels, each object's channel is
    rescaled independently. Setting 'levels' avoids all intensity
    rescaling and specifies the allowed gray levels, starting at 0.
    For example, 'levels'=256 can retain uint8 values from 0 to 255;
    'levels'=200 requires all input values to be below 200. Refer to
    [glcm_feature_map_ch][acid.feature_extraction.measure_haralick.glcm_feature_map_ch]
    for more details.

    A suggested Dask partition count is about four times the number
    of workers and about ten tasks per partition. For positive
    n_tasks, the original guidance gives:

    ```python
    npartitions = min(max(n_tasks // 10, n_workers * 4), n_tasks)
    ```

    Examples
    --------
    >>> from acid.feature_extraction.measure_haralick import parallel_glcm_feature_map
    >>> import dask
    >>> import numpy as np
    >>> image = np.array([[0, 1, 0], [0, 1, 0], [0, 1, 0]], dtype=np.uint8)
    >>> labels = np.ones((3, 3), dtype=np.uint8)
    >>> with dask.config.set(scheduler="synchronous"):
    ...     fmap = parallel_glcm_feature_map(
    ...         image, labels, props=["contrast"], distances=[1], angles=[0],
    ...         channel_axis=None, window_shape=3,
    ...         graycomtx_kwargs={"levels": 2, "symmetric": True, "normed": True},
    ...         zeros_kwargs={"dtype": float},
    ...         daskbag_kwargs={"npartitions": 1},
    ...     )
    >>> fmap.shape
    (3, 3, 1, 1)
    """
    assert isinstance(channel_axis, int) or channel_axis == None, (
        "channel_axis must be either int or None"
    )

    # Copy image and label
    image = image.copy()
    label_image = label_image.copy()

    # Set defaults
    if regionprops_kwargs is None:
        regionprops_kwargs = {}

    if daskbag_kwargs is None:
        daskbag_kwargs = {"npartitions": 8}

    # move channel axis to the last position, if present - or add an axis of size 1 in the last position of image if no
    # channel axis is present
    if isinstance(channel_axis, int):
        image_with_ch_last = np.moveaxis(image, channel_axis, -1)

    else:
        image_with_ch_last = np.expand_dims(image, axis=-1)

    # # Rescale image in a 8 steps intensity level, if nothing is indicated in graycomtx_kwargs
    # # NOTE: this is the default behaviour of CellProfiler
    # # NOTE: this rescaling is done per each channel individually if channel_axis is not None!!!
    # if 'levels' not in graycomtx_kwargs:

    #     # print a warning
    #     print("Default: Rescaling image to 8 intensity levels - indicate levels in graycomtx_kwargs to avoid this")

    #     # unstack channels and rescale them individually if a channel axis is present
    #     if isinstance(channel_axis, int):

    #         # unstack channels
    #         unstacked_channels = [image_with_ch_last[..., ch] for ch in range(image_with_ch_last.shape[-1])]
    #         # rescale each channel individually
    #         rescaled_channels = [rescale_intensity(unstacked_channels[ch], out_range=(0,7)).astype(np.uint8) for ch in range(image_with_ch_last.shape[-1])]
    #         # restack channels
    #         image_with_ch_last = np.stack(rescaled_channels, axis=-1)

    #     # else, rescale the single channel image
    #     else:
    #         image_with_ch_last = rescale_intensity(image_with_ch_last,out_range=(0,7)).astype(np.uint8)

    #     graycomtx_kwargs = graycomtx_kwargs.copy()  # to avoid modifying the input dictionary
    #     # set the levels parameter in graycomtx_kwargs
    #     graycomtx_kwargs['levels']=8

    # get the number of channels
    n_channels = image_with_ch_last.shape[-1]

    # get the properties of the individual objects in label_image
    regions = regionprops(
        label_image, intensity_image=image_with_ch_last, **regionprops_kwargs
    )

    # build (region, channel) pairs and include them in a list of tasks
    tasks = [(region, ch) for region in regions for ch in range(n_channels)]

    # include tasks in a dask.bag
    bag = db.from_sequence(tasks, **daskbag_kwargs)

    # compute tasks in the dask.bag in parallel
    results = bag.map(
        lambda rc: glcm_object(
            rc[0],
            channel_index=rc[1],
            props=props,
            distances=distances,
            angles=angles,
            window_shape=window_shape,
            graycomtx_kwargs=graycomtx_kwargs,
            pad_kwargs=pad_kwargs,
            windows_kwargs=windows_kwargs,
            zeros_kwargs=zeros_kwargs,
            glcm_concat_kwargs=glcm_concat_kwargs,
        )
    ).compute()

    # Assemble full-size feature map

    # Initialize a zero array to be updated for storing the feature map
    # NOTE: the feature array has the same shape of the input image, plus an extra dimension of
    # size: number of distances calculated * number of angles calculated. This extra dimension, which is always
    # in position -1, is where the feature maps per each distance and angle are stacked
    fmap_shape = list(image_with_ch_last.shape) + [
        len(distances) * len(angles) * len(props)
    ]
    fmap = np.zeros(fmap_shape, **zeros_kwargs)

    for label, bbox, channel_axis, fmap_local in results:
        minr, minc, maxr, maxc = bbox
        fmap[minr:maxr, minc:maxc, channel_axis, :] += fmap_local

    return fmap


def haralick_compute_feature_count(kwargs, n_channels):
    """Get the number of feature functions computed by Haralick map helpers.

    Count features for glcm_feature_map_ch, glcm_feature_map, and
    parallel_glcm_feature_map. Use the result in combination with
    dask.map_overlap.

    Parameters
    ----------
    kwargs : dict
        Contains arguments for a Haralick feature-map function. The keys props,
        distances, and angles default to ['contrast'], [1], and [0]
        when absent or None. Scalar strings and numbers are treated as
        one-element lists. If channel_axis is absent or None, the
        helper treats the image as single-channel; otherwise,
        stack_channels defaults to True.
    n_channels : int
        Specifies the number of image channels. Used only when channel_axis is not
        None and stack_channels is False.

    Returns
    -------
    feature_count : int
        Counts properties times distances times angles per channel.
        When channels are flattened, this count is multiplied by
        n_channels.
    channels_separate : bool or None
        Indicates channel layout: None when channel_axis is absent or None;
        True when channels stay separate; False when their features are
        flattened.

    Raises
    ------
    TypeError
        Occurs if a non-scalar props, distances, or angles value is not
        iterable, or if the feature count cannot be multiplied by
        n_channels when channels are flattened.

    Notes
    -----
    Checks whether channel_axis is None but does not validate that it
    identifies a channel axis. Does not inspect
    an image or calculate any feature maps.

    Examples
    --------
    >>> from acid.feature_extraction.measure_haralick import (
    ...     haralick_compute_feature_count,
    ... )
    >>> haralick_compute_feature_count({}, n_channels=2)
    (1, None)
    >>> options = {
    ...     "props": ["contrast", "energy"],
    ...     "distances": [1, 2],
    ...     "angles": [0],
    ...     "channel_axis": -1,
    ... }
    >>> haralick_compute_feature_count(options, n_channels=2)
    (4, True)
    >>> haralick_compute_feature_count(
    ...     {**options, "stack_channels": False}, n_channels=2
    ... )
    (8, False)
    """
    props = _normalize_to_list(kwargs.get("props"), ["contrast"])
    distances = _normalize_to_list(kwargs.get("distances"), [1])
    angles = _normalize_to_list(kwargs.get("angles"), [0])

    F_per_channel = len(props) * len(distances) * len(angles)

    if kwargs.get("channel_axis") == None:
        return F_per_channel, None
    else:
        if kwargs.get("stack_channels", True):
            return F_per_channel, True
        else:
            return F_per_channel * n_channels, False


def haralick_prop_ch_map(
    props: Sequence, distances: Sequence, angles: Sequence, sep: str = "_"
) -> dict:
    """Build a dictionary mapping Haralick feature-map indices to names.

    Use the dictionary to rename columns of regionprops_table output
    when measuring Haralick feature maps. Map each feature index to a
    property name and the positions of its distance and angle.

    Parameters
    ----------
    props : sequence of str
        Provide property names in feature-map order. Pass a sequence
        such as ["contrast"]; a plain string is iterated character by
        character.
    distances : sequence
        Provide distances in feature-map order. Use their positions,
        rather than their values, in the mapped names.
    angles : sequence
        Provide angles in feature-map order. Use their positions,
        rather than their values, in the mapped names.
    sep : str, optional
        Separate the property, distance position, and angle position.
        Default: "_".

    Returns
    -------
    output_dict : dict[int, str]
        Map each zero-based feature index to a name of the form
        ``{property}{sep}{distance_index}{sep}{angle_index}``.
        Advance indices in property, distance, then angle order.

    Raises
    ------
    TypeError
        Occurs if props, distances, or angles is not iterable.

    Notes
    -----
    Include distance and angle positions even when each sequence has
    only one element. Use positions instead of values to avoid float
    numbers or special characters in column names. Return an empty
    dictionary if any of the three sequences is empty.

    Examples
    --------
    >>> from acid.feature_extraction.measure_haralick import haralick_prop_ch_map
    >>> haralick_prop_ch_map(["contrast"], [1, 2], [0])
    {0: 'contrast_0_0', 1: 'contrast_1_0'}
    >>> haralick_prop_ch_map(["energy"], [3], [0], sep="-")
    {0: 'energy-0-0'}
    """
    # Initialize the output dictionary, to be updated
    output_dict = {}

    # Initialize a positional counter
    pos_counter = 0

    # Iterate throught properties
    for p in props:
        # Iterate through distances
        for d_pos, d in enumerate(distances):
            # Iterate through angles - NOTE: the actual angle could be a decimal number, thus the position will be
            # reported in the name
            for a_pos, a in enumerate(angles):
                # Link positional counter to property, distance and angle
                output_dict[pos_counter] = f"{p}{sep}{d_pos}{sep}{a_pos}"

                # Udate the positional counter
                pos_counter = pos_counter + 1

    return output_dict


def haralick_regionprops_channel(
    image: np.ndarray,
    label_image: np.ndarray,
    props: Sequence,
    distances: Sequence,
    angles: Sequence,
    sep: str | None = None,
    regionprops_kwargs: dict | None = None,
    suffix: str | None = None,
) -> pd.DataFrame:
    """Measure region properties from Haralick feature maps and rename columns.

    Treat image as a stack of feature maps on its last axis, ordered by
    measured property, then distance, then angle. Match this order to
    the output of
    [glcm_feature_map_ch][acid.feature_extraction.measure_haralick.glcm_feature_map_ch].
    Use a two-dimensional label_image with the same spatial shape.

    Use this function as a building block for multi-channel images:
    measure each channel independently, then merge the results. See
    [measure_haralick_features][acid.feature_extraction.measure_haralick.measure_haralick_features]
    for details.

    Parameters
    ----------
    image : numpy.ndarray
        Supply a three-dimensional array of shape (Y, X, F), with
        Haralick feature maps on the final axis. The function measures
        these maps; it does not calculate a GLCM or require integer
        intensity values.
    label_image : numpy.ndarray
        Supply a two-dimensional label image of shape (Y, X). Use 0
        for background and positive integers for regions to measure.
    props : sequence of str
        List property names in feature-map order. Match their count
        with distances and angles to the size of the final image axis.
    distances : sequence
        List distances in feature-map order. Use positions rather than
        values when constructing column names.
    angles : sequence
        List angles in feature-map order. Use positions rather than
        values when constructing column names.
    sep : str or None, optional
        Separate measurement, property, distance position, and angle
        position in renamed columns. Default: "_". Use a value that
        differs from the regionprops separator.
    regionprops_kwargs : dict or None, optional
        Pass options to skimage.measure.regionprops_table. If None,
        use properties ['label', 'intensity_mean', 'intensity_max',
        'intensity_min', 'intensity_std'] and separator "-". If a
        supplied mapping omits separator, insert "-"; a supplied
        mapping does not inherit the default properties.
    suffix : str or None, optional
        Append a suffix to renamed measurement columns using the
        regionprops separator. Use it, for example, to add the channel
        index when measuring multi-channel images. Leave columns
        without a regionprops separator, including label, unchanged.

    Returns
    -------
    haralick_measurement : pandas.DataFrame
        Return one row per labeled region, with region properties
        measured on each feature map. Rename indexed measurement
        columns to include property and positional distance and angle
        names, followed by suffix when supplied.

    Raises
    ------
    AssertionError
        Occurs if sep equals the regionprops separator.
    ValueError
        Occurs if regionprops_table rejects image or label_image, or
        if a column suffix expected to be a feature index is not an
        integer.
    KeyError
        Occurs if an indexed column has no corresponding entry in the
        property-distance-angle map.

    Notes
    -----
    Keep the regionprops separator distinct from sep so indexed
    columns can be split before renaming. Treat columns without the
    regionprops separator as non-indexed and leave them unchanged.
    Avoid "_" as the regionprops separator when property names contain
    underscores; the function prints a warning because splitting can
    truncate those property names.

    Examples
    --------
    >>> import numpy as np
    >>> from acid.feature_extraction.measure_haralick import (
    ...     haralick_regionprops_channel,
    ... )
    >>> feature_maps = np.array([[[1.0], [2.0]], [[3.0], [4.0]]])
    >>> labels = np.ones((2, 2), dtype=np.uint8)
    >>> table = haralick_regionprops_channel(
    ...     feature_maps, labels, props=["contrast"], distances=[1],
    ...     angles=[0], suffix="0",
    ... )
    >>> table[["label", "intensity_mean_contrast_0_0-0"]].to_dict("records")
    [{'label': 1, 'intensity_mean_contrast_0_0-0': 2.5}]
    """
    # use defaults
    if sep is None:
        sep = "_"

    if regionprops_kwargs is None:
        regionprops_kwargs = {
            "properties": [
                "label",
                "intensity_mean",
                "intensity_max",
                "intensity_min",
                "intensity_std",
            ],
            "separator": "-",
        }

    # ensure that 'separator' is in regionprops_kwargs and that it is different than sep
    # NOTE: by default regionprops_kwargs separator is set to '-'
    # NOTE: print a warning if regionprops separator is set to '_', as this can lead to wrong column names
    if "separator" not in regionprops_kwargs:
        assert sep != "-", (
            "using '-' as sep can only be done together with passing a 'separator' different than '-' to regionprops_kwargs"
        )
        regionprops_kwargs = (
            regionprops_kwargs.copy()
        )  # to avoid modifying the input dictionary
        regionprops_kwargs["separator"] = "-"
    else:
        assert regionprops_kwargs["separator"] != sep, (
            "sep and regionprops's separator must be different"
        )
        if regionprops_kwargs["separator"] == "_":
            print(
                "WARNING: using '_' as regionprops separator can lead to wrong column names"
            )

    # measure intensities of hessian eigenvalues
    haralick_measurement_i = pd.DataFrame(
        regionprops_table(label_image, intensity_image=image, **regionprops_kwargs)
    )

    # get a dictionary mapping the haralick feature maps to their position on the channel axis
    haralick_prop_ch_map_dict = haralick_prop_ch_map(
        props=props, distances=distances, angles=angles, sep=sep
    )

    # initialize a column mapper
    column_mapper = {}

    # iterate through haralick_measurement columns
    for c in haralick_measurement_i.columns:
        # split column name to separate the regionprops measurement and the glcm feature map index
        c_split = c.split(sep=regionprops_kwargs["separator"])

        # don't modify the column name if no glcm feature map index position is present
        # these are non-intensity measurements as 'area', 'perimenter' etc... in addition, they are the 'label' column and the centroid
        if len(c_split) == 1:
            new_c = c

        else:
            # get the new column name by mapping the glcm feature map index to the corresponding property, distance and angle

            # add suffix if provided
            if suffix != None:
                new_c = f"{c_split[0]}{sep}{haralick_prop_ch_map_dict[int(c_split[-1])]}{regionprops_kwargs['separator']}{suffix}"
            else:
                new_c = (
                    f"{c_split[0]}{sep}{haralick_prop_ch_map_dict[int(c_split[-1])]}"
                )

        column_mapper[c] = new_c

    # rename columns of haralick_measurement_i
    haralick_measurement = haralick_measurement_i.rename(
        column_mapper, axis=1, copy=True
    )

    return haralick_measurement


def measure_haralick_features(
    image: np.ndarray,
    label_image: np.ndarray,
    props: str | Sequence | None = None,
    distances: float | tuple | list | Sequence | None = None,
    angles: float | tuple | list | Sequence | None = None,
    channel_axis: int | None = -1,
    window_shape: int | tuple = 11,
    regionprops_kwargs: dict | None = None,
    erosion_kwargs: dict | None = None,
    merge_kwargs: dict | None = None,
    glcm_regionprops_kwargs: dict | None = None,
    glcm_daskbag_kwargs: dict | None = None,
    glcm_graycomtx_kwargs: dict | None = None,
    glcm_pad_kwargs: dict | None = None,
    glcm_windows_kwargs: dict | None = None,
    glcm_zeros_kwargs: dict | None = None,
    glcm_concat_kwargs: dict | None = None,
    erosion_warning: bool = True,
    sep: str | None = None,
) -> pd.DataFrame:
    """Measure Haralick region properties for labeled objects.

    Compute GLCM feature maps for each label object and image channel
    with [parallel_glcm_feature_map][acid.feature_extraction.measure_haralick.parallel_glcm_feature_map].
    Erode the label image to reduce border effects, measure region
    properties on each channel's feature maps within the eroded labels,
    and merge per-channel tables on label. Use Dask through the feature
    map computation.

    Treat a 2D image as single-channel by passing channel_axis=None.
    Treat a 3D image as two spatial dimensions and one channel axis.
    Require label_image to match the spatial shape of image. Do not
    use a time axis as channel_axis.

    Parameters
    ----------
    image : numpy.ndarray
        Supply a 2D grayscale or 3D multi-channel input image. When
        'levels' is supplied in glcm_graycomtx_kwargs, supply
        nonnegative integer values below 'levels'.
    label_image : numpy.ndarray
        Supply a 2D label image with 0 for background and positive
        integers for objects. Match its shape to the spatial image
        dimensions.
    props : sequence of str
        List Haralick properties to measure. Pass a nonempty sequence,
        such as ['contrast']. The signature's None default fails
        downstream, and a plain string gives an incorrect feature
        axis size.
    distances : sequence of int or float
        List pixel distances for GLCM measurement, such as [1].
        Pass a nonempty sequence; the signature's None and scalar
        alternatives fail during feature-map allocation.
    angles : sequence of int or float
        List angles in radians for GLCM measurement, such as [0].
        Pass a nonempty sequence; the signature's None and scalar
        alternatives fail during feature-map allocation.
    channel_axis : int or None, optional
        Identify the channel axis in a 3D image. Pass None for a 2D
        image. Default: -1.
    window_shape : int or tuple, optional
        Set the patch size used for each GLCM. Default: 11.
    regionprops_kwargs : dict or None, optional
        Pass options to haralick_regionprops_channel and then
        skimage.measure.regionprops_table. If None, use properties
        ['label', 'intensity_mean', 'intensity_max', 'intensity_min',
        'intensity_std'] and separator '-'. If supplied, include
        'properties' and 'label' in that list. Use a regionprops
        separator different from sep.
    erosion_kwargs : dict or None, optional
        Pass options to skimage.morphology.erosion for the whole
        integer label image. Default: {'footprint': disk(9)}.
    merge_kwargs : dict or None, optional
        Pass additional options to pandas.DataFrame.merge when
        combining per-channel tables. Default: {}.
    glcm_regionprops_kwargs : dict or None, optional
        Pass regionprops options to parallel_glcm_feature_map.
        Default: None.
    glcm_daskbag_kwargs : dict or None, optional
        Pass Dask bag options to parallel_glcm_feature_map.
        Default: None, which gives {'npartitions': 8} downstream.
        See parallel_glcm_feature_map for partition-sizing guidance.
    glcm_graycomtx_kwargs : dict or None, optional
        Pass graycomatrix options to parallel_glcm_feature_map. If
        None, each object bounding box is quantized to 8 intensity
        levels (0-7), and symmetric and normed default to True.
        Supplying 'levels' skips quantization. Pass distances and
        angles through their dedicated arguments.
    glcm_pad_kwargs : dict or None, optional
        Pass np.pad options to parallel_glcm_feature_map. Default:
        None, which uses reflect padding downstream. Unless pad_width
        is supplied, pad each spatial dimension by half its window
        size on both sides.
    glcm_windows_kwargs : dict or None, optional
        Pass view_as_windows options to parallel_glcm_feature_map.
        Default: None.
    glcm_zeros_kwargs : dict
        Pass np.zeros options to parallel_glcm_feature_map, such as
        {'dtype': float}. The signature's None default fails during
        feature-map allocation.
    glcm_concat_kwargs : dict or None, optional
        Pass np.concatenate options to parallel_glcm_feature_map for
        combining properties at each pixel. Default: None. Reserve
        'axis' for the downstream function.
    erosion_warning : bool, optional
        Print a warning if erosion changes the count of unique label
        values. Default: True.
    sep : str or None, optional
        Separate the region property, Haralick property, distance
        index, and angle index in column names. Default: '_'.

    Returns
    -------
    haralick_measurements : pandas.DataFrame
        Return one row for each label retained after erosion. Include
        'label' and region-property measurements on each feature map.
        Use no channel suffix for a single channel; add a suffix for
        each retained channel when multiple channels are present.
        With more than two channels, the current merge retains only
        channel 0 and the final channel.

    Raises
    ------
    AssertionError
        Occurs if channel_axis is neither an integer nor None, a
        supplied regionprops_kwargs lacks 'properties' or 'label',
        or a downstream function rejects a separator or reserved
        argument.
    TypeError
        Occurs if props, distances, or angles is None; if distances or
        angles is scalar; or if glcm_zeros_kwargs is None.
    ValueError
        Occurs if a GLCM input, property, image shape, or regionprops
        argument is rejected by a downstream function.

    Notes
    -----
    Build indexed measurement names as
    {region_property}{sep}{haralick_property}{sep}{distance_index}
    {sep}{angle_index}. Append the regionprops separator and channel
    index only when multiple channels are present. For example,
    intensity_mean_contrast_0_0-1 names the intensity mean of the
    contrast map for the first distance and angle on channel 1.
    Use positional distance and angle indices rather than their
    values. For default regionprops settings, produce one label
    column and four intensity measurements per retained channel and
    feature map.

    Leave background pixels at zero in the intermediate feature map;
    compute feature maps only inside the original label objects before
    erosion.

    Rescale each individual object bounding box, and each channel
    independently, to 8 levels when 'levels' is absent from
    glcm_graycomtx_kwargs. Set 'levels' to skip rescaling; for a
    uint8 image with values 0-255, use 'levels'=256 to retain the
    original values. See
    [glcm_feature_map_ch][acid.feature_extraction.measure_haralick.glcm_feature_map_ch]
    for details. Build GLCMs with
    [skimage.feature.graycomatrix](https://scikit-image.org/docs/0.25.x/api/skimage.feature.html#skimage.feature.graycomatrix)
    and measure properties with
    [ACID graycoprops][acid.feature_extraction.graycoprops_compiled.graycoprops].
    See [skimage.feature.graycoprops](https://scikit-image.org/docs/0.25.x/api/skimage.feature.html#skimage.feature.graycoprops)
    for property definitions.
    See the [GLCM texture example](https://scikit-image.org/docs/0.25.x/auto_examples/features_detection/plot_glcm.html)
    for an illustration.

    Erode the whole integer label array rather than each object mask
    separately. Allow neighboring higher labels to change to lower
    labels under grayscale erosion. Omit objects that disappear after
    erosion from the returned table. Compare counts of unique label
    values for erosion_warning; this check does not verify each label
    identity. Return an empty table with expected columns if no label
    objects are present and required arguments are supplied.

    Retain only channel 0 and the final channel when more than two
    channels are supplied, because each loop iteration merges its
    channel with channel 0 and replaces the previous table. Avoid
    requesting non-intensity region properties in multi-channel calls:
    the function duplicates them across retained channels, and the
    merge can add pandas suffixes to those columns. Measure those
    properties separately if needed.

    Examples
    --------
    >>> import dask
    >>> import numpy as np
    >>> from acid.feature_extraction.measure_haralick import (
    ...     measure_haralick_features,
    ... )
    >>> image = np.array([[0, 1, 0], [0, 1, 0], [0, 1, 0]], dtype=np.uint8)
    >>> labels = np.ones((3, 3), dtype=np.uint8)
    >>> with dask.config.set(scheduler="synchronous"):
    ...     table = measure_haralick_features(
    ...         image, labels, props=["contrast"], distances=[1], angles=[0],
    ...         channel_axis=None, window_shape=3,
    ...         erosion_kwargs={"footprint": np.ones((1, 1), dtype=bool)},
    ...         glcm_graycomtx_kwargs={"levels": 2, "symmetric": True,
    ...                                "normed": True},
    ...         glcm_zeros_kwargs={"dtype": float},
    ...         glcm_daskbag_kwargs={"npartitions": 1},
    ...         erosion_warning=False,
    ...     )
    >>> table.shape
    (1, 5)
    >>> "intensity_mean_contrast_0_0" in table.columns
    True
    """
    # Copy image and label
    original_image = image.copy()
    original_label_image = label_image.copy()

    # move channel axis to the last position, if present, and change channel_axis accordingly
    if isinstance(channel_axis, int):
        original_image = np.moveaxis(original_image, channel_axis, -1)
        ch_axis = -1
    else:
        ch_axis = channel_axis  # None

    if erosion_kwargs is None:
        erosion_kwargs = {"footprint": disk(9)}

    if merge_kwargs is None:
        merge_kwargs = {}

    # # Rescale image in a 8 steps intensity level, if nothing is indicated in graycomtx_kwargs
    # # NOTE: this is the default behaviour of CellProfiler
    # # NOTE: this rescaling is done per each channel individually if channel_axis is not None!!!
    # if 'levels' not in glcm_graycomtx_kwargs:

    #     # print a warning
    #     print("Default: Rescaling image to 8 intensity levels - indicate levels in glcm_graycomtx_kwargs to avoid this")

    #     # unstack channels and rescale them individually if a channel axis is present
    #     if isinstance(channel_axis, int):

    #         # unstack channels
    #         unstacked_channels = [original_image[..., ch] for ch in range(original_image.shape[-1])] # the channel axis is now in the last position

    #         # rescale each channel individually
    #         rescaled_channels = [rescale_intensity(unstacked_channels[ch], out_range=(0,7)).astype(np.uint8) for ch in range(original_image.shape[-1])]

    #         # restack channels
    #         original_image = np.stack(rescaled_channels, axis=-1)

    #     # else, rescale the single channel image
    #     else:
    #         original_image = rescale_intensity(original_image, out_range=(0,7)).astype(np.uint8)

    #     glcm_graycomtx_kwargs = glcm_graycomtx_kwargs.copy()  # to avoid modifying the input dictionary
    #     # set the levels parameter in glcm_graycomtx_kwargs
    #     glcm_graycomtx_kwargs['levels']=8

    assert isinstance(channel_axis, int) or channel_axis == None, (
        "channel_axis must be either int or None"
    )

    # ensure that regionprops_kwargs contains 'properties' and 'label'
    if regionprops_kwargs is not None:
        assert "properties" in regionprops_kwargs, (
            "properties must be in regionprops_kwargs"
        )
        assert "label" in regionprops_kwargs["properties"], (
            "label must be in regionprops_kwargs['properties']"
        )

    # calculate haralick feature maps
    # NOTE: the output haralick_feature_map has the same shape of original_image, plus 2 extra dimensions
    # in the second last position there is the channel axis (if no channel_axis is present in original_image,
    # this dimenstion is of size 1) and in the last position there is the haralick feature maps axis
    haralick_feature_map = parallel_glcm_feature_map(
        image=original_image,
        label_image=original_label_image,
        props=props,
        distances=distances,
        angles=angles,
        channel_axis=ch_axis,
        window_shape=window_shape,
        regionprops_kwargs=glcm_regionprops_kwargs,
        daskbag_kwargs=glcm_daskbag_kwargs,
        graycomtx_kwargs=glcm_graycomtx_kwargs,
        pad_kwargs=glcm_pad_kwargs,
        windows_kwargs=glcm_windows_kwargs,
        zeros_kwargs=glcm_zeros_kwargs,
        glcm_concat_kwargs=glcm_concat_kwargs,
    )

    # erode labels
    eroded_label_image = erosion(original_label_image, **erosion_kwargs)

    # check for cell loss due to erosion if erosion_warning is set to True
    if erosion_warning:
        # get the number of labelled objects before erosion
        labels_before = np.unique(original_label_image)

        # get the number of labelled objects after erosion
        labels_after = np.unique(eroded_label_image)

        # print a warning message if the number of labels before and after erosion don't correspond
        if labels_before.shape != labels_after.shape:
            print(
                f"WARNING: possible loss of labelled object due to erosion. Number of objects before erosion: {labels_before[0] - 1}. Number of objects after erosion: {labels_after[0] - 1}"
            )

    # Get the feature maps for the first channel - NOTE: channels are expected in the second last axis, also,
    # feature maps are expected in the last position - this is the output of parallel_glcm_feature_map
    first_channel_feature_map = haralick_feature_map[..., 0, :]

    # if only one channel is present, calculate haralick measurements only on it
    if haralick_feature_map.shape[-2] == 1:
        # Calculate region properties on eroded labels, return them as a table with appropriate names
        # NOTE: no channel suffix is added to the column names since there is only one channel
        haralick_measurements = haralick_regionprops_channel(
            image=first_channel_feature_map,
            label_image=eroded_label_image,
            props=props,
            distances=distances,
            angles=angles,
            sep=sep,
            regionprops_kwargs=regionprops_kwargs,
        )

    else:
        # Calculate regionproperties on eroded labels, return them as a table with appropriate names
        # NOTE: a channel suffix is added to the column names
        ch0_haralick_measurements = haralick_regionprops_channel(
            image=first_channel_feature_map,
            label_image=eroded_label_image,
            props=props,
            distances=distances,
            angles=angles,
            sep=sep,
            regionprops_kwargs=regionprops_kwargs,
            suffix="0",
        )

        # Initialize a list to collect measurements
        results = []

        # Iterate through channels in the haralick feature map - NOTE: channels are expected in the second last axis,
        # this is the output of parallel_glcm_feature_map
        for ch in range(haralick_feature_map.shape[-2])[1:]:
            # Get the feature maps for the channel - NOTE: channels are expected in the second last axis, also, feature maps are
            # expected in the last position - this is the output of parallel_glcm_feature_map
            channel_feature_map = haralick_feature_map[..., ch, :]

            # Calculate regionproperties on eroded labels, return them as a table with appropriate names
            ch_haralick_measurements = haralick_regionprops_channel(
                image=channel_feature_map,
                label_image=eroded_label_image,
                props=props,
                distances=distances,
                angles=angles,
                sep=sep,
                regionprops_kwargs=regionprops_kwargs,
                suffix=str(ch),
            )

            # Collect measurements in collection list
            haralick_measurements = ch0_haralick_measurements.merge(
                ch_haralick_measurements, on="label", how="left", **merge_kwargs
            )

    return haralick_measurements
