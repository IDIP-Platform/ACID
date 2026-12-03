"""Measure multiscale Hessian eigenvalues within labeled image objects.

Use `MeasureHessianMatrix` to compute per-object statistics from Hessian
eigenvalue images. The module also contains the deprecated
`MeasureHessianMatrix.default_sigma_num` scale-count helper.
"""

import math
import warnings
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from skimage.feature import multiscale_basic_features
from skimage.measure import regionprops_table
from skimage.morphology import disk, erosion


class MeasureHessianMatrix:
    """Measure Hessian eigenvalue statistics for labeled image objects.

    Store `image` by reference at construction. Call
    `measure_obj_hessian_matrix_eigenval` with a label image to summarize
    Hessian eigenvalues within labeled objects.

    Parameters
    ----------
    image : numpy.ndarray
        Image to measure. Store the original array without copying or
        validating its shape or axes.

    Attributes
    ----------
    image : numpy.ndarray
        Array supplied as `image` at construction.

    Notes
    -----
    At each pixel, Hessian eigenvalues describe the curvature of the
    Gaussian-smoothed image along principal directions. In two dimensions,
    larger absolute values indicate stronger curvature. At a stationary
    point, two negative eigenvalues indicate a local intensity maximum,
    two positive eigenvalues indicate a minimum, and opposite signs indicate
    a saddle. One dominant magnitude indicates stronger curvature along one
    principal direction; similar magnitudes with the same sign can indicate
    blob-like curvature. The measurements summarize these values over
    labeled objects; they do not return the per-pixel eigenvalue images.

    Feature computation converts each channel to `float32`. Integer
    images are scaled according to their dtype, while floating-point image
    values retain their scale. Consequently, casting an integer image to a
    floating-point dtype without rescaling can change the measurements.

    The constructor does not interpret image axes. For multichannel images,
    supply the channel axis through `axis` when calling
    `measure_obj_hessian_matrix_eigenval`. The class does not detect time axes.

    Examples
    --------
    Measure a labeled bright square after eroding its boundary:

    >>> import numpy as np
    >>> from acid.feature_extraction.measure_hessian_matrix import (
    ...     MeasureHessianMatrix,
    ... )
    >>> image = np.zeros((7, 7), dtype=float)
    >>> image[2:5, 2:5] = 1.0
    >>> label_image = np.zeros((7, 7), dtype=np.uint8)
    >>> label_image[2:5, 2:5] = 1
    >>> measurer = MeasureHessianMatrix(image)
    >>> h_eigen_measurement = measurer.measure_obj_hessian_matrix_eigenval(
    ...     label_image,
    ...     num_sigma=1,
    ...     erosion_kwargs={"footprint": np.ones((3, 3), dtype=bool)},
    ...     mbf_kwargs={"workers": 1},
    ... )
    >>> h_eigen_measurement["label"].tolist()
    [1]
    >>> h_eigen_measurement.filter(like="intensity_mean").columns.tolist()
    ['hessian_eigv_1_intensity_mean', 'hessian_eigv_2_intensity_mean']
    """

    def __init__(self, image: NDArray[np.generic]) -> None:
        """Store `image` by reference without copying or validation."""
        self.image = image

    @staticmethod
    def default_sigma_num(x: float, y: float, factor: float) -> float:
        """Estimate a feature count from two scale bounds and a multiplier.

        !!! warning "Deprecated"
            This helper can give a different count from the computed
            features and emits `DeprecationWarning` when called.
            `measure_obj_hessian_matrix_eigenval` does not use this estimate;
            when `num_sigma` is `None`, it derives the number of scales from
            its computed feature array.

        Calculate `1 + floor(log2(y / x))` and multiply it by `factor`.
        Return only `factor` when `y <= 2 * x`. The logarithm is evaluated
        before this condition is checked.

        Parameters
        ----------
        x : float
            First scale bound. Must be nonzero and give a positive `y / x`.
        y : float
            Second scale bound.
        factor : float
            Multiplier applied to the estimated number of scales.

        Returns
        -------
        scaled_sigma_count : float
            Return `factor` when `y <= 2 * x`; otherwise, return
            `factor * (1 + floor(log2(y / x)))`.

        Raises
        ------
        ZeroDivisionError
            Raise if `x` is zero.
        ValueError
            Raise if `y / x` is not positive.
        OverflowError
            Raise if the logarithm of `y / x` is infinite.

        Notes
        -----
        In the original use, `x` and `y` represent `sigma_min` and
        `sigma_max`, and `factor` is the number of spatial dimensions for
        one image channel. This estimate does not inspect an image.

        Examples
        --------
        >>> import warnings
        >>> from acid.feature_extraction.measure_hessian_matrix import (
        ...     MeasureHessianMatrix,
        ... )
        >>> with warnings.catch_warnings(record=True) as caught:
        ...     warnings.simplefilter("always", DeprecationWarning)
        ...     scaled_sigma_count = MeasureHessianMatrix.default_sigma_num(
        ...         1.0, 4.0, 2.0
        ...     )
        >>> scaled_sigma_count
        6.0
        >>> caught[0].category is DeprecationWarning
        True
        """
        warnings.warn(
            "MeasureHessianMatrix.default_sigma_num is deprecated; "
            "its estimate may differ from the actual feature count.",
            DeprecationWarning,
            stacklevel=2,
        )
        val = 1 + math.floor(math.log2(y / x))
        if y <= 2 * x:
            return 1 * factor
        return val * factor

    def measure_obj_hessian_matrix_eigenval(
        self,
        label_image: NDArray[np.integer[Any]],
        sigma_min: float = 1,
        sigma_max: float = 1,
        num_sigma: int | None = None,
        axis: int | None = None,
        mbf_kwargs: dict[str, Any] | None = None,
        erosion_kwargs: dict[str, Any] | None = None,
        regionprops_kwargs: dict[str, Any] | None = None,
        erosion_warning: bool = True,
        h_eigenval_position: int = -1,
        sep: str | None = None,
    ) -> pd.DataFrame:
        """Measure Hessian eigenvalue statistics for labeled objects.

        Compute Hessian eigenvalue images from `self.image` at the requested
        scales. Erode `label_image`, then measure each eigenvalue image within
        the remaining labeled objects.

        Parameters
        ----------
        label_image : numpy.ndarray
            Two- or three-dimensional integer labels with `0` for background
            and positive values for objects. Its shape must match the spatial
            shape of `self.image`, excluding the channel axis when `axis` is
            set.
        sigma_min : float, optional
            Smallest Gaussian standard deviation, in pixels along each
            spatial axis. Defaults to `1`.
        sigma_max : float, optional
            Largest Gaussian standard deviation, in pixels along each
            spatial axis. Defaults to `1`.
        num_sigma : int or None, optional
            Number of geometrically spaced scales between `sigma_min` and
            `sigma_max`. With `None`, use
            `int(log2(sigma_max) - log2(sigma_min) + 1)` scales. Two or more
            scales include both bounds; one scale uses only `sigma_min`.
            Defaults to `None`.
        axis : int or None, optional
            Channel axis in `self.image`. With `None`, treat every axis as
            spatial. Defaults to `None`.
        mbf_kwargs : dict or None, optional
            Extra settings for computing Hessian features. For example,
            `{"workers": 1}` requests one worker. With `None` or `{}`, use
            the feature computation defaults. Do not include `image`,
            `sigma_min`, `sigma_max`, `num_sigma`, `channel_axis`, `intensity`,
            `edges`, or `texture` in this mapping; the method sets them.
        erosion_kwargs : dict or None, optional
            Settings for eroding `label_image`. With `None`, use
            `{"footprint": disk(9)}`. For 3D images, supply a footprint
            with matching spatial dimensions or pass `{}` to use the erosion
            function's default footprint.
        regionprops_kwargs : dict or None, optional
            Settings for per-object measurements. With `None`, measure
            `label`, `intensity_mean`, `intensity_max`, `intensity_min`, and
            `intensity_std`, and use `"-"` to separate property names from
            feature indices. If this mapping has no `separator`, insert
            `"-"`. An explicit mapping replaces these defaults; it is not
            merged with them. Supply `properties` explicitly when choosing
            measurements, and use `extra_properties` for additional ones.
            Passing `{}` uses the `regionprops_table` defaults, including
            bounding-box columns that this method may misname or reject
            during column renaming. See Notes.
        erosion_warning : bool, optional
            Print a warning when erosion changes the number of distinct
            label values. Defaults to `True`.
        h_eigenval_position : int, optional
            Position of the Hessian feature axis. Only `-1` is accepted.
            Defaults to `-1`.
        sep : str or None, optional
            Separator between parts of generated Hessian column names. With
            `None`, use `"_"`. It must differ from
            `regionprops_kwargs["separator"]`.

        Returns
        -------
        h_eigen_measurement : pandas.DataFrame
            One row per label retained after erosion. By default, columns
            contain `label` and the mean, maximum, minimum, and standard
            deviation for each Hessian eigenvalue image. Eigenvalue numbers
            start at `1` and follow descending algebraic value at each pixel,
            rather than absolute magnitude or a fixed spatial direction.
            When multiple scales are computed, append a
            zero-based scale index instead of a potentially fractional sigma
            value. When multiple channels are present, append a zero-based
            channel index after `regionprops_kwargs["separator"]` (default
            `"-"`). For example,
            `hessian_eigv_1_intensity_mean_0-1` identifies the mean of the
            first eigenvalue at the first scale in the second channel when
            both separators have their default values. Columns without a
            feature index keep their original names.

        Raises
        ------
        AssertionError
            `mbf_kwargs` contains a setting controlled by this method;
            `h_eigenval_position` is not `-1`; the two separators match; or
            the feature count is inconsistent.
        KeyError
            An indexed measurement column does not match a computed Hessian
            feature.
        OverflowError
            An invalid scale produces an infinite scale count, for example
            `sigma_min=0` when `num_sigma` is `None`.
        RuntimeError
            The erosion footprint has dimensions incompatible with
            `label_image`.
        TypeError
            A mapping contains an unsupported keyword argument, or
            `regionprops_table` receives labels with dimensions other than
            two or three.
        ValueError
            An axis, image shape, or scale is invalid.

        Notes
        -----
        Only Hessian eigenvalue images are measured. Gaussian smoothing at
        the selected scales precedes the Hessian calculation; small scales
        can retain more image noise. After computing all scales, the method
        applies grayscale erosion once to the entire integer `label_image`
        before aggregation. This is intended to reduce boundary influence,
        especially at small scales. Lower-valued neighboring labels can
        replace higher-valued labels. The default `disk(9)` footprint is
        two-dimensional and can remove small objects.

        `erosion_warning` compares the number of unique label values before
        and after erosion; it does not compare the label identities.
        The displayed object counts use the smallest label minus one,
        rather than a label count. An `out` buffer in `erosion_kwargs` can
        modify an array it aliases. If it aliases `label_image`, both label
        counts are taken from the modified image, so the warning check can
        miss object loss.

        The method treats `axis` as a channel axis and does not detect time
        axes. Setting `regionprops_kwargs["separator"]` to `"_"` with the
        default `sep="_"` raises `AssertionError`. With a different `sep`,
        it prints a warning because splitting property names at `"_"` may
        misname columns. Indexed columns from multidimensional properties,
        such as `bbox`, may also be misnamed or raise `KeyError`.

        Examples
        --------
        Measure two labeled objects in two channels at two scales. The
        intensity column names end with zero-based scale and channel indices:

        >>> import numpy as np
        >>> from acid.feature_extraction.measure_hessian_matrix import (
        ...     MeasureHessianMatrix,
        ... )
        >>> base = np.arange(81, dtype=float).reshape(9, 9)
        >>> image = np.stack((base, base.T), axis=-1)
        >>> label_image = np.zeros((9, 9), dtype=np.uint8)
        >>> label_image[1:4, 1:4] = 1
        >>> label_image[5:8, 5:8] = 2
        >>> measurer = MeasureHessianMatrix(image)
        >>> h_eigen_measurement = measurer.measure_obj_hessian_matrix_eigenval(
        ...     label_image,
        ...     sigma_min=1,
        ...     sigma_max=2,
        ...     num_sigma=2,
        ...     axis=-1,
        ...     erosion_kwargs={"footprint": np.ones((3, 3), dtype=bool)},
        ...     mbf_kwargs={"workers": 1},
        ... )
        >>> h_eigen_measurement.shape
        (2, 33)
        >>> h_eigen_measurement["label"].tolist()
        [1, 2]
        >>> mean_columns = h_eigen_measurement.filter(like="intensity_mean").columns
        >>> len(mean_columns)
        8
        >>> mean_columns[0], mean_columns[-1]
        ('hessian_eigv_1_intensity_mean_0-0', 'hessian_eigv_2_intensity_mean_1-1')
        """
        # use defaults
        if mbf_kwargs is None:
            mbf_kwargs = {}

        if erosion_kwargs is None:
            erosion_kwargs = {"footprint": disk(9)}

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

        if sep is None:
            sep = "_"

        assert "image" not in mbf_kwargs, (
            "image can't be passed to mbf_kwargs, as the image input to __init__ is used for processing"
        )
        assert "sigma_min" not in mbf_kwargs, (
            "sigma_min can't be passed to mbf_kwargs, use sigma_min argument instead"
        )
        assert "sigma_max" not in mbf_kwargs, (
            "sigma_max can't be passed to mbf_kwargs, use sigma_max argument instead"
        )
        assert "num_sigma" not in mbf_kwargs, (
            "num_sigma can't be passed to mbf_kwargs, use num_sigma argument instead"
        )
        assert "channel_axis" not in mbf_kwargs, (
            "channel_axis can't be passed to mbf_kwargs, use axis argument instead"
        )
        assert "intensity" not in mbf_kwargs, (
            "intensity can't be passed to mbf_kwargs as it is set to be False. Hessian eigenvalues can't be properly extracted if True"
        )
        assert "edges" not in mbf_kwargs, (
            "edges can't be passed to mbf_kwargs as it is set to be False. Hessian eigenvalues can't be properly extracted if True"
        )
        assert "texture" not in mbf_kwargs, (
            "texture can't be passed to mbf_kwargs as it is set to be True. Hessian eigenvalues can't be extracted otherwise"
        )
        assert h_eigenval_position == -1, (
            "for the best it could be checked, the eigenvalues of hessian matrix are added in the last dimension by skimage.feature.multiscale_basic_features"
        )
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

        # if axis is provided
        if axis != None:
            # move channel axis in the last position, if it is provided
            img = np.moveaxis(self.image, axis, -1)

            # set ax to -1 (will be passed to multiscale_basic_feature's channel axis)
            ax = -1

            # get number of channels
            ch_number = img.shape[-1]

            # get the number of eigenvalues
            eigenv_number = len(img.shape) - 1

        else:
            # set img to be a copy of the input image (will be passed to multiscale_basic_feature's image)
            img = self.image.copy()

            # set ax to None (will be passed to multiscale_basic_feature's channel axis)
            ax = None

            # set the number of channels as 1
            ch_number = 1

            # get the number of eigenvalues
            eigenv_number = len(img.shape)

        # calculate hessian eigenvalues
        h_eigenvals_i = multiscale_basic_features(
            img,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            num_sigma=num_sigma,
            channel_axis=ax,
            intensity=False,
            edges=False,
            texture=True,
            **mbf_kwargs,
        )

        # calculate the number of sigmas which have been computed
        if num_sigma != None:
            computed_sigma = num_sigma

            # assertion statement: the number of sigma, times number of channels times number of eigenvalue should match
            # the hessian eigenvalues calculated by skimage.feature.multiscale_basic_features
            tot_number = computed_sigma * ch_number * eigenv_number
            assert tot_number == h_eigenvals_i.shape[h_eigenval_position]

        else:
            computed_sigma = int(
                (h_eigenvals_i.shape[h_eigenval_position] / eigenv_number) / ch_number
            )

            # assertion statement: the number of sigma, times number of channels times number of eigenvalue should match
            # the hessian eigenvalues calculated by skimage.feature.multiscale_basic_features
            assert h_eigenvals_i.shape[h_eigenval_position] % eigenv_number == 0
            assert (
                h_eigenvals_i.shape[h_eigenval_position] / eigenv_number
            ) % ch_number == 0

        # form a dictionary mapping the calculated hessian eigenvalues to the corresponding eigenvalue order,
        # (potential) sigma and (potential) channel
        mapper = {}
        i = 0
        for ch in range(ch_number):
            for si_gma in range(computed_sigma):
                for eigv in range(eigenv_number):
                    mapper[str(i)] = (eigv + 1, si_gma, ch)
                    i = i + 1

        # erode labels
        eroded_label_image = erosion(label_image, **erosion_kwargs)

        # check for cell loss due to erosion if erosion_warning is set to True
        if erosion_warning:
            # get the number of labelled objects before erosion
            labels_before = np.unique(label_image)

            # get the number of labelled objects after erosion
            labels_after = np.unique(eroded_label_image)

            # print a warning message if the number of labels before and after erosion don't correspond
            if labels_before.shape != labels_after.shape:
                print(
                    f"WARNING: possible loss of labelled object due to erosion. Number of objects before erosion: {labels_before[0] - 1}. Number of objects after erosion: {labels_after[0] - 1}"
                )

        # ensure eigenvalues are in the last position of h_eigenvals
        h_eigenvals = np.moveaxis(h_eigenvals_i, h_eigenval_position, -1)

        # measure intensities of hessian eigenvalues
        h_eigen_measurement_i = pd.DataFrame(
            regionprops_table(
                eroded_label_image, intensity_image=h_eigenvals, **regionprops_kwargs
            )
        )

        # rename columns
        # initialize a dictionary to be used as a mapper for column renaming
        column_mapper = {}

        # iterate through the columns
        for clm in h_eigen_measurement_i.columns:
            # split column name to separate the regionprops measurement and the h_eigenvals index
            clm_split = clm.split(sep=regionprops_kwargs["separator"])

            # don't modify the column name if no h_eigenvals index position is present
            # these are non-intensity measurements as 'area', 'perimenter' etc... in addition, they are the 'label' column and the centroid
            if len(clm_split) == 1:
                new_clm = clm

            else:
                # get eigenvalue order and sigma info
                clm_eigenv, clm_sigma, clm_ch = mapper[clm_split[-1]]

                # it the input image has no channels
                if ch_number == 1:
                    # if only 1 sigma was calculated
                    if computed_sigma == 1:
                        # only add eigenval order info to the column
                        new_clm = (
                            f"hessian{sep}eigv{sep}{clm_eigenv}{sep}{clm_split[0]}"
                        )

                    # if more than 1 sigma was calculated
                    else:
                        # add eigenval order and sigma info to the column
                        new_clm = f"hessian{sep}eigv{sep}{clm_eigenv}{sep}{clm_split[0]}{sep}{clm_sigma}"

                # if the input channel has more than a channel
                else:
                    # if only 1 sigma was calculated
                    if computed_sigma == 1:
                        # add eigenval order and channel to the column
                        new_clm = f"hessian{sep}eigv{sep}{clm_eigenv}{sep}{clm_split[0]}{regionprops_kwargs['separator']}{clm_ch}"

                    # if more than 1 sigma was calculated
                    else:
                        # add eigenval order, sigma and channel to the column
                        new_clm = f"hessian{sep}eigv{sep}{clm_eigenv}{sep}{clm_split[0]}{sep}{clm_sigma}{regionprops_kwargs['separator']}{clm_ch}"

            # link old and new column names in the column mapper dictionary
            column_mapper[clm] = new_clm

        # rename columns of h_eigen_measurement_i
        h_eigen_measurement = h_eigen_measurement_i.rename(
            column_mapper, axis=1, copy=True
        )

        return h_eigen_measurement
