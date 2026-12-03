"""Measure correlation coefficients between intensity images per label."""

import numpy as np
import pandas as pd

from acid.utils.label_image_utils import permute_values_per_label


def measure_corr_coeff_per_label_single_pair(
    label_image: np.array,
    intensity_image_stack: np.array,
    axis: int = 0,
    n_permutation: int = 0,
    ignore_index: bool = True,
    return_permutations: bool = False,
    method: str | None = None,
    min_periods: int = 1,
    numeric_only: bool = True,
    **kwargs: object,
) -> pd.DataFrame | tuple:
    """Measure correlation coefficients between two intensity images per label.

    If `n_permutation` is set to a value greater than `0`, perform
    permutations of the pixel positions within each label and calculate the
    mean and standard deviation of the correlation coefficients obtained after
    the permutation.

    Parameters
    ----------
    label_image : numpy.ndarray
        Labels for each pixel in the intensity images. The shape must correspond
        to that of the individual images to compare.
    intensity_image_stack : numpy.ndarray
        Stack of intensity images to compare. Must have at least two dimensions.
        Each image must have the same shape. The images to compare are expected
        to be stacked along `axis`. Images can have any number of dimensions.
    axis : int, optional
        Axis along which the intensity images are stacked. Default: `0`.
    n_permutation : int, optional
        Number of permutations to perform for the intensity values per label.
        If `0`, no permutations are performed. Default: `0`.
    ignore_index : bool, optional
        Whether to number permutation columns from `0` when concatenating
        results. The label row index is preserved. Keep `True` when permutations
        are requested: with `False`, retained `MultiIndex` column labels cause
        `pandas.errors.MergeError` during the summary join. Unused when
        `n_permutation=0`. Default: `True`.
    return_permutations : bool, optional
        If `True`, return the individual permutations as a `pandas.DataFrame`
        in addition to the main result. Default: `False`.
    method : str or None, optional
        Method to use for calculating the correlation coefficients. Can be
        `'pearson'`, `'spearman'`, or `'kendall'`. Passed to
        `pandas.DataFrame.corr`. With `None`, use `'spearman'`. Default: `None`.
    min_periods : int, optional
        Minimum number of paired observations required per label. Count only
        pixel positions with finite intensity values in both images. Passed to
        `pandas.DataFrame.corr`. If fewer than `min_periods` remain, return `NaN`.
        Default: `1`.
    numeric_only : bool, optional
        Whether to include only numeric columns in the correlation calculation.
        Passed to `pandas.DataFrame.corr`. Default: `True`.
    **kwargs
        Additional keyword arguments passed to `permute_values_per_label` and
        then to `pandas.DataFrame.sample`, such as `random_state`. Used only
        when `n_permutation > 0`. Sampling uses `frac=1` and `replace=False`;
        do not pass `frac` or `replace`, or a non-`None` `n`.

    Returns
    -------
    correlation_series : pandas.Series
        Returned when `n_permutation` is `0`. Correlation coefficients for each
        label, indexed by label.
    correlation_df : pandas.DataFrame
        Returned when `n_permutation > 0`. Observed correlation coefficients
        for each label and the mean and standard deviation of the correlation
        coefficients obtained after permutation. Rows are labels; columns are:

        - `permuted_mean_{method}_coeff`: mean of the correlation coefficients
          obtained after permutation of pixel positions within each label.
        - `permuted_std_{method}_coeff`: standard deviation of the correlation
          coefficients obtained after permutation of pixel positions within each
          label.
        - `{method}_coeff`: observed correlation coefficient for each label.

        With `return_permutations=True`, return this as the first item of a tuple.
    collection_permutation_df : pandas.DataFrame
        Returned as the second tuple item when `n_permutation > 0` and
        `return_permutations=True`. Correlation coefficients obtained for each
        individual permutation. Each row corresponds to a label. With
        `ignore_index=True`, individual permutation columns are numbered from
        `0` to `n_permutation - 1`. The table also includes
        `permuted_mean_{method}_coeff` and `permuted_std_{method}_coeff`.

    Notes
    -----
    All labels in `label_image` are treated equally, including `0`, irrespective
    of whether a value corresponds to the background.

    For observed correlations, `label_image` and each intensity image are paired
    by their C-order flattened positions. Spatial shape and pixel alignment
    are not validated; a differently shaped `label_image` with the same number
    of elements is accepted. Permutations shuffle intensity values within
    labels after flattening.

    This function calculates correlation coefficients using
    `pandas.DataFrame.corr`. When there is no variation in the data, return `NaN`.

    The standard deviation is calculated after adding the mean column to the
    permutation table. When coefficients are finite or `NaN`, this is equivalent
    to their population standard deviation (`ddof=0`), excluding `NaN` values.
    One finite coefficient gives `0`; an all-`NaN` row gives `NaN`.

    Pass `random_state` through `**kwargs`. Passing an integer repeats the same
    shuffle for each image and permutation under default unweighted sampling.
    To obtain a reproducible sequence of shuffles, pass a seeded
    `numpy.random.Generator`, such as `random_state=np.random.default_rng(42)`.
    Its state advances between sampling calls.

    The function assumes that `intensity_image_stack` has exactly two images
    stacked along `axis`. If more than two images are provided, use only the
    first two for the correlation calculation. If fewer than two images are
    provided, raise an error.

    A label containing only one pixel returns `NaN` for Pearson, Spearman,
    and Kendall correlation, even with `min_periods=1`.

    Examples
    --------
    >>> import numpy as np
    >>> from acid.feature_extraction.measure_intensity_correlation import (
    ...     measure_corr_coeff_per_label_single_pair,
    ... )
    >>> labels = np.ones((2, 2), dtype=int)
    >>> image = np.arange(4, dtype=float).reshape(2, 2)
    >>> images = np.stack((image, image * 2))
    >>> correlation_series = measure_corr_coeff_per_label_single_pair(labels, images)
    >>> correlation_series.round(6).tolist()
    [1.0]
    """
    # set default method
    if method is None:
        method = "spearman"

    assert method not in kwargs, (
        "method can't be passed to kwargs. Use the method argument instead."
    )

    if return_permutations:
        assert n_permutation > 0, (
            "return_permutations can only be True if n_permutation > 0"
        )

    # split the intensity_image_stack along the specified axis
    intensity_image_list = [
        np.squeeze(a, axis=axis)
        for a in np.split(
            intensity_image_stack,
            indices_or_sections=intensity_image_stack.shape[axis],
            axis=axis,
        )
    ]

    # flatten the intensity sub-arrays and the label image
    flat_intensity_0 = intensity_image_list[0].ravel()
    flat_intensity_1 = intensity_image_list[1].ravel()
    flat_labels = label_image.ravel()

    # Create a DataFrame to hold the values
    df = pd.DataFrame(
        {"label": flat_labels, "value_0": flat_intensity_0, "value_1": flat_intensity_1}
    )

    # Group by label, apply correlation, unstack the result and select the relevant correlation coefficients
    correlation_series = (
        df.groupby("label")[["value_0", "value_1"]]
        .corr(method=method, min_periods=min_periods, numeric_only=numeric_only)
        .unstack()
        .iloc[:, 1]
    )

    # If no permutations are requested, return the correlation series
    if n_permutation == 0:
        return correlation_series

    # If permutations are requested, perform them
    else:
        # Check that the kwargs do not contain 'replace' or 'ignore_index'
        assert "replace" not in kwargs, (
            "replace can't be passed to kwargs and it is by default set to False in permute_values_per_label function"
        )
        assert ignore_index not in kwargs, (
            "ignore_index can't be passed to kwargs. Use the ignore_index argument instead."
        )

        # intiialize a list to collect the results of the permutations
        collection_permutation = []

        # Perform the permutations n_permutation times
        for _ in range(n_permutation):
            # Permute the values per label
            permutation_df = permute_values_per_label(
                label_image=label_image,
                intensity_image_stack=intensity_image_stack,
                axis=axis,
                **kwargs,
            )
            # Group by label, apply correlation, unstack the result and select the relevant correlation coefficients
            i_correlation_df = (
                permutation_df.groupby("label")[["value_0", "value_1"]]
                .corr(method=method, min_periods=min_periods, numeric_only=numeric_only)
                .unstack()
                .iloc[:, 1]
            )

            # collect the results of the permutation
            collection_permutation.append(i_correlation_df)

        # Concatenate the results of the permutations into a DataFrame
        collection_permutation_df = pd.concat(
            collection_permutation, axis=1, ignore_index=ignore_index
        )

        # Calculate the mean and standard deviation of the correlation coefficients for each label
        collection_permutation_df[f"permuted_mean_{method}_coeff"] = (
            collection_permutation_df.mean(axis=1)
        )
        collection_permutation_df[f"permuted_std_{method}_coeff"] = (
            collection_permutation_df.std(axis=1)
        )

        # Join the observed correlation coefficients with the permuted ones
        correlation_df = collection_permutation_df[
            [f"permuted_mean_{method}_coeff", f"permuted_std_{method}_coeff"]
        ].join(correlation_series.rename(f"{method}_coeff"), how="right")

        # If return_permutations is True, return the correlation_df and the collection_permutation_df
        if return_permutations:
            return correlation_df, collection_permutation_df

        # If return_permutations is False, return only the correlation_df
        else:
            return correlation_df


def measure_corr_coeff_per_label(
    label_image: np.array,
    intensity_image_stack: np.array,
    axis: int = 0,
    n_permutation: int = 0,
    ignore_index: bool = True,
    return_permutations: bool = False,
    method: str | None = None,
    min_periods: int = 1,
    numeric_only: bool = True,
    sep: str | None = None,
    **kwargs: object,
) -> pd.DataFrame | tuple:
    """Measure correlation coefficients per label for all image pairs in a stack.

    Given a stack of intensity images and a label image, measure the correlation
    coefficients between the intensity values for each label and all image pairs.

    If `n_permutation` is set to a value greater than `0`, perform
    permutations of the pixel positions within each label and calculate the
    mean and standard deviation of the correlation coefficients obtained after
    the permutation.

    Parameters
    ----------
    label_image : numpy.ndarray
        Labels for each pixel in the intensity images. The shape must correspond
        to that of the individual images to compare.
    intensity_image_stack : numpy.ndarray
        Stack of intensity images to compare. Must have at least two dimensions.
        Each image must have the same shape. The images to compare are expected
        to be stacked along `axis`. Images can have any number of dimensions.
    axis : int, optional
        Axis along which the intensity images are stacked. Default: `0`.
    n_permutation : int, optional
        Number of permutations to perform for the intensity values per label.
        If `0`, no permutations are performed. Default: `0`.
    ignore_index : bool, optional
        Whether to number permutation columns from `0` when concatenating
        results. The label row index is preserved. Keep `True` when permutations
        are requested: with `False`, retained `MultiIndex` column labels cause
        `pandas.errors.MergeError` during the summary join. Unused when
        `n_permutation=0`. Default: `True`.
    return_permutations : bool, optional
        If `True`, return the individual permutations as a `pandas.DataFrame`
        in addition to the main result. Default: `False`.
    method : str or None, optional
        Method to use for calculating the correlation coefficients. Can be
        `'pearson'`, `'spearman'`, or `'kendall'`. Passed to
        `pandas.DataFrame.corr`. With `None`, use `'spearman'`. Default: `None`.
    min_periods : int, optional
        Minimum number of paired observations required per label. Count only
        pixel positions with finite intensity values in both images. Passed to
        `pandas.DataFrame.corr`. If fewer than `min_periods` remain, return `NaN`.
        Default: `1`.
    numeric_only : bool, optional
        Whether to include only numeric columns in the correlation calculation.
        Passed to `pandas.DataFrame.corr`. Default: `True`.
    sep : str or None, optional
        String used to separate the channels from the rest of the column name
        in the output DataFrame. With `None`, use `"_"`. Default: `None`.
    **kwargs
        Additional keyword arguments passed to `permute_values_per_label` and
        then to `pandas.DataFrame.sample`, such as `random_state`. Used only
        when `n_permutation > 0`. Sampling uses `frac=1` and `replace=False`;
        do not pass `frac` or `replace`, or a non-`None` `n`.

    Returns
    -------
    corr_coeff_df : pandas.DataFrame
        Correlation coefficients for each label and image pair. Rows are labels.
        With `n_permutation=0`, columns have the syntax
        `{method}_coeff{sep}{int0}_{int1}`, where `method` is the correlation
        method and `int0` and `int1` are the image indices along `axis`.

        With `n_permutation > 0`, include the observed correlation coefficients
        and the mean and standard deviation of the coefficients obtained after
        permutation of pixel positions within each label. For each image pair,
        columns are:

        - `permuted_mean_{method}_coeff{sep}{int0}_{int1}`: mean of the
          correlation coefficients obtained after permutation within each label.
        - `permuted_std_{method}_coeff{sep}{int0}_{int1}`: standard deviation of
          the correlation coefficients obtained after permutation within each
          label.
        - `{method}_coeff{sep}{int0}_{int1}`: observed correlation coefficient
          for each image pair.

        With `return_permutations=True`, return this as the first item of a tuple.
        It contains the same results as with `return_permutations=False`.
    permutation_df : pandas.DataFrame
        Returned as the second tuple item when `n_permutation > 0` and
        `return_permutations=True`. Correlation coefficients obtained for each
        individual permutation and image pair. Each row corresponds to a label.
        With `ignore_index=True`, individual permutation columns have the
        syntax `{permutation}{sep}{int0}_{int1}`, where `permutation` ranges
        from `0` to `n_permutation - 1`, and `int0` and `int1` are the image
        indices along `axis`. For each image pair, the table also includes
        `permuted_mean_{method}_coeff{sep}{int0}_{int1}` and
        `permuted_std_{method}_coeff{sep}{int0}_{int1}`. The pair suffix is
        appended to every column, including the summary columns.

    Notes
    -----
    All labels in `label_image` are treated equally, including `0`, irrespective
    of whether a value corresponds to the background.

    For observed correlations, `label_image` and each intensity image are paired
    by their C-order flattened positions. Spatial shape and pixel alignment
    are not validated; a differently shaped `label_image` with the same number
    of elements is accepted. Permutations shuffle intensity values within
    labels after flattening.

    This function calculates correlation coefficients using
    `pandas.DataFrame.corr`. When there is no variation in the data, return `NaN`.

    For the permutation standard deviation calculation and `random_state`
    behavior, see
    [`measure_corr_coeff_per_label_single_pair`][acid.feature_extraction.measure_intensity_correlation.measure_corr_coeff_per_label_single_pair].

    The function assumes that `intensity_image_stack` has at least two images
    stacked along `axis`. If fewer than two images are provided, raise an error.

    A label containing only one pixel returns `NaN` for Pearson, Spearman,
    and Kendall correlation, even with `min_periods=1`.

    Examples
    --------
    >>> import numpy as np
    >>> from acid.feature_extraction.measure_intensity_correlation import (
    ...     measure_corr_coeff_per_label,
    ... )
    >>> labels = np.ones((2, 2), dtype=int)
    >>> image = np.arange(4, dtype=float).reshape(2, 2)
    >>> images = np.stack((image, image * 2, -image))
    >>> corr_coeff_df = measure_corr_coeff_per_label(labels, images)
    >>> corr_coeff_df.columns.tolist()
    ['spearman_coeff_0_1', 'spearman_coeff_0_2', 'spearman_coeff_1_2']
    >>> corr_coeff_df.round(6).iloc[0].tolist()
    [1.0, -1.0, -1.0]
    """
    # set default method and sep
    if method is None:
        method = "spearman"

    if sep is None:
        sep = "_"

    assert method not in kwargs, (
        "method can't be passed to kwargs. Use the method argument instead."
    )

    if return_permutations:
        assert n_permutation > 0, (
            "return_permutations can only be True if n_permutation > 0"
        )

    # split the intensity_image_stack along the specified axis - this is done to allow passing image stacks with images stacked along any axis
    intensity_image_list = [
        np.squeeze(a, axis=axis)
        for a in np.split(
            intensity_image_stack,
            indices_or_sections=intensity_image_stack.shape[axis],
            axis=axis,
        )
    ]

    # initialize a list to collect the results
    corr_coeff_collection = []

    # if return_permutations is True, initialize a list to collect the individual permutations
    if return_permutations:
        permutation_collection = []

    # iterate over the pairs of images in the intensity_image_list
    for c_i, i in enumerate(intensity_image_list):
        # initialize a positional counter for the second image in the pair
        c_j = c_i + 1

        # iterate over the second image in the pair
        for j in intensity_image_list[c_j:]:
            # stack the image pair on the first axis - this is done to allow passing image stacks with images stacked along any axis
            image_pair = np.stack((i, j), axis=0)

            # measure the correlation coefficients for the current pair of images
            i_correlation_df = measure_corr_coeff_per_label_single_pair(
                intensity_image_stack=image_pair,
                label_image=label_image,
                axis=0,  # axis=0 because the images are stacked along the first axis
                n_permutation=n_permutation,
                ignore_index=ignore_index,
                return_permutations=return_permutations,
                method=method,
                min_periods=min_periods,
                numeric_only=numeric_only,
                **kwargs,
            )

            # if return_permutations is True, collect the correlation coefficients and the individual permutations
            # for the current pair of images to the collection
            if return_permutations:
                # replace the column names of the individual permutations with the pair index
                i_correlation_df[0].columns = [
                    f"{col}{sep}{c_i}_{c_j}" for col in i_correlation_df[0].columns
                ]
                i_correlation_df[1].columns = [
                    f"{col}{sep}{c_i}_{c_j}" for col in i_correlation_df[1].columns
                ]

                corr_coeff_collection.append(i_correlation_df[0])
                permutation_collection.append(i_correlation_df[1])

            # if return_permutations is False, collect only the correlation coefficients for the current pair of images to the collection
            else:
                # replace the column names of the correlation coefficients with the pair index
                # i_correlation_df is a pd.DataFrame if n_permutation > 0, otherwise it is a pd.Series
                if n_permutation > 0:
                    i_correlation_df.columns = [
                        f"{col}{sep}{c_i}_{c_j}" for col in i_correlation_df.columns
                    ]
                else:
                    i_correlation_df.rename(
                        f"{method}_coeff{sep}{c_i}_{c_j}", inplace=True
                    )

                corr_coeff_collection.append(i_correlation_df)

            # update the second image index
            c_j += 1

    # concatenate the results of the correlation coefficients into a DataFrame
    corr_coeff_df = pd.concat(corr_coeff_collection, axis=1, ignore_index=False)

    # if return_permutations is True, concatenate the individual permutations into a DataFrame
    if return_permutations:
        permutation_df = pd.concat(permutation_collection, axis=1, ignore_index=False)
        return corr_coeff_df, permutation_df

    return corr_coeff_df
