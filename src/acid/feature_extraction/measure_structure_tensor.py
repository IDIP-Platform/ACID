"""Measure structure tensor eigenvalues and anisotropy in labelled images.

Use `MeasureStructureTensor` for object measurements across spatial
smoothing scales and, when specified, image channels.
"""

import numpy as np
import pandas as pd
from skimage.feature import structure_tensor, structure_tensor_eigenvalues
from skimage.morphology import disk, erosion
from skimage.measure import regionprops_table


class MeasureStructureTensor:
    """Measure structure tensor eigenvalues and anisotropy within labelled objects.

    The structure tensor describes how strong and how correlated the local
    intensity gradients are along the image axes. Its eigenvectors define a
    local coordinate frame, with one axis aligned with the strongest gradient
    direction. Its eigenvalues describe gradient strength in that frame.
    For a 2D image, two large eigenvalues indicate a corner, one large and one
    small eigenvalue indicate an edge, and two small eigenvalues indicate a
    flat region. There is one eigenvalue per spatial dimension.

    Use `measure_obj_struct_tensor_eigenval` to summarize eigenvalues and
    `measure_object_anisotropy` to summarize their per-pixel ratios. The other
    methods provide building blocks for these workflows.

    Parameters
    ----------
    image : numpy.ndarray
        Input image to analyze. For multichannel measurements, specify the
        channel `axis` in the measurement method. The constructor stores the
        array by reference without copying or validating it.

    Attributes
    ----------
    image : numpy.ndarray
        Input image retained by reference. Changes to the supplied array are
        visible through this attribute.

    See Also
    --------
    measure_obj_struct_tensor_eigenval : Summarize eigenvalues by object.
    measure_object_anisotropy : Summarize per-pixel eigenvalue ratios by object.

    Notes
    -----
    The object-measurement workflows use `skimage.measure.regionprops_table`
    for 2D or 3D spatial images, optionally with a separate channel axis.
    Singleton spatial axes can cause sigma or image/label shape mismatches:
    scikit-image squeezes the image, while these workflows retain the labels
    and construct sigma tuples from the original spatial dimensionality.
    Arrays carry no named-axis metadata here: specify channels explicitly and
    provide spatial images rather than treating a time axis as spatial.

    Object measurements apply grayscale erosion to the whole integer
    `label_image`. Erosion is intended to reduce the influence of strong
    object-boundary gradients at small `sigma`. It can remove small objects
    and allow neighboring higher labels to change to lower labels. With
    default output allocation, disappearing objects are omitted and the image
    and labels are unchanged. An `out` buffer in `erosion_kwargs` can overwrite
    an input array it aliases and affect later scales. If it aliases
    `label_image`, later scales erode already-eroded labels and the message
    check can miss object loss. Multiscale left joins retain first-scale rows;
    objects that disappear later have missing measurements at later scales.
    The default footprint is `disk(9)`, which requires 2D labels. For 3D labels,
    supply a matching footprint or `{}` for the erosion function's default.

    Future refactoring may consolidate the single-image measurement helpers
    and `rename_columns`, and align scale parameters with `MeasureHessianMatrix`.

    For implementation details, see the
    [`structure_tensor` documentation](https://scikit-image.org/docs/0.25.x/api/skimage.feature.html#skimage.feature.structure_tensor),
    [`structure_tensor_eigenvalues` documentation](https://scikit-image.org/docs/0.25.x/api/skimage.feature.html#skimage.feature.structure_tensor_eigenvalues),
    [`regionprops_table` documentation](https://scikit-image.org/docs/0.25.x/api/skimage.measure.html#skimage.measure.regionprops_table),
    and [`erosion` documentation](https://scikit-image.org/docs/0.25.x/api/skimage.morphology.html#skimage.morphology.erosion).
    """

    def __init__(self, image: np.array):
        """Store the input image by reference."""
        self.image = image

    # rename columns
    def rename_columns(
        self,
        dataframe: pd.DataFrame,
        prefix: str | None = None,
        suffix: str | None = None,
        keep_column: tuple | None = None,
        pre_sep: str | None = None,
        suf_sep: str | None = None,
    ) -> pd.DataFrame:
        """Rename DataFrame columns using an optional prefix and suffix.

        Parameters
        ----------
        dataframe : pandas.DataFrame
            Table whose columns are to be renamed.
        prefix : str or None, optional
            Text to prepend. Default: `None`.
        suffix : str or None, optional
            Text to append. Default: `None`.
        keep_column : tuple or None, optional
            Column names to retain unchanged. Default: `None`, which leaves all
            columns unchanged, even if `prefix` or `suffix` is supplied. Pass an
            empty tuple to make every column eligible for renaming.
        pre_sep : str or None, optional
            Separator after `prefix`. Default: `None`, interpreted as `'_'`.
        suf_sep : str or None, optional
            Separator before `suffix`. Default: `None`, interpreted as `'_'`.

        Returns
        -------
        renamed_dataframe : pandas.DataFrame
            Renamed table returned by `dataframe.rename` with `copy=True`.
            The input table's column names are unchanged.
        """
        # use default pre_sep and suf_sep
        if pre_sep is None:
            pre_sep = "_"
        if suf_sep is None:
            suf_sep = "_"

        # initialize a dictionary to be used as mapper for column renaming
        mapper_col = {}

        # iterate through the columns of the dataframe
        for cl in dataframe.columns:
            # check if the column should be kept
            if keep_column != None:
                if cl not in keep_column:
                    # rename the column
                    if prefix != None and suffix != None:
                        mapper_col[cl] = f"{prefix}{pre_sep}{cl}{suf_sep}{suffix}"
                    elif prefix != None and suffix == None:
                        mapper_col[cl] = f"{prefix}{pre_sep}{cl}"
                    elif prefix == None and suffix != None:
                        mapper_col[cl] = f"{cl}{suf_sep}{suffix}"
                    else:
                        mapper_col[cl] = cl

                # keep the column
                else:
                    mapper_col[cl] = cl

        # rename the columns of the dataframe
        renamed_dataframe = dataframe.rename(mapper_col, axis=1, copy=True)

        return renamed_dataframe

    def structure_tensor_eigenval_ratio(
        self,
        concat_axis: int = -1,
        eps: float = 1.0e-6,
        sep: str | None = None,
        return_eigen_pairs: bool = False,
        kwargs: dict | None = None,
    ) -> np.array:
        """Calculate per-pixel ratios between structure tensor eigenvalues.

        Calculate eigenvalues with `skimage.feature.structure_tensor` and
        `skimage.feature.structure_tensor_eigenvalues`. Pair each eigenvalue
        with every lower-ranked eigenvalue, in descending eigenvalue order.

        Parameters
        ----------
        concat_axis : int, optional
            Axis along which to stack multiple ratio maps. Default: `-1`.
            A single ratio map is returned without an added axis.
        eps : float, optional
            Positive value added to every denominator. Default: `1.e-6`.
        sep : str or None, optional
            Separator in eigenvalue-pair names. Default: `None`, interpreted
            as `'_'`.
        return_eigen_pairs : bool, optional
            Whether to return pair names alongside the ratio map. Default: `False`.
        kwargs : dict or None, optional
            Keyword arguments passed to `structure_tensor`, including `sigma`.
            Default: `None`, interpreted as an empty dictionary.

        Returns
        -------
        eigen_ratio : numpy.ndarray
            Per-pixel values `eigenvalue_i / (eigenvalue_j + eps)` for `i < j`.
            Shape follows the image after `structure_tensor` removes singleton
            axes. Two remaining axes yield one map with that spatial shape.
            More remaining axes yield stacked maps with a new axis at
            `concat_axis`, containing one map per eigenvalue pair.
        eigen_ratio_dim_pair : list of str, optional
            Pair names returned only when `return_eigen_pairs=True`. Use
            one-based eigenvalue indices, such as `'1_2'`, in map order.

        Raises
        ------
        AssertionError
            If `eps` is not positive.
        ValueError
            If the tensor calculation or stacking rejects the image or options.
        RuntimeError
            If per-axis `sigma` is incompatible with the image dimensionality
            after singleton axes are removed.

        Notes
        -----
        The ratios indicate signal anisotropy: a prevalent direction of intensity
        change, for example in striped patterns. For four eigenvalues, the pairs
        are `(1, 2)`, `(1, 3)`, `(1, 4)`, `(2, 3)`, `(2, 4)`, and `(3, 4)`,
        with `eps` added to the denominator of each ratio.
        See the [structure tensor example](https://scikit-image.org/docs/0.25.x/auto_examples/applications/plot_3d_structure_tensor.html).

        `structure_tensor` squeezes singleton axes before computing tensors.
        For example, an image shaped `(1, 3, 3)` produces one `(3, 3)` ratio map.
        Use scalar `sigma` when allowing this squeezing. To supply per-axis
        `sigma`, remove singleton axes before calling: scikit-image checks the
        sequence length before squeezing, but filters the squeezed image.
        """
        # use default sep and kwargs
        if sep is None:
            sep = "_"
        if kwargs is None:
            kwargs = {}

        # ensure that no division by 0 is present
        assert eps > 0, "eps must be different than 0"

        # calculate image structure tensors
        A_elems = structure_tensor(self.image, **kwargs)

        # calculate structure tensor eigenvalues
        eigen = structure_tensor_eigenvalues(A_elems)

        # initialize a collection list for the eigenvalues fractions
        eigen_ratio_list = []

        # initialize a collection list for tracking the pair of dimentions used for the ratio measurement
        eigen_ratio_dim_pair = []

        # initialize a positional counter
        d1 = 0

        # iterate through the eigenvalue orders
        for e1 in eigen:
            # initialize a second positional counter
            d2 = d1 + 1

            # iterate through the rest of the eigenvalue orders
            for e2 in eigen[d2:]:
                # avoid a 0 division
                e2 = e2 + eps

                # divide the eigenvalue
                e12_ratio = e1 / e2

                # collect the result of eigenvalue division
                eigen_ratio_list.append(e12_ratio)

                # collect the pair of dimensions used for the ratio measurement
                eigen_ratio_dim_pair.append(f"{d1 + 1}{sep}{d2 + 1}")

                # update the second positional counter
                d2 = d2 + 1

            # update the first positional counter
            d1 = d1 + 1

        # if image has more than 2 dimensions, transform result in a concatenated array
        if len(eigen_ratio_list) > 1:
            eigen_ratio = np.stack(eigen_ratio_list, axis=concat_axis)
        else:
            eigen_ratio = eigen_ratio_list[0]

        if return_eigen_pairs:
            return eigen_ratio, eigen_ratio_dim_pair

        else:
            return eigen_ratio

    def image_mean_anisotropy(
        self, eps: float = 1.0e-6, kwargs: dict | None = None
    ) -> float:
        """Average the eigenvalue ratio maps over the whole image.

        Parameters
        ----------
        eps : float, optional
            Value passed as the first positional argument to
            `structure_tensor_eigenval_ratio`. Default: `1.e-6`. The current
            implementation therefore uses it as `concat_axis`, not as the
            denominator adjustment; that adjustment retains its helper default
            unless supplied through `kwargs`.
        kwargs : dict or None, optional
            Keyword arguments expanded into `structure_tensor_eigenval_ratio`.
            Default: `None`, interpreted as an empty dictionary. Tensor options
            must be nested under its `kwargs` argument.

        Returns
        -------
        mean_anisotropy : numpy.floating
            Mean over all pixels and all ratio maps, if ratio calculation succeeds.

        Raises
        ------
        TypeError
            If multiple ratios require stacking and `eps` is not a valid axis
            index, as with its floating-point default, or helper arguments conflict.

        Notes
        -----
        For a 2D image, only one ratio map is calculated and stacking is skipped.
        The positional argument behavior above is an existing implementation
        limitation.
        """
        # use default kwargs
        if kwargs is None:
            kwargs = {}

        # calculate eigenvalue ratio
        eigen_ratio = self.structure_tensor_eigenval_ratio(eps, **kwargs)

        return np.mean(eigen_ratio)

    def measure_obj_struct_tensor_eigenval_single_image_sigma(
        self,
        label_image: np.array,
        struct_tens_kwargs: dict | None = None,
        erosion_kwargs: dict | None = None,
        regionprops_kwargs: dict | None = None,
        erosion_warning: bool = True,
    ) -> pd.DataFrame:
        """Measure object statistics of eigenvalues at one spatial smoothing scale.

        Parameters
        ----------
        label_image : numpy.ndarray
            Integer labels identifying objects; zero denotes background. Match
            `self.image.shape`; this method does not split channels.
        struct_tens_kwargs : dict or None, optional
            Keyword arguments for `skimage.feature.structure_tensor`.
            Default: `None`, interpreted as an empty dictionary. If supplied,
            `sigma` must be a sequence with one value per spatial dimension;
            scalar `sigma` fails the explicit length check.
        erosion_kwargs : dict or None, optional
            Keyword arguments for `skimage.morphology.erosion`. Default: `None`,
            interpreted as `{'footprint': disk(9)}`. This footprint requires 2D
            spatial labels. For 3D labels, supply a matching footprint or `{}`
            to use the erosion function's default footprint.
        regionprops_kwargs : dict or None, optional
            Keyword arguments for `skimage.measure.regionprops_table`, including
            `properties` and `extra_properties`. Default: `None`, interpreted as
            `properties=['label', 'intensity_mean', 'intensity_max',
            'intensity_min', 'intensity_std']`. The table function's default
            separator is `'-'`. An explicit mapping must include `properties`
            containing `'label'`. A supplied mapping does not inherit the
            default properties. This method does not check the separator.
        erosion_warning : bool, optional
            Whether to print a message when the number of unique label values
            changes after erosion. Default: `True`. The check does not compare
            label identities, and the displayed object counts are unreliable.

        Returns
        -------
        glob_eigen_measurement : pandas.DataFrame
            One row per surviving label, with a `label` column and properties
            for each eigenvalue. Name measurements `str_tens_eigv_{order}_{property}`,
            using one-based eigenvalue order. Treat all image axes as spatial.

        Raises
        ------
        AssertionError
            If `properties` or `'label'` is missing, or a supplied `sigma`
            sequence does not match the image dimensionality.
        TypeError
            If a supplied `sigma` is scalar.
        ValueError
            If tensor, erosion, or region-measurement arguments are incompatible.
        RuntimeError
            If the erosion footprint dimensionality does not match `label_image`,
            including the default 2D footprint with 3D labels, or per-axis `sigma`
            is incompatible with the image after singleton axes are removed.

        Notes
        -----
        Erode the full label array before measuring and omit labels removed by
        erosion. See the
        [class Notes][acid.feature_extraction.measure_structure_tensor.MeasureStructureTensor]
        for the rationale, neighboring-label effects, and output-buffer behavior.
        """
        # use default kwargs settings
        if struct_tens_kwargs is None:
            struct_tens_kwargs = {}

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
                ]
            }

        assert "properties" in regionprops_kwargs, (
            "'properties' must be passed to regionpros_kwargs"
        )
        assert "label" in regionprops_kwargs["properties"], (
            "'label' must be a property passed to 'properties' in regionprops_kwargs"
        )
        if "sigma" in struct_tens_kwargs:
            assert len(struct_tens_kwargs["sigma"]) == len(self.image.shape), (
                "only one sigma value can be passed to the present function"
            )

        # calculate image structure tensors
        A_elems = structure_tensor(self.image, **struct_tens_kwargs)

        # calculate structure tensor eigenvalues
        eigenvals = structure_tensor_eigenvalues(A_elems)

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

        # measure intensity of first structure tensor eigenvalue
        eigen_measurement_i = pd.DataFrame(
            regionprops_table(
                eroded_label_image, intensity_image=eigenvals[0], **regionprops_kwargs
            )
        )

        # rename columns
        eigen_measurement = self.rename_columns(
            eigen_measurement_i, prefix=f"str_tens_eigv_1", keep_column=("label")
        )

        # copy the measurement dataframe - NOTE: this is a step which can potentially be cleaned
        glob_eigen_measurement = eigen_measurement.copy()

        # initialize a counter of eigenvalue orders
        o = 2

        # iterate through the eigenvalues (starting from the second as the first has been measured)
        for eigenval in eigenvals[1:]:
            # measure intensity of structure tensor eigenvalue
            eigen_measurement_iii = pd.DataFrame(
                regionprops_table(
                    eroded_label_image, intensity_image=eigenval, **regionprops_kwargs
                )
            )

            # rename columns
            eigen_measurement_ii = self.rename_columns(
                eigen_measurement_iii,
                prefix=f"str_tens_eigv_{o}",
                keep_column=("label"),
            )

            # merge measurements for the o-th eigenvalue to the global measurements dataframe - store the merged dataframe in a new dataframe (NOTE: this is a step which can potentially be cleaned)
            eigen_measurement_i = glob_eigen_measurement.merge(
                eigen_measurement_ii, on="label", how="left", copy=True
            )

            # update the global measurements dataframe - NOTE: this is a step which can potentially be cleaned
            glob_eigen_measurement = eigen_measurement_i

            # update the counter of eigenvalue orders
            o = o + 1

        return glob_eigen_measurement

    def measure_object_anisotropy_single_image_sigma(
        self,
        label_image: np.array,
        erosion_kwargs: dict | None = None,
        regionprops_kwargs: dict | None = None,
        eigen_ratio_kwargs: dict | None = None,
        erosion_warning: bool = True,
    ) -> pd.DataFrame:
        """Measure object statistics of per-pixel eigenvalue ratios at one scale.

        Parameters
        ----------
        label_image : numpy.ndarray
            Integer labels identifying objects; zero denotes background. Match
            `self.image.shape`; this method does not split channels.
        erosion_kwargs : dict or None, optional
            Keyword arguments for `skimage.morphology.erosion`. Default: `None`,
            interpreted as `{'footprint': disk(9)}`. This footprint requires 2D
            spatial labels. For 3D labels, supply a matching footprint or `{}`
            to use the erosion function's default footprint.
        regionprops_kwargs : dict or None, optional
            Keyword arguments for `skimage.measure.regionprops_table`, including
            `properties` and `extra_properties`. Default: `None`, interpreted as
            `properties=['label', 'intensity_mean', 'intensity_max',
            'intensity_min', 'intensity_std']` and `separator='-'`. An explicit
            mapping must include `properties` containing `'label'`; omitted
            `separator` is filled with `'-'`. A supplied mapping does not inherit
            the default properties. Using `'_'` as separator prints a message
            because column names can become ambiguous.
        eigen_ratio_kwargs : dict or None, optional
            Keyword arguments for `structure_tensor_eigenval_ratio`. Pass tensor
            options as `{'kwargs': {'sigma': (1, 1)}}`, adapting the sequence to
            the spatial dimensions. Include the nested `'kwargs'` key even when
            empty. If supplied, `sigma` must have one value per spatial dimension.
            Do not supply `concat_axis` or `return_eigen_pairs`. The signature's
            `None` default creates `{'eps': 1.e-6, 'sep': '_'}` but lacks the
            required nested mapping and fails. Include `sep` for column renaming
            when multiple ratio maps are produced.
        erosion_warning : bool, optional
            Whether to print a message when the number of unique label values
            changes after erosion. Default: `True`. The check does not compare
            label identities, and the displayed object counts are unreliable.

        Returns
        -------
        eigen_ratio_measurement : pandas.DataFrame
            One row per surviving label, with a `label` column and ratio-map
            statistics prefixed with `anisotropy`. For 2D images, no pair suffix
            is added; for 3D images, append one-based numerator/denominator indices
            using `eigen_ratio_kwargs['sep']`, for example `anisotropy_intensity_mean_1_2`.
            If pair-name substitution fails, including when `sep` is missing,
            retain the original table-function suffix.

        Raises
        ------
        KeyError
            If `eigen_ratio_kwargs` lacks `'kwargs'`, including with its default.
        AssertionError
            If `properties` or `'label'` is missing, reserved ratio arguments
            are supplied, `eps` is not positive, or `sigma` has the wrong length.
        TypeError
            If a supplied `sigma` is scalar.
        ValueError
            If tensor, erosion, or region-measurement arguments are incompatible.
        RuntimeError
            If the erosion footprint dimensionality does not match `label_image`,
            including the default 2D footprint with 3D labels, or per-axis `sigma`
            is incompatible with the image after singleton axes are removed.

        Notes
        -----
        Summarize ratios calculated per pixel, with `eps` added to each
        denominator. These statistics differ from ratios of object-level
        eigenvalue statistics. Treat all image axes as spatial.

        Erode the full label array before measuring and omit labels removed by
        erosion. See the
        [class Notes][acid.feature_extraction.measure_structure_tensor.MeasureStructureTensor]
        for the rationale, neighboring-label effects, and output-buffer behavior.

        Numeric component suffixes of non-intensity properties can be renamed as
        ratio-map indices. See `measure_object_anisotropy` Notes for this naming
        limitation.
        """
        # use default kwargs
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

        if eigen_ratio_kwargs is None:
            eigen_ratio_kwargs = {"eps": 1.0e-6, "sep": "_"}

        assert "properties" in regionprops_kwargs, (
            "'properties' must be passed to regionprops_kwargs"
        )
        assert "label" in regionprops_kwargs["properties"], (
            "'label' must be a property passed to 'properties' in regionprops_kwargs"
        )
        assert "concat_axis" not in eigen_ratio_kwargs, (
            "'concat_axis' should not be passed to eigen_ratio_kwargs as it is hard coded in the last position for the regionprops-based measurement"
        )
        assert "return_eigen_pairs" not in eigen_ratio_kwargs, (
            "'return_eigen_pairs' should not be passed to eigen_ratio_kwargs as it is hard coded to be True"
        )
        if "separator" in regionprops_kwargs:
            if regionprops_kwargs["separator"] == "_":
                print(
                    "WARNING: using '_' as separator for regionprops can lead to ambiguous column names and potential error when renaming columns"
                )
        else:
            regionprops_kwargs = (
                regionprops_kwargs.copy()
            )  # to avoid modifying the input dictionary
            regionprops_kwargs["separator"] = "-"

        if "sigma" in eigen_ratio_kwargs["kwargs"]:
            assert len(eigen_ratio_kwargs["kwargs"]["sigma"]) == len(
                self.image.shape
            ), "only one sigma value can be passed to the present function"

        # calculate eigenvalue ratio
        # NOTE: 1) in this case concat_axis is hard coded in the last position as it is required for the following regionprops-based measurement
        # 2) return_eigen_pairs is hard coded to be True as it is required for renaming the columns
        eigen_ratio, eigen_ratio_pair = self.structure_tensor_eigenval_ratio(
            concat_axis=-1, return_eigen_pairs=True, **eigen_ratio_kwargs
        )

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

        # measure intensity of structure tensor eigenvalue ratio
        eigen_ratio_measurement = pd.DataFrame(
            regionprops_table(
                eroded_label_image, intensity_image=eigen_ratio, **regionprops_kwargs
            )
        )

        # add 'anisotropy' to measurement column names
        eigen_ratio_measurement = self.rename_columns(
            eigen_ratio_measurement, prefix="anisotropy", keep_column=("label")
        )

        # add the pair of eigenvalues used for ratio calculation to the column names

        # initialize a dictionary to be used as a column name mapper
        cl_name_mapper = {}

        # iterate through the columns of the measurement DataFrame
        for cl in eigen_ratio_measurement.columns:
            # check if column is not 'label'
            if cl != "label":
                # split column name to separate the channel from the measurement
                cl_name_split = cl.split(regionprops_kwargs["separator"])

                # check if channel number is valid
                try:
                    channel_number = int(cl_name_split[-1])

                    # get the pair of eigenvalues used for ratio calculation
                    eigenval_pair = eigen_ratio_pair[channel_number]

                    # update column name mapper with new eigenvalue pair
                    cl_name_mapper[cl] = (
                        f"{cl_name_split[0]}{eigen_ratio_kwargs['sep']}{eigenval_pair}"
                    )
                except:
                    cl_name_mapper[cl] = cl
            else:
                cl_name_mapper[cl] = cl

        # rename columns in eigen_ratio_measurement
        eigen_ratio_measurement = eigen_ratio_measurement.rename(columns=cl_name_mapper)

        return eigen_ratio_measurement

    def measure_obj_struct_tensor_eigenval_single_sigma(
        self,
        label_image: np.array,
        axis: int | None = None,
        struct_tens_kwargs: dict | None = None,
        erosion_kwargs: dict | None = None,
        regionprops_kwargs: dict | None = None,
        erosion_warning: bool = True,
    ) -> pd.DataFrame:
        """Measure object eigenvalue statistics at one scale for each channel.

        Parameters
        ----------
        label_image : numpy.ndarray
            Integer labels identifying objects; zero denotes background. Match
            the spatial image shape, excluding the channel axis when present.
        axis : int or None, optional
            Channel axis to process independently. Default: `None`, which treats
            all image axes as spatial. Match `label_image` to each channel's shape.
        struct_tens_kwargs : dict or None, optional
            Keyword arguments for `skimage.feature.structure_tensor`.
            Default: `None`, interpreted as an empty dictionary. If supplied,
            `sigma` must be a sequence with one value per spatial dimension;
            scalar `sigma` fails the explicit length check.
        erosion_kwargs : dict or None, optional
            Keyword arguments for `skimage.morphology.erosion`. Default: `None`,
            interpreted as `{'footprint': disk(9)}`. This footprint requires 2D
            spatial labels. For 3D labels, supply a matching footprint or `{}`
            to use the erosion function's default footprint.
        regionprops_kwargs : dict or None, optional
            Keyword arguments for `skimage.measure.regionprops_table`, including
            `properties` and `extra_properties`. Default: `None`, interpreted as
            `properties=['label', 'intensity_mean', 'intensity_max',
            'intensity_min', 'intensity_std']` and `separator='-'`. An explicit
            mapping must include `properties` containing `'label'`; omitted
            `separator` is filled with `'-'`. A supplied mapping does not inherit
            the default properties. Using `'_'` as separator prints a message
            because column names can become ambiguous.
        erosion_warning : bool, optional
            Whether to print a message when the number of unique label values
            changes after erosion. Default: `True`. The check does not compare
            label identities, and the displayed object counts are unreliable.

        Returns
        -------
        eigen_measurement : pandas.DataFrame
            One row per surviving label and measurements for each eigenvalue.
            Use `str_tens_eigv_{order}_{property}` for single-channel measurements.
            When `axis` is supplied, append its zero-based channel index using
            `regionprops_kwargs['separator']`. Retain one shared `label` column.

        Raises
        ------
        AssertionError
            If required `properties` or `'label'` is missing or `sigma` has
            the wrong length.
        TypeError
            If a supplied `sigma` is scalar.
        ValueError
            If channel, tensor, erosion, or region-measurement options are invalid.
        RuntimeError
            If the erosion footprint dimensionality does not match `label_image`,
            including the default 2D footprint with 3D labels, or per-axis `sigma`
            is incompatible with the image after singleton axes are removed.

        Notes
        -----
        Erode the full label array before measuring and omit labels removed by
        erosion. See the
        [class Notes][acid.feature_extraction.measure_structure_tensor.MeasureStructureTensor]
        for the rationale, neighboring-label effects, and output-buffer behavior.
        """
        # use default kwargs
        if struct_tens_kwargs is None:
            struct_tens_kwargs = {}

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

        if "separator" in regionprops_kwargs:
            if regionprops_kwargs["separator"] == "_":
                print(
                    "WARNING: using '_' as separator for regionprops can lead to ambiguous column names and potential error when renaming columns"
                )
        else:
            regionprops_kwargs = (
                regionprops_kwargs.copy()
            )  # to avoid modifying the input dictionary
            regionprops_kwargs["separator"] = "-"

        if axis == None:
            if "sigma" in struct_tens_kwargs:
                assert len(struct_tens_kwargs["sigma"]) == len(self.image.shape), (
                    "only one sigma value can be passed to the present function"
                )

            # measure structure tensor eigenvalues
            eigen_measurement = (
                self.measure_obj_struct_tensor_eigenval_single_image_sigma(
                    label_image,
                    struct_tens_kwargs=struct_tens_kwargs,
                    erosion_kwargs=erosion_kwargs,
                    regionprops_kwargs=regionprops_kwargs,
                    erosion_warning=erosion_warning,
                )
            )
            return eigen_measurement

        else:
            # redefine measure_obj_struct_tensor_eigenval_single_image_sigma
            # this is the same function as above, it accepts an image different than self.image
            def measure__obj__struct__tensor__eigenval__single__image__sigma(
                imag_e: np.array,
                label_imag_e: np.array,
                suffix: int | None = None,
                suf_sep: str | None = None,
            ) -> pd.DataFrame:
                """Measure eigenvalue statistics for one channel using enclosing options.

                Parameters
                ----------
                imag_e : numpy.ndarray
                    Spatial channel to analyze.
                label_imag_e : numpy.ndarray
                    Eroded labels used for the first eigenvalue. Later eigenvalues use
                    `eroded_label_image` from the enclosing method.
                suffix : int or None, optional
                    Channel index to append. Default: `None`.
                suf_sep : str or None, optional
                    Separator before the channel suffix. Default: `None`, interpreted
                    as `'_'`.

                Returns
                -------
                glob_eigen_measurement : pandas.DataFrame
                    Table of eigenvalue statistics with a shared `label` column.

                Notes
                -----
                Use `struct_tens_kwargs` and `regionprops_kwargs` from the enclosing
                method. Prefix columns with one-based eigenvalue order and append `suffix`.
                """
                # use default suf_sep
                if suf_sep is None:
                    suf_sep = "_"

                assert "properties" in regionprops_kwargs, (
                    "'properties' must be passed to regionpros_kwargs"
                )
                assert "label" in regionprops_kwargs["properties"], (
                    "'label' must be a property passed to 'properties' in regionprops_kwargs"
                )

                # calculate image structure tensors
                A_elems = structure_tensor(imag_e, **struct_tens_kwargs)

                # calculate structure tensor eigenvalues
                eigenvals = structure_tensor_eigenvalues(A_elems)

                # measure intensity of first structure tensor eigenvalue
                eigen_measurement_i = pd.DataFrame(
                    regionprops_table(
                        label_imag_e, intensity_image=eigenvals[0], **regionprops_kwargs
                    )
                )

                # rename columns
                eigen_measurement = self.rename_columns(
                    eigen_measurement_i,
                    prefix=f"str_tens_eigv_1",
                    suffix=f"{suffix}",
                    keep_column=("label"),
                    suf_sep=suf_sep,
                )

                # copy the measurement dataframe - NOTE: this is a step which can potentially be cleaned
                glob_eigen_measurement = eigen_measurement.copy()

                # initialize a counter of eigenvalue orders
                o = 2

                # iterate through the eigenvalues (starting from the second as the first has been measured)
                for eigenval in eigenvals[1:]:
                    # measure intensity of structure tensor eigenvalue
                    eigen_measurement_iii = pd.DataFrame(
                        regionprops_table(
                            eroded_label_image,
                            intensity_image=eigenval,
                            **regionprops_kwargs,
                        )
                    )

                    # rename columns
                    eigen_measurement_ii = self.rename_columns(
                        eigen_measurement_iii,
                        prefix=f"str_tens_eigv_{o}",
                        suffix=f"{suffix}",
                        keep_column=("label"),
                        suf_sep=suf_sep,
                    )

                    # merge measurements for the o-th eigenvalue to the global measurements dataframe - store the merged dataframe in a new dataframe (NOTE: this is a step which can potentially be cleaned)
                    eigen_measurement_i = glob_eigen_measurement.merge(
                        eigen_measurement_ii, on="label", how="left", copy=True
                    )

                    # update the global measurements dataframe - NOTE: this is a step which can potentially be cleaned
                    glob_eigen_measurement = eigen_measurement_i

                    # update the counter of eigenvalue orders
                    o = o + 1

                return glob_eigen_measurement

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

            # unstack self.image on the indicated axis
            unstacked_image = [
                np.moveaxis(a, axis, -1)[..., 0]
                for a in np.split(
                    self.image, indices_or_sections=self.image.shape[axis], axis=axis
                )
            ]

            if "sigma" in struct_tens_kwargs:
                assert len(struct_tens_kwargs["sigma"]) == len(
                    unstacked_image[0].shape
                ), "only one sigma value can be passed to the present function"

            # measure the intensity of the structure tensor eigenvalues for the first image
            eigen_measurement = (
                measure__obj__struct__tensor__eigenval__single__image__sigma(
                    unstacked_image[0],
                    eroded_label_image,
                    suffix=0,
                    suf_sep=regionprops_kwargs["separator"],
                )
            )

            # copy the measurement dataframe - NOTE: this is a step which can potentially be cleaned
            glob_eigen_measurement = eigen_measurement.copy()

            # iterate through unstacked images
            for i, img in enumerate(unstacked_image[1:]):
                # measure the intensity of the structure tensor eigenvalues for the first image
                eigen_measurement_ii = (
                    measure__obj__struct__tensor__eigenval__single__image__sigma(
                        img,
                        eroded_label_image,
                        suffix=i + 1,
                        suf_sep=regionprops_kwargs["separator"],
                    )
                )

                # merge measurements of the i-th image with the global measurements dataframe - store the merged dataframe in a new dataframe (NOTE: this is a step which can potentially be cleaned)
                eigen_measurement_i = glob_eigen_measurement.merge(
                    eigen_measurement_ii, on="label", how="left", copy=True
                )

                # update the global measurements dataframe - NOTE: this is a step which can potentially be cleaned
                glob_eigen_measurement = eigen_measurement_i

            return glob_eigen_measurement

    def measure_object_anisotropy_single_sigma(
        self,
        label_image: np.array,
        axis: int | None = None,
        erosion_kwargs: dict | None = None,
        regionprops_kwargs: dict | None = None,
        eigen_ratio_kwargs: dict | None = None,
        erosion_warning: bool = True,
    ) -> pd.DataFrame:
        """Measure object anisotropy at one smoothing scale for each channel.

        Parameters
        ----------
        label_image : numpy.ndarray
            Integer labels identifying objects; zero denotes background. Match
            the spatial image shape, excluding the channel axis when present.
        axis : int or None, optional
            Channel axis to process independently. Default: `None`, which treats
            all image axes as spatial. Match `label_image` to each channel's shape.
        erosion_kwargs : dict or None, optional
            Keyword arguments for `skimage.morphology.erosion`. Default: `None`,
            interpreted as `{'footprint': disk(9)}`. This footprint requires 2D
            spatial labels. For 3D labels, supply a matching footprint or `{}`
            to use the erosion function's default footprint.
        regionprops_kwargs : dict or None, optional
            Keyword arguments for `skimage.measure.regionprops_table`, including
            `properties` and `extra_properties`. Default: `None`, interpreted as
            `properties=['label', 'intensity_mean', 'intensity_max',
            'intensity_min', 'intensity_std']` and `separator='-'`. An explicit
            mapping must include `properties` containing `'label'` when
            `axis=None`; the single-image helper fills missing `separator` with
            `'-'` and prints a message for `'_'`. With a channel axis, omitted
            `properties` uses the table function's defaults (`'label'` and `'bbox'`)
            rather than ACID's intensity measurements. Include `'label'` in any
            supplied `properties` to support channel merges. Supply `separator`
            explicitly in a multichannel mapping; that branch does not validate
            these options or fill missing keys. Avoid `'_'`, which can make
            column names ambiguous.
        eigen_ratio_kwargs : dict or None, optional
            Keyword arguments for `structure_tensor_eigenval_ratio`. Pass tensor
            options as `{'kwargs': {'sigma': (1, 1)}}`, adapting the sequence to
            the spatial dimensions. Include the nested `'kwargs'` key even when
            empty. If supplied, `sigma` must have one value per spatial dimension.
            Do not supply `concat_axis` or `return_eigen_pairs`. The signature's
            `None` default creates `{'eps': 1.e-6, 'sep': '_'}` but lacks the
            required nested mapping and fails. Include `sep` for column renaming
            when multiple ratio maps are produced.
        erosion_warning : bool, optional
            Whether to print a message when the number of unique label values
            changes after erosion. Default: `True`. The check does not compare
            label identities, and the displayed object counts are unreliable.

        Returns
        -------
        eigen_ratio_measurement : pandas.DataFrame
            One row per surviving label, a shared `label` column, and
            `anisotropy`-prefixed ratio-map statistics. When `axis` is supplied,
            append a zero-based channel index using the regionprops separator.
            For 3D spatial images, include one-based eigenvalue-pair indices
            before the channel index when pair-name substitution succeeds,
            for example `anisotropy_intensity_mean_1_2-0`. Otherwise, retain
            the ratio-map index and append the channel index.
            These intensity-statistic naming examples assume the default
            properties. Custom properties, including inherited table defaults,
            can produce non-intensity columns such as bounding-box measurements.

        Raises
        ------
        KeyError
            If the required nested `'kwargs'` mapping is absent, including
            with the default `eigen_ratio_kwargs`, or an explicit multichannel
            `regionprops_kwargs` mapping lacks `separator`.
        AssertionError
            If `sigma` has the wrong length, or the single-image helper rejects
            required properties, reserved arguments, or `eps` when `axis=None`.
        TypeError
            If a supplied `sigma` is scalar or ratio arguments conflict.
        ValueError
            If channel, tensor, erosion, or region-measurement options are invalid.
        RuntimeError
            If the erosion footprint dimensionality does not match `label_image`,
            including the default 2D footprint with 3D labels, or per-axis `sigma`
            is incompatible with the image after singleton axes are removed.

        Notes
        -----
        Summarize per-pixel ratios rather than dividing object-level eigenvalue
        statistics. With `axis=None`, delegate to
        `measure_object_anisotropy_single_image_sigma`. The multichannel branch
        uses a local implementation that does not validate positive `eps` and
        uses a fixed `'_'` between measurement names and eigenvalue-pair names.
        If pair-name substitution fails, retain the original table-function
        suffix and append the channel index.

        Erode the full label array before measuring and omit labels removed by
        erosion. See the
        [class Notes][acid.feature_extraction.measure_structure_tensor.MeasureStructureTensor]
        for the rationale, neighboring-label effects, and output-buffer behavior.

        Numeric component suffixes of non-intensity properties can be renamed as
        ratio-map indices. See `measure_object_anisotropy` Notes for this naming
        limitation.
        """
        # set default kwargs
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

        if eigen_ratio_kwargs is None:
            eigen_ratio_kwargs: dict = {"eps": 1.0e-6, "sep": "_"}

        if axis == None:
            if "sigma" in eigen_ratio_kwargs["kwargs"]:
                assert len(eigen_ratio_kwargs["kwargs"]["sigma"]) == len(
                    self.image.shape
                ), "only one sigma value can be passed to the present function"

            # measure eigenvalues ratio without iterating over the axis
            eigen_ratio_measurement = self.measure_object_anisotropy_single_image_sigma(
                label_image=label_image,
                erosion_kwargs=erosion_kwargs,
                regionprops_kwargs=regionprops_kwargs,
                eigen_ratio_kwargs=eigen_ratio_kwargs,
                erosion_warning=erosion_warning,
            )
            return eigen_ratio_measurement

        else:

            def structure__tensor__eigenval__ratio(
                imag_e: np.array,
                concat_axis: int = -1,
                eps: float = 1.0e-6,
                sep: str | None = None,
                return_eigen_pairs: bool = False,
                kwargs: dict | None = None,
            ) -> np.array:
                """Calculate eigenvalue ratios for one supplied spatial image.

                Calculate eigenvalues with `skimage.feature.structure_tensor` and
                `skimage.feature.structure_tensor_eigenvalues`. Pair each eigenvalue
                with every lower-ranked eigenvalue, in descending eigenvalue order.

                Parameters
                ----------
                imag_e : numpy.ndarray
                    Spatial image to analyze.
                concat_axis : int, optional
                    Axis along which to stack multiple ratio maps. Default: `-1`.
                    A single ratio map is returned without an added axis.
                eps : float, optional
                    Value added to every denominator; not validated here. Default: `1.e-6`.
                sep : str or None, optional
                    Separator in eigenvalue-pair names. Default: `None`, interpreted
                    as `'_'`.
                return_eigen_pairs : bool, optional
                    Whether to return pair names alongside the ratio map. Default: `False`.
                kwargs : dict or None, optional
                    Keyword arguments passed to `structure_tensor`, including `sigma`.
                    Default: `None`, interpreted as an empty dictionary.

                Returns
                -------
                eigen_ratio : numpy.ndarray
                    Per-pixel values `eigenvalue_i / (eigenvalue_j + eps)` for `i < j`.
                    Shape follows the image after `structure_tensor` removes singleton
                    axes. Two remaining axes yield one map with that spatial shape.
                    More remaining axes yield stacked maps with a new axis at
                    `concat_axis`, containing one map per eigenvalue pair.
                eigen_ratio_dim_pair : list of str, optional
                    Pair names returned only when `return_eigen_pairs=True`. Use
                    one-based eigenvalue indices, such as `'1_2'`, in map order.

                Raises
                ------
                ValueError
                    If the tensor calculation or stacking rejects the image or options.
                RuntimeError
                    If per-axis `sigma` is incompatible with the image dimensionality
                    after singleton axes are removed.

                Notes
                -----
                See `structure_tensor_eigenval_ratio` for pair ordering, interpretation,
                and singleton-axis handling. This local helper does not validate `eps`.
                """
                # set default sep and kwargs
                if sep is None:
                    sep = "_"

                if kwargs is None:
                    kwargs = {}

                # calculate image structure tensors
                A_elems = structure_tensor(imag_e, **kwargs)

                # calculate structure tensor eigenvalues
                eigen = structure_tensor_eigenvalues(A_elems)

                # initialize a collection list for the eigenvalues fractions
                eigen_ratio_list = []

                # initialize a collection list for tracking the pair of dimentions used for the ratio measurement
                eigen_ratio_dim_pair = []

                # initialize a positional counter
                d1 = 0

                # iterate through the eigenvalue orders
                for e1 in eigen:
                    # initialize a second positional counter
                    d2 = d1 + 1

                    # iterate through the rest of the eigenvalue orders
                    for e2 in eigen[d2:]:
                        # avoid a 0 division
                        e2 = e2 + eps

                        # divide the eigenvalue
                        e12_ratio = e1 / e2

                        # collect the result of eigenvalue division
                        eigen_ratio_list.append(e12_ratio)

                        # collect the pair of dimensions used for the ratio measurement
                        eigen_ratio_dim_pair.append(f"{d1 + 1}{sep}{d2 + 1}")

                        # update the second positional counter
                        d2 = d2 + 1

                    # update the first positional counter
                    d1 = d1 + 1

                # if image has more than 2 dimensions, transform result in a concatenated array
                if len(eigen_ratio_list) > 1:
                    eigen_ratio = np.stack(eigen_ratio_list, axis=concat_axis)
                else:
                    eigen_ratio = eigen_ratio_list[0]

                if return_eigen_pairs:
                    return eigen_ratio, eigen_ratio_dim_pair

                else:
                    return eigen_ratio

            def measure__object__anisotropy__single__image__sigma(
                imag_e: np.array, label_imag_e: np.array, suffix: int | None = None
            ) -> pd.DataFrame:
                """Measure ratio-map statistics for one channel using enclosing options.

                Parameters
                ----------
                imag_e : numpy.ndarray
                    Spatial channel to analyze.
                label_imag_e : numpy.ndarray
                    Eroded object labels.
                suffix : int or None, optional
                    Channel index to append. Default: `None`.

                Returns
                -------
                eigen_ratio_measurement : pandas.DataFrame
                    Ratio-map statistics with a shared `label` column and channel suffixes.

                Notes
                -----
                Use `eigen_ratio_kwargs` and `regionprops_kwargs` from the enclosing
                method. For multiple maps, insert one-based pair names before the
                channel suffix, separated from measurement names by a fixed `'_'`.
                """
                # calculate eigenvalue ratio
                # NOTE: 1) in this case concat_axis is hard coded in the last position as it is required for the following regionprops-based measurement
                # 2) return_eigen_pairs is hard coded to be True as it is required for renaming the columns
                eigen_ratio, eigen_ratio_pair = structure__tensor__eigenval__ratio(
                    imag_e,
                    concat_axis=-1,
                    return_eigen_pairs=True,
                    **eigen_ratio_kwargs,
                )

                # measure intensity of structure tensor eigenvalue ratio
                eigen_ratio_measurement = pd.DataFrame(
                    regionprops_table(
                        label_imag_e, intensity_image=eigen_ratio, **regionprops_kwargs
                    )
                )

                # add 'anisotropy' to measurement column names
                eigen_ratio_measurement = self.rename_columns(
                    eigen_ratio_measurement, prefix="anisotropy", keep_column=("label")
                )

                # add the pair of eigenvalues used for ratio calculation to the column names

                # initialize a dictionary to be used as a column name mapper
                cl_name_mapper = {}

                # iterate through the columns of the measurement DataFrame
                for cl in eigen_ratio_measurement.columns:
                    # check if column is not 'label'
                    if cl != "label":
                        # split column name to separate the channel from the measurement
                        cl_name_split = cl.split(regionprops_kwargs["separator"])

                        # check if channel number is valid
                        try:
                            channel_number = int(cl_name_split[-1])

                            # get the pair of eigenvalues used for ratio calculation
                            eigenval_pair = eigen_ratio_pair[channel_number]

                            # update column name mapper with new eigenvalue pair
                            # NOTE the difference with measure_object_anisotropy_single_image_sigma:
                            # 1) the separator for the measurement and the eigenval_pair is now "_" fixed
                            # 2) regionprops_kwargs['separator'] used to separate the suffix
                            cl_name_mapper[cl] = (
                                f"{cl_name_split[0]}_{eigenval_pair}{regionprops_kwargs['separator']}{suffix}"
                            )
                        except:
                            # NOTE the difference with measure_object_anisotropy_single_image_sigma:
                            # 1) regionprops_kwargs['separator'] used to separate the suffix
                            cl_name_mapper[cl] = (
                                f"{cl}{regionprops_kwargs['separator']}{suffix}"
                            )
                    else:
                        # NOTE the difference with measure_object_anisotropy_single_image_sigma:
                        # 1) regionprops_kwargs['separator'] used to separate the suffix
                        cl_name_mapper[cl] = cl

                # rename columns in eigen_ratio_measurement
                eigen_ratio_measurement = eigen_ratio_measurement.rename(
                    columns=cl_name_mapper
                )

                return eigen_ratio_measurement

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

            # unstack self.image on the indicated axis
            unstacked_image = [
                np.moveaxis(a, axis, -1)[..., 0]
                for a in np.split(
                    self.image, indices_or_sections=self.image.shape[axis], axis=axis
                )
            ]

            if "sigma" in eigen_ratio_kwargs["kwargs"]:
                assert len(eigen_ratio_kwargs["kwargs"]["sigma"]) == len(
                    unstacked_image[0].shape
                ), "only one sigma value can be passed to the present function"

            # measure the intensity of the structure tensor eigenvalues for the first image
            eigen_ratio_measurement = measure__object__anisotropy__single__image__sigma(
                unstacked_image[0], eroded_label_image, suffix=0
            )

            # copy the measurement dataframe - NOTE: this is a step which can potentially be cleaned
            glob_eigen_ratio_measurement = eigen_ratio_measurement.copy()

            # iterate through unstacked images
            for i, img in enumerate(unstacked_image[1:]):
                # measure the intensity of the structure tensor eigenvalues for the first image
                eigen_ratio_measurement_ii = (
                    measure__object__anisotropy__single__image__sigma(
                        img, eroded_label_image, suffix=i + 1
                    )
                )

                # merge measurements of the i-th image with the global measurements dataframe - store the merged dataframe in a new dataframe (NOTE: this is a step which can potentially be cleaned)
                eigen_ratio_measurement_i = glob_eigen_ratio_measurement.merge(
                    eigen_ratio_measurement_ii, on="label", how="left", copy=True
                )

                # update the global measurements dataframe - NOTE: this is a step which can potentially be cleaned
                glob_eigen_ratio_measurement = eigen_ratio_measurement_i

            return glob_eigen_ratio_measurement

    def generate_sigma_collection(
        self,
        image: np.array,
        min_sigma: int | float | tuple | list | None = None,
        max_sigma: int | float | tuple | list | None = None,
        num_sigma: int | float | None = None,
    ) -> list:
        """Generate spatial smoothing scales from optional bounds.

        Parameters
        ----------
        image : numpy.ndarray
            Image whose dimensionality determines the number of values per scale.
            Pass a single channel when processing a multichannel image.
        min_sigma : int, float, tuple, list, or None, optional
            Lower Gaussian smoothing standard deviation in pixels, as a scalar
            for all spatial dimensions or one value per dimension. Default: `None`.
        max_sigma : int, float, tuple, list, or None, optional
            Upper smoothing standard deviation in the same form as `min_sigma`.
            Default: `None`.
        num_sigma : int or None, optional
            Number of equally spaced samples when both bounds are supplied.
            Default: `None`, which uses just the two bounds. Ignored when either
            bound is `None`. When used, pass an integer accepted by `numpy.linspace`;
            a float fails despite the signature's annotation.

        Returns
        -------
        output_sigmas : list of tuple or list of list
            Per-axis smoothing scales in sampling order. Return tuples except
            when interpolating sequence bounds, which produces lists.

        Raises
        ------
        AssertionError
            If bounds have incompatible types, lengths, or ordering, or are equal
            when both are supplied.
        TypeError
            If a sole supplied bound has an unsupported type, or a used
            `num_sigma` is not an integer accepted by `numpy.linspace`.
        ValueError
            If a used `num_sigma` is negative.

        Notes
        -----
        Choose smoothing scales using the following rules:

        - If both bounds are `None`, use one tuple of ones and ignore `num_sigma`.
        - If one bound is `None`, use the other bound and ignore `num_sigma`.
          Repeat a scalar once per spatial dimension; convert a list or tuple
          to a tuple with one value per dimension.
        - If both bounds are scalars, require `min_sigma < max_sigma`.
          With `num_sigma=None`, use the two bounds independently. Otherwise,
          sample with `numpy.linspace` and repeat each value per dimension.
        - If both bounds are lists or tuples, require one value per dimension,
          different bounds, and `min_sigma[i] <= max_sigma[i]` in every dimension.
          With `num_sigma=None`, use the two tuples. Otherwise, interpolate each
          dimension and group corresponding samples into per-axis lists.
        - Do not mix scalar and sequence bounds.

        Interpolation includes both endpoints for at least two samples. One
        sample uses the lower bound only; zero samples produce an empty collection.
        The values are smoothing standard deviations, not explicit kernel sizes.
        See the [structure tensor parameters](https://scikit-image.org/docs/0.25.x/api/skimage.feature.html#skimage.feature.structure_tensor).

        Examples
        --------
        >>> import numpy as np
        >>> from acid.feature_extraction.measure_structure_tensor import MeasureStructureTensor
        >>> image = np.zeros((3, 3))
        >>> measurement = MeasureStructureTensor(image)
        >>> measurement.generate_sigma_collection(image, min_sigma=1, max_sigma=3)
        [(1, 1), (3, 3)]
        >>> measurement.generate_sigma_collection(image, min_sigma=(1, 2))
        [(1, 2)]
        """
        # if no indication is provided for min_sigma and max_sigma
        if min_sigma == None and max_sigma == None:
            # use a tuple the same length of image shape and size 1 per each element, if no axis is provided
            output_sigmas = [tuple([1 for d in image.shape])]

        # if only min_sigma is provided
        elif min_sigma != None and max_sigma == None:
            # if a single value is provided
            if isinstance(min_sigma, int) or isinstance(min_sigma, float):
                # use a tuple the same length of image shape and size min_sigma per each element, if no axis is provided
                output_sigmas = [tuple([min_sigma for d in image.shape])]

            # if an iterable is provided, use it as it is
            elif isinstance(min_sigma, list) or isinstance(min_sigma, tuple):
                # make sure that size provided by min_sigma matches the number of sizes of image
                assert len(min_sigma) == len(image.shape), (
                    "if the only parameter, min_sigma must have the same number of dimension of the image to process"
                )
                output_sigmas = [tuple(min_sigma)]

            else:
                print("min_sigma must be an int, a float, a tuple or a list")
                raise TypeError

        # if only max_sigma is provided
        elif min_sigma == None and max_sigma != None:
            # if a single value is provided
            if isinstance(max_sigma, int) or isinstance(max_sigma, float):
                # use a tuple the same length of image shape and size min_sigma per each element, if no axis is provided
                output_sigmas = [tuple([max_sigma for d in image.shape])]

            # if an iterable is provided, use it as it is
            elif isinstance(max_sigma, list) or isinstance(max_sigma, tuple):
                # make sure that size provided by max_sigma matches the number of sizes of image
                assert len(max_sigma) == len(image.shape), (
                    "if the only parameter, max_sigma must have the same number of dimension of the image to process"
                )

                output_sigmas = [tuple(max_sigma)]
            else:
                print("max_sigma must be an int, a float, a tuple or a list")
                raise TypeError

        # if both min_sigma ad max_sigma are provided
        else:
            # make sure that min_sigma and max_sigma are both single values or both iterables
            assert (
                (isinstance(min_sigma, int) or isinstance(min_sigma, float))
                and (isinstance(max_sigma, int) or isinstance(max_sigma, float))
            ) or (
                (isinstance(min_sigma, list) or isinstance(min_sigma, tuple))
                and (isinstance(max_sigma, list) or isinstance(max_sigma, tuple))
            ), (
                "min_sigma and max_sigma must either be both single numbers (int or float) or both iterables (tuple or list), but not mixed"
            )

            # if no num_sigma is provided
            if num_sigma == None:
                # if min_sigma and max_sigma are single numbers
                if (isinstance(min_sigma, int) or isinstance(min_sigma, float)) and (
                    isinstance(max_sigma, int) or isinstance(max_sigma, float)
                ):
                    assert min_sigma < max_sigma, (
                        "min_sigma must be smaller than max_sigma"
                    )

                    # use a tuple with the same length of image shape and size min_sigma per each element
                    # and a tuple with the same length of image shape and size max_sigma per each element
                    min_sigma_shape = tuple([min_sigma for d in image.shape])
                    max_sigma_shape = tuple([max_sigma for d in image.shape])
                    output_sigmas = [min_sigma_shape, max_sigma_shape]

                # if they are iterables
                else:
                    assert min_sigma != max_sigma, (
                        "min_sigma must be different than max_sigma"
                    )

                    assert len(min_sigma) == len(image.shape), (
                        "if iterables, min_sigma and max_sigma must have the same number of dimensions as the image to process"
                    )
                    assert len(max_sigma) == len(image.shape), (
                        "if iterables, min_sigma and max_sigma must have the same number of dimensions as the image to process"
                    )

                    # ensure that per each dimension, min_sigma is smaller or equal to max_sigma
                    for j, min_s in enumerate(min_sigma):
                        # ensure that per each dimension, min_sigma is smaller or equal to max_sigma
                        assert min_s <= max_sigma[j], (
                            f"min_sigma must be equal or smaller than max_sigma at position {j}"
                        )

                    output_sigmas = [tuple(min_sigma), tuple(max_sigma)]

            else:
                # if min_sigma and max_sigma are single numbers
                if (isinstance(min_sigma, int) or isinstance(min_sigma, float)) and (
                    isinstance(max_sigma, int) or isinstance(max_sigma, float)
                ):
                    assert min_sigma < max_sigma, (
                        "min_sigma must be smaller than max_sigma"
                    )

                    # create a linspace of sigmas
                    sigma_linspace = np.linspace(min_sigma, max_sigma, num_sigma)

                    # initialize the list containing the sigma values
                    output_sigmas = []

                    # iterate through the sigma linspace
                    for s in sigma_linspace:
                        # use a tuple with the same length of image shape and size s per each element
                        output_sigmas.append(tuple([s for i in image.shape]))

                else:
                    assert len(min_sigma) == len(max_sigma), (
                        "if iterables, min_sigma and max_sigma mus't have the same number of dimensions"
                    )
                    assert len(min_sigma) == len(image.shape), (
                        "if iterables, min_sigma and max_sigma must have the same number of dimensions as the image to process"
                    )
                    assert min_sigma != max_sigma, (
                        "min_sigma must be different than max_sigma"
                    )

                    # create a list to collect sigma' linspaces
                    sigma_collection_i = []

                    # iterate through the dimensions of the image
                    for i, d in enumerate(image.shape):
                        # ensure that per each dimension, min_sigma is smaller or equal to max_sigma
                        assert min_sigma[i] <= max_sigma[i], (
                            f"min_sigma must be equal or smaller than max_sigma at position {i}"
                        )

                        # create a linspace for the i-th dimension using the corresponding min and max sigma
                        sigma_collection_i.append(
                            np.linspace(min_sigma[i], max_sigma[i], num_sigma)
                        )

                    # transpose the collection of sigma linspaces and transform it into a list of lists
                    sigma_collection = list(map(list, zip(*sigma_collection_i)))
                    output_sigmas = sigma_collection

        return output_sigmas

    def measure_obj_struct_tensor_eigenval(
        self,
        label_image: np.array,
        min_sigma: int | float | tuple | list | None = None,
        max_sigma: int | float | tuple | list | None = None,
        num_sigma: int | float | None = None,
        axis: int | None = None,
        struct_tens_kwargs: dict | None = None,
        erosion_kwargs: dict | None = None,
        regionprops_kwargs: dict | None = None,
        erosion_warning: bool = True,
        renaming_kwargs: dict | None = None,
    ) -> pd.DataFrame:
        """Measure object eigenvalue statistics across smoothing scales and channels.

        Calculate structure tensor eigenvalues per pixel, erode the labels, and
        summarize the intensity distribution of each eigenvalue for each
        surviving object with `skimage.measure.regionprops_table`. The default
        statistics are mean, maximum, minimum, and standard deviation.

        Parameters
        ----------
        label_image : numpy.ndarray
            Integer labels identifying objects; zero denotes background. Match
            the spatial image shape, excluding the channel axis when present.
        min_sigma : int, float, tuple, list, or None, optional
            Lower Gaussian smoothing standard deviation, as a scalar for all
            spatial dimensions or one value per dimension. Default: `None`.
        max_sigma : int, float, tuple, list, or None, optional
            Upper smoothing standard deviation in the same form as `min_sigma`.
            Default: `None`.
        num_sigma : int or None, optional
            Number of equally spaced samples when both bounds are supplied.
            Default: `None`, which uses just the two bounds. Ignored when either
            bound is `None`. When used, pass an integer accepted by `numpy.linspace`;
            a float fails despite the signature's annotation.
        axis : int or None, optional
            Channel axis to process independently. Default: `None`, which treats
            all image axes as spatial. Match `label_image` to each channel's shape.
        struct_tens_kwargs : dict or None, optional
            Additional keyword arguments for `skimage.feature.structure_tensor`,
            excluding `sigma`. Default: `None`, interpreted as an empty dictionary.
            Specify scales with `min_sigma`, `max_sigma`, and `num_sigma`.
            The supplied dictionary receives `sigma` before each scale is
            measured. After success it retains the final scale; after a
            measurement failure it can retain the attempted scale. Reusing it
            unchanged raises the existing assertion against supplying `sigma`.
        erosion_kwargs : dict or None, optional
            Keyword arguments for `skimage.morphology.erosion`. Default: `None`,
            interpreted as `{'footprint': disk(9)}`. This footprint requires 2D
            spatial labels. For 3D labels, supply a matching footprint or `{}`
            to use the erosion function's default footprint.
        regionprops_kwargs : dict or None, optional
            Keyword arguments for `skimage.measure.regionprops_table`, including
            `properties` and `extra_properties`. Default: `None`, interpreted as
            `properties=['label', 'intensity_mean', 'intensity_max',
            'intensity_min', 'intensity_std']` and `separator='-'`. An explicit
            mapping must include `properties` containing `'label'`; omitted
            `separator` is filled with `'-'`. A supplied mapping does not inherit
            the default properties. Using `'_'` as separator prints a message
            because column names can become ambiguous.
        erosion_warning : bool, optional
            Whether to print a message when the number of unique label values
            changes after erosion. Default: `True`. The check does not compare
            label identities, and the displayed object counts are unreliable.
        renaming_kwargs : dict or None, optional
            Options for adding sigma indices to column names. Default: `None`,
            interpreted as `{'keep_column': 'label', 'measurement_pos': 0,
            'ch_pos': -1}`. An explicit mapping must include `keep_column`
            containing `'label'`. `measurement_pos` and `ch_pos` select measurement
            and channel fragments after splitting names on `ch_sep` (default
            `'-'`). `sigma_sep` defaults to `'_'`. Renaming rebuilds names from
            the selected fragments. Match `ch_sep` to the channel separator.
            Choose `ch_sep` so it does not also occur inside measurement or
            eigenvalue-pair names; otherwise, name components can be lost or
            columns duplicated.
            Column renaming occurs only when multiple scales are measured;
            `keep_column` is validated on every call. `sigma_str` is supplied
            internally.

        Returns
        -------
        glob_eigen_measurement : pandas.DataFrame
            One row per label surviving the first scale's erosion, a shared
            `label` column, and columns
            for every requested eigenvalue statistic, scale, and channel.
            For one scale and no channel axis, use
            `str_tens_eigv_{order}_{property}`. Eigenvalue order is one-based.
            With multiple scales, append a zero-based sigma index; with a channel
            axis, append a zero-based channel index last. For example,
            `str_tens_eigv_1_intensity_mean_0-1` identifies eigenvalue 1, scale
            index 0, and channel 1 with default separators. One scale has no sigma
            suffix. Sigma indices describe sampling order, not actual sigma values.

        Raises
        ------
        AssertionError
            If `sigma` is supplied in the tensor options, `'label'` is omitted
            from required properties or `keep_column`, image and label dimensions
            disagree, or smoothing bounds are incompatible.
        TypeError
            If a smoothing bound has an unsupported type, a used `num_sigma`
            is not an integer, or forwarded keyword arguments conflict.
        ValueError
            If no scales are measured, or tensor, erosion, or region-measurement
            arguments are incompatible.
        KeyError
            If an explicit options mapping omits required keys.
        RuntimeError
            If the erosion footprint dimensionality does not match `label_image`,
            including the default 2D footprint with 3D labels, or per-axis `sigma`
            is incompatible with the image after singleton axes are removed.

        Notes
        -----
        Erode the full label array before each measurement. See the
        [class Notes][acid.feature_extraction.measure_structure_tensor.MeasureStructureTensor]
        for the rationale, neighboring-label effects, and output-buffer behavior.

        Select scales with `generate_sigma_collection`: no bounds use unit
        standard deviations, one bound uses a single scale, and two bounds use
        the endpoints or `num_sigma` evenly spaced samples. Scalars apply to all
        spatial dimensions; sequences give one value per dimension. See the
        [scale-selection Notes][acid.feature_extraction.measure_structure_tensor.MeasureStructureTensor.generate_sigma_collection]
        for bound validation and zero/one-sample behavior.

        The final table is built by left merges on `label` in sampling order,
        retaining the first scale's rows and label order. Select other
        compatible statistics with `properties` or `extra_properties` in
        `regionprops_kwargs`. Configure separators consistently with
        `renaming_kwargs` when using multiple scales.

        Examples
        --------
        >>> import numpy as np
        >>> from acid.feature_extraction.measure_structure_tensor import (
        ...     MeasureStructureTensor,
        ... )
        >>> image = np.arange(9, dtype=float).reshape(3, 3)
        >>> channels = np.stack([image, image * 2], axis=-1)
        >>> labels = np.ones((3, 3), dtype=np.int64)
        >>> table = MeasureStructureTensor(channels).measure_obj_struct_tensor_eigenval(
        ...     labels, min_sigma=1, max_sigma=2, axis=-1,
        ...     erosion_kwargs={}, erosion_warning=False,
        ...     regionprops_kwargs={"properties": ["label", "intensity_mean"],
        ...                         "separator": ":"},
        ...     renaming_kwargs={"keep_column": ("label",), "ch_sep": ":",
        ...                      "sigma_sep": "~"},
        ... )
        >>> "str_tens_eigv_1_intensity_mean~0:1" in table.columns
        True
        """
        # set default kwargs
        if struct_tens_kwargs is None:
            struct_tens_kwargs = {}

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

        if renaming_kwargs is None:
            renaming_kwargs = {
                "keep_column": ("label"),
                "measurement_pos": 0,
                "ch_pos": -1,
            }

        # ensure that 'sigma' is not passed to struct_tens_kwargs
        assert "sigma" not in struct_tens_kwargs, (
            "sigma can't be passed to struct_tens_kwargs. Use min_sigma, max_sigma and num_sigma instead"
        )

        # ensure that 'label is in rename_kwargs['keep_column']
        assert "label" in renaming_kwargs["keep_column"], (
            "'label' must be in renaming_kwargs['keep_column']"
        )

        if "separator" in regionprops_kwargs:
            if regionprops_kwargs["separator"] == "_":
                print(
                    "WARNING: using '_' as separator for regionprops can lead to ambiguous column names and potential error when renaming columns"
                )
        else:
            regionprops_kwargs = (
                regionprops_kwargs.copy()
            )  # to avoid modifying the input dictionary
            regionprops_kwargs["separator"] = "-"

        # check that 'label' is in regionprops_kwargs['properties']
        if "properties" in regionprops_kwargs:
            assert "label" in regionprops_kwargs["properties"], (
                "'label' must be in regionprops_kwargs['properties']"
            )

        # unstack image if axis is provided
        if axis != None:
            unstacked_image = [
                np.moveaxis(a, axis, -1)[..., 0]
                for a in np.split(
                    self.image, indices_or_sections=self.image.shape[axis], axis=axis
                )
            ]

            assert len(unstacked_image[0].shape) == len(label_image.shape), (
                "if axis is provided, the sub-image and label_image must have the same number of dimensions"
            )

            # generate a collection of sigmas
            sigma_collection = self.generate_sigma_collection(
                image=unstacked_image[0],
                min_sigma=min_sigma,
                max_sigma=max_sigma,
                num_sigma=num_sigma,
            )

        else:
            assert len(self.image.shape) == len(label_image.shape), (
                "if no axis is provided, image and label_image must have the same number of dimensions"
            )

            sigma_collection = self.generate_sigma_collection(
                image=self.image,
                min_sigma=min_sigma,
                max_sigma=max_sigma,
                num_sigma=num_sigma,
            )

        # initialize a collection list
        glob_eigen_measurement_list = []

        # iterate through the sigma collection
        for sigma in sigma_collection:
            # add sigma to struct_tens_kwargs
            struct_tens_kwargs["sigma"] = sigma
            sigma_eigen_measurement = (
                self.measure_obj_struct_tensor_eigenval_single_sigma(
                    label_image=label_image,
                    axis=axis,
                    struct_tens_kwargs=struct_tens_kwargs,
                    erosion_kwargs=erosion_kwargs,
                    regionprops_kwargs=regionprops_kwargs,
                    erosion_warning=erosion_warning,
                )
            )

            glob_eigen_measurement_list.append(sigma_eigen_measurement)

        # if only a single sigma was measured, return the measurements for the sigma
        if len(glob_eigen_measurement_list) == 1:
            return glob_eigen_measurement_list[0]

        # add sigmas to column names if more than a measurement was performed
        elif len(glob_eigen_measurement_list) > 1:
            # rename columns
            def rename_sigma_columns(
                measurement_df: pd.DataFrame,
                ch_sep: str | None = None,
                sigma_sep: str | None = None,
                sigma_str: str | None = None,
                keep_column: tuple | None = ("label"),
                measurement_pos: int = 0,
                ch_pos: int = -1,
            ) -> pd.DataFrame:
                """Insert a sigma index before an optional channel suffix.

                Parameters
                ----------
                measurement_df : pandas.DataFrame
                    Table to rename.
                ch_sep : str or None, optional
                    Channel separator. Default: `None`, interpreted as `'-'`.
                sigma_sep : str or None, optional
                    Sigma separator. Default: `None`, interpreted as `'_'`.
                sigma_str : str or None, optional
                    Sigma index text. Default: `None`, interpreted as `'s0'`.
                keep_column : tuple or None, optional
                    Names to preserve. Default: `'label'`. If `None`, preserve all names.
                measurement_pos : int, optional
                    Position of the measurement after splitting on `ch_sep`. Default: `0`.
                ch_pos : int, optional
                    Position of the channel after splitting on `ch_sep`. Default: `-1`.

                Returns
                -------
                measurement_df : pandas.DataFrame
                    Renamed table; the input column names are unchanged.
                """
                # set default renaming variables
                if ch_sep is None:
                    ch_sep = "-"

                if sigma_sep is None:
                    sigma_sep = "_"

                if sigma_str is None:
                    sigma_str = "s0"

                # intialize a mapper
                column_mapper = {}

                # iterate through the columns
                for col in measurement_df.columns:
                    # avoid renaming of certain columns
                    if keep_column != None and col not in keep_column:
                        # split column name - NOTE: this should lead to no split in case no axis is passed
                        col_split = col.split(ch_sep)

                        # reform column with channel if a channel was present, otherwise without channel
                        if len(col_split) > 1:
                            new_col = f"{col_split[measurement_pos]}{sigma_sep}{sigma_str}{ch_sep}{col_split[ch_pos]}"
                        else:
                            new_col = (
                                f"{col_split[measurement_pos]}{sigma_sep}{sigma_str}"
                            )

                        column_mapper[col] = new_col

                    else:
                        column_mapper[col] = col

                # rename columns
                measurement_df = measurement_df.rename(columns=column_mapper)
                return measurement_df

            # select the first measurement and rename it's columns - keep 'label' column name intact
            sigma_eigen_measurement_0 = rename_sigma_columns(
                glob_eigen_measurement_list[0], sigma_str="0", **renaming_kwargs
            )

            # copy the first measurement to the global list
            glob_eigen_measurement = sigma_eigen_measurement_0.copy()

            # rename columns for all subsequent measurements - merge dataframes
            for i, measurement in enumerate(glob_eigen_measurement_list[1:], start=1):
                sigma_eigen_measurement_i = rename_sigma_columns(
                    measurement, sigma_str=f"{i}", **renaming_kwargs
                )

                sigma_eigen_measurement = glob_eigen_measurement.merge(
                    sigma_eigen_measurement_i, on="label", how="left", copy=True
                )

                glob_eigen_measurement = sigma_eigen_measurement.copy()

            return glob_eigen_measurement

        else:
            raise ValueError(
                "no measurement was performed. Check min_sigma, max_sigma and num_sigma values"
            )

    def measure_object_anisotropy(
        self,
        label_image: np.array,
        min_sigma: int | float | tuple | list | None = None,
        max_sigma: int | float | tuple | list | None = None,
        num_sigma: int | float | None = None,
        axis: int | None = None,
        erosion_kwargs: dict | None = None,
        regionprops_kwargs: dict | None = None,
        eigen_ratio_kwargs: dict | None = None,
        erosion_warning: bool = True,
        renaming_kwargs: dict | None = None,
    ) -> pd.DataFrame:
        """Measure object anisotropy across smoothing scales and channels.

        Calculate structure tensor eigenvalues per pixel, calculate ratios
        between higher- and lower-ranked eigenvalues, erode the labels, and
        summarize the ratio maps for each surviving object with
        `skimage.measure.regionprops_table`. The default statistics are mean,
        maximum, minimum, and standard deviation. Statistics of per-pixel ratios
        differ from ratios of statistics returned by
        `measure_obj_struct_tensor_eigenval`.

        Parameters
        ----------
        label_image : numpy.ndarray
            Integer labels identifying objects; zero denotes background. Match
            the spatial image shape, excluding the channel axis when present.
        min_sigma : int, float, tuple, list, or None, optional
            Lower Gaussian smoothing standard deviation, as a scalar for all
            spatial dimensions or one value per dimension. Default: `None`.
        max_sigma : int, float, tuple, list, or None, optional
            Upper smoothing standard deviation in the same form as `min_sigma`.
            Default: `None`.
        num_sigma : int or None, optional
            Number of equally spaced samples when both bounds are supplied.
            Default: `None`, which uses just the two bounds. Ignored when either
            bound is `None`. When used, pass an integer accepted by `numpy.linspace`;
            a float fails despite the signature's annotation.
        axis : int or None, optional
            Channel axis to process independently. Default: `None`, which treats
            all image axes as spatial. Match `label_image` to each channel's shape.
        erosion_kwargs : dict or None, optional
            Keyword arguments for `skimage.morphology.erosion`. Default: `None`,
            interpreted as `{'footprint': disk(9)}`. This footprint requires 2D
            spatial labels. For 3D labels, supply a matching footprint or `{}`
            to use the erosion function's default footprint.
        regionprops_kwargs : dict or None, optional
            Keyword arguments for `skimage.measure.regionprops_table`, including
            `properties` and `extra_properties`. Default: `None`, interpreted as
            `properties=['label', 'intensity_mean', 'intensity_max',
            'intensity_min', 'intensity_std']` and `separator='-'`. An explicit
            mapping must include `properties` containing `'label'` when
            `axis=None`. With a channel axis, omitted `properties` uses the table
            function's defaults (`'label'` and `'bbox'`) rather than ACID's
            intensity measurements. Any supplied `properties` must include
            `'label'`. Omitted `separator` is filled with `'-'`. Using `'_'` as
            separator prints a message because column names can become ambiguous.
        eigen_ratio_kwargs : dict or None, optional
            Options for `structure_tensor_eigenval_ratio`. Default: `None`,
            interpreted as `{'eps': 1.e-6, 'sep': '_'}`. Pass tensor options under
            `'kwargs'`, for example `{'kwargs': {'mode': 'reflect'}}`, excluding
            `sigma`. Missing `kwargs` and `eps` are filled with `{}` and `1.e-6`.
            Use positive `eps` for consistent single-channel behavior; zero is
            explicitly rejected here. Do not supply `concat_axis` or
            `return_eigen_pairs`. Supply `sep` when eigenvalue-pair naming needs it.
            The outer mapping is copied. A supplied nested `kwargs` mapping
            remains shared and receives `sigma` before each scale is measured.
            After success it retains the final scale; after a measurement
            failure it can retain the attempted scale. Reusing that mapping
            unchanged raises the existing assertion against supplying `sigma`.
            If `kwargs` is absent, a new nested dictionary is created without
            modifying the caller's mapping.
        erosion_warning : bool, optional
            Whether to print a message when the number of unique label values
            changes after erosion. Default: `True`. The check does not compare
            label identities, and the displayed object counts are unreliable.
        renaming_kwargs : dict or None, optional
            Options for adding sigma indices to column names. Default: `None`,
            interpreted as `{'keep_column': 'label', 'measurement_pos': 0,
            'ch_pos': -1}`. An explicit mapping must include `keep_column`
            containing `'label'`. `measurement_pos` and `ch_pos` select measurement
            and channel fragments after splitting names on `ch_sep` (default
            `'-'`). `sigma_sep` defaults to `'_'`. Renaming rebuilds names from
            the selected fragments. Match `ch_sep` to the channel separator.
            Choose `ch_sep` so it does not also occur inside measurement or
            eigenvalue-pair names; otherwise, name components can be lost or
            columns duplicated.
            Column renaming occurs only when multiple scales are measured;
            `keep_column` is validated on every call. `sigma_str` is supplied
            internally.

        Returns
        -------
        glob_eigen_ratio_measurement : pandas.DataFrame
            One row per label surviving the first scale's erosion, a shared
            `label` column, and columns
            for every requested ratio statistic, scale, and channel. Prefix
            measurement names with `anisotropy`. For 3D spatial images, append
            one-based numerator/denominator indices when pair-name substitution
            succeeds; otherwise, retain the ratio-map index. A 2D image has one
            ratio and no pair suffix. Append a zero-based sigma index only for multiple
            scales, followed by a zero-based channel index when `axis` is supplied.
            For example, `anisotropy_intensity_mean_1_2_0-1` identifies eigenvalue
            pair (1, 2), scale index 0, and channel 1 with default separators.
            Use sigma indices rather than actual values because scales may be
            floats or per-axis sequences.
            These intensity-statistic naming examples assume the default
            properties. Custom properties, including inherited table defaults,
            can produce non-intensity columns such as bounding-box measurements.

        Raises
        ------
        AssertionError
            If `sigma` is supplied in the tensor options, `'label'` is omitted
            from required properties or `keep_column`, image and label dimensions
            disagree, smoothing bounds are incompatible, or `eps` is zero (or negative
            when the single-channel helper validates it).
        TypeError
            If a smoothing bound has an unsupported type, a used `num_sigma`
            is not an integer, or forwarded keyword arguments conflict.
        ValueError
            If no scales are measured, or tensor, erosion, or region-measurement
            arguments are incompatible.
        KeyError
            If an explicit options mapping omits required keys.
        RuntimeError
            If the erosion footprint dimensionality does not match `label_image`,
            including the default 2D footprint with 3D labels, or per-axis `sigma`
            is incompatible with the image after singleton axes are removed.

        Notes
        -----
        Erode the full label array before each measurement. See the
        [class Notes][acid.feature_extraction.measure_structure_tensor.MeasureStructureTensor]
        for the rationale, neighboring-label effects, and output-buffer behavior.

        Select scales with `generate_sigma_collection`: no bounds use unit
        standard deviations, one bound uses a single scale, and two bounds use
        the endpoints or `num_sigma` evenly spaced samples. Scalars apply to all
        spatial dimensions; sequences give one value per dimension. See the
        [scale-selection Notes][acid.feature_extraction.measure_structure_tensor.MeasureStructureTensor.generate_sigma_collection]
        for bound validation and zero/one-sample behavior.

        Compute each ratio as `eigenvalue_i / (eigenvalue_j + eps)`. See
        [ratio interpretation and pair ordering][acid.feature_extraction.measure_structure_tensor.MeasureStructureTensor.structure_tensor_eigenval_ratio]
        for the scientific explanation and complete pairing example.

        Left merges on `label` in sampling order retain the first scale's
        rows and label order. Use `properties` and `extra_properties`
        for other compatible statistics. Keep `renaming_kwargs['ch_sep']`
        consistent with `regionprops_kwargs['separator']`; the multichannel
        helper uses a fixed `'_'` before eigenvalue-pair names.

        The naming routine can interpret numeric suffixes of non-intensity
        properties as ratio-map indices. For example, bounding-box coordinate
        names can acquire eigenvalue-pair suffixes while their values remain
        coordinates. Measure those properties separately when preserving their
        component names matters.

        Examples
        --------
        >>> import numpy as np
        >>> from acid.feature_extraction.measure_structure_tensor import (
        ...     MeasureStructureTensor,
        ... )
        >>> image = np.arange(27, dtype=float).reshape(3, 3, 3)
        >>> channels = np.stack([image, image * 2], axis=-1)
        >>> labels = np.ones((3, 3, 3), dtype=np.int64)
        >>> table = MeasureStructureTensor(channels).measure_object_anisotropy(
        ...     labels, min_sigma=1, max_sigma=2, axis=-1,
        ...     erosion_kwargs={}, erosion_warning=False,
        ...     regionprops_kwargs={"properties": ["label", "intensity_mean"],
        ...                         "separator": ":"},
        ...     renaming_kwargs={"keep_column": ("label",), "ch_sep": ":",
        ...                      "sigma_sep": "~"},
        ... )
        >>> "anisotropy_intensity_mean_1_2~0:1" in table.columns
        True
        """
        # set default kwargs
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

        if eigen_ratio_kwargs is None:
            eigen_ratio_kwargs = {"eps": 1.0e-6, "sep": "_"}

        if renaming_kwargs is None:
            renaming_kwargs: dict = {
                "keep_column": ("label"),
                "measurement_pos": 0,
                "ch_pos": -1,
            }

        eigen_ratio_kwargs = (
            eigen_ratio_kwargs.copy()
        )  # to avoid modifying the input dictionary

        # ensure that 'sigma' is not passed to eigen_ratio_kwargs['kwargs']
        if "kwargs" in eigen_ratio_kwargs:
            assert "sigma" not in eigen_ratio_kwargs["kwargs"], (
                "sigma can't be passed to eigen_ratio_kwargs['kwargs']. Use min_sigma, max_sigma and num_sigma instead"
            )
        else:
            eigen_ratio_kwargs["kwargs"] = {}

        # ensure that 'label is in rename_kwargs['keep_column']
        assert "label" in renaming_kwargs["keep_column"], (
            "'label' must be in renaming_kwargs['keep_column']"
        )

        if "separator" in regionprops_kwargs:
            if regionprops_kwargs["separator"] == "_":
                print(
                    "WARNING: using '_' as separator for regionprops can lead to ambiguous column names and potential error when renaming columns"
                )
        else:
            regionprops_kwargs = (
                regionprops_kwargs.copy()
            )  # to avoid modifying the input dictionary
            regionprops_kwargs["separator"] = "-"

        # check that 'label' is in regionprops_kwargs['properties']
        if "properties" in regionprops_kwargs:
            assert "label" in regionprops_kwargs["properties"], (
                "'label' must be in regionprops_kwargs['properties']"
            )

        # ensure that no division by 0 is present
        if "eps" in eigen_ratio_kwargs:
            assert eigen_ratio_kwargs["eps"] != 0, "eps must be different than 0"
        else:
            eigen_ratio_kwargs["eps"] = 1.0e-6

        # unstack image if axis is provided
        if axis != None:
            unstacked_image = [
                np.moveaxis(a, axis, -1)[..., 0]
                for a in np.split(
                    self.image, indices_or_sections=self.image.shape[axis], axis=axis
                )
            ]

            assert len(unstacked_image[0].shape) == len(label_image.shape), (
                "if axis is provided, the sub-image and label_image must have the same number of dimensions"
            )

            # generate a collection of sigmas
            sigma_collection = self.generate_sigma_collection(
                image=unstacked_image[0],
                min_sigma=min_sigma,
                max_sigma=max_sigma,
                num_sigma=num_sigma,
            )

        else:
            assert len(self.image.shape) == len(label_image.shape), (
                "if no axis is provided, image and label_image must have the same number of dimensions"
            )

            # generate a collection of sigmas
            sigma_collection = self.generate_sigma_collection(
                image=self.image,
                min_sigma=min_sigma,
                max_sigma=max_sigma,
                num_sigma=num_sigma,
            )

        # initialize a collection list
        glob_eigen_ratio_list = []

        # iterate through the sigma collection
        for sigma in sigma_collection:
            # add sigma to eigen_ratio_kwargs['kwargs']
            eigen_ratio_kwargs["kwargs"]["sigma"] = sigma

            # measure the anisotropy for the current sigma
            sigma_eigen_ratio = self.measure_object_anisotropy_single_sigma(
                label_image=label_image,
                axis=axis,
                erosion_kwargs=erosion_kwargs,
                regionprops_kwargs=regionprops_kwargs,
                eigen_ratio_kwargs=eigen_ratio_kwargs,
                erosion_warning=erosion_warning,
            )

            # collect results
            glob_eigen_ratio_list.append(sigma_eigen_ratio)

        # if only a single sigma was measured, return the measurements for the sigma
        if len(glob_eigen_ratio_list) == 1:
            return glob_eigen_ratio_list[0]

        # add sigmas to column names if more than a measurement was performed
        elif len(glob_eigen_ratio_list) > 1:
            # rename columns
            def rename_sigma_columns(
                measurement_df: pd.DataFrame,
                ch_sep: str | None = None,
                sigma_sep: str | None = None,
                sigma_str: str | None = None,
                keep_column: tuple | None = ("label"),
                measurement_pos: int = 0,
                ch_pos: int = -1,
            ) -> pd.DataFrame:
                """Insert a sigma index before an optional channel suffix.

                Parameters
                ----------
                measurement_df : pandas.DataFrame
                    Table to rename.
                ch_sep : str or None, optional
                    Channel separator. Default: `None`, interpreted as `'-'`.
                sigma_sep : str or None, optional
                    Sigma separator. Default: `None`, interpreted as `'_'`.
                sigma_str : str or None, optional
                    Sigma index text. Default: `None`, interpreted as `'s0'`.
                keep_column : tuple or None, optional
                    Names to preserve. Default: `'label'`. If `None`, preserve all names.
                measurement_pos : int, optional
                    Position of the measurement after splitting on `ch_sep`. Default: `0`.
                ch_pos : int, optional
                    Position of the channel after splitting on `ch_sep`. Default: `-1`.

                Returns
                -------
                measurement_df : pandas.DataFrame
                    Renamed table; the input column names are unchanged.
                """
                # set default renaming variables
                if ch_sep is None:
                    ch_sep = "-"

                if sigma_sep is None:
                    sigma_sep = "_"

                if sigma_str is None:
                    sigma_str = "s0"

                # intialize a mapper
                column_mapper = {}

                # iterate through the columns
                for col in measurement_df.columns:
                    # avoid renaming of certain columns
                    if keep_column != None and col not in keep_column:
                        # split column name - NOTE: this should lead to no split in case no axis is passed
                        col_split = col.split(ch_sep)

                        # reform column with channel if a channel was present, otherwise without channel
                        if len(col_split) > 1:
                            new_col = f"{col_split[measurement_pos]}{sigma_sep}{sigma_str}{ch_sep}{col_split[ch_pos]}"
                        else:
                            new_col = (
                                f"{col_split[measurement_pos]}{sigma_sep}{sigma_str}"
                            )

                        column_mapper[col] = new_col
                    else:
                        column_mapper[col] = col

                # rename columns
                measurement_df = measurement_df.rename(columns=column_mapper)
                return measurement_df

            # select the first measurement and rename it's columns - keep 'label' column name intact
            sigma_eigen_ratio_measurement_0 = rename_sigma_columns(
                glob_eigen_ratio_list[0], sigma_str="0", **renaming_kwargs
            )

            # copy the first measurement to the global list
            glob_eigen_ratio_measurement = sigma_eigen_ratio_measurement_0.copy()

            # rename columns for all subsequent measurements - merge dataframes
            for i, ratio_measurement in enumerate(glob_eigen_ratio_list[1:], start=1):
                sigma_eigen_ratio_measurement_i = rename_sigma_columns(
                    ratio_measurement, sigma_str=f"{i}", **renaming_kwargs
                )

                sigma_eigen_ratio_measurement = glob_eigen_ratio_measurement.merge(
                    sigma_eigen_ratio_measurement_i, on="label", how="left", copy=True
                )

                glob_eigen_ratio_measurement = sigma_eigen_ratio_measurement.copy()

            return glob_eigen_ratio_measurement

        else:
            raise ValueError(
                "no measurement was performed. Check min_sigma, max_sigma and num_sigma values"
            )
