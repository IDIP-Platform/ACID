import math
import numpy as np
import pandas as pd
from skimage.feature import multiscale_basic_features
from skimage.morphology import erosion, disk
from skimage.measure import regionprops_table


class MeasureHessianMatrix:
    def __init__(self, image: np.array):
        self.image = image

    # def default_sigma_num(x:float,y:float,factor:float) -> int:
    #     """
    #     Calculates the number of hessian matrix - transformed images which are returned by skimage.feature.multiscale_basic_features
    #     (https://scikit-image.org/docs/0.25.x/api/skimage.feature.html#skimage.feature.multiscale_basic_features) when None is passed
    #     to num_sigma.

    #     Inputs:
    #     - x. float. The value passed to sigma_min in skimage.feature.multiscale_basic_features
    #     - y. float. The value passed to sigma_max in skimage.feature.multiscale_basic_features
    #     - factor. float. The number of dimensions of the image passed to skimage.feature.multiscale_basic_features

    #     Ouptut: int. The number of hessian-matrix-eigenvalues calculated by skimage.feature.multiscale_basic_features for the input
    #     image, when num_sigma=None. In other words, the number of 'texture' features which are calculated by
    #     skimage.feature.multiscale_basic_features.
    #     """
    #     val= 1+ math.floor(math.log2(y/x))
    #     if y<=2*x:
    #         return 1*factor
    #     return val*factor

    def measure_obj_hessian_matrix_eigenval(
        self,
        label_image: np.array,
        sigma_min: float = 1,
        sigma_max: float = 1,
        num_sigma: int | None = None,
        axis: int | None = None,
        mbf_kwargs: dict | None = None,
        erosion_kwargs: dict | None = None,
        regionprops_kwargs: dict | None = None,
        erosion_warning: bool = True,
        h_eigenval_position: int = -1,
        sep: str | None = None,
    ) -> pd.DataFrame:
        """Measure Hessian eigenvalue statistics for labeled objects.

        Compute Hessian eigenvalue images from `self.image` at the requested
        scales, erode `label_image`, and summarize each eigenvalue image
        within the remaining labeled regions.

        Parameters
        ----------
        label_image : numpy.ndarray
            Supply an integer label image with `0` for background and
            positive values for objects. Match the spatial shape of
            `self.image`, excluding the channel axis when `axis` is set.
        sigma_min : float, optional
            Set the smallest Gaussian scale passed to
            `multiscale_basic_features`. Default: `1`.
        sigma_max : float, optional
            Set the largest Gaussian scale passed to
            `multiscale_basic_features`. Default: `1`.
        num_sigma : int or None, optional
            Set the number of scales between `sigma_min` and `sigma_max`.
            With `None`, let `multiscale_basic_features` choose the count.
            Default: `None`.
        axis : int or None, optional
            Identify the channel axis of `self.image`. With `None`, treat
            every image axis as spatial. Default: `None`.
        mbf_kwargs : dict or None, optional
            Pass additional keyword arguments to
            `multiscale_basic_features`, such as `workers`. With `None`,
            pass no extras. Do not include `image`, `sigma_min`,
            `sigma_max`, `num_sigma`, `channel_axis`, `intensity`, `edges`,
            or `texture`; the method supplies those arguments.
        erosion_kwargs : dict or None, optional
            Pass keyword arguments to `skimage.morphology.erosion` for
            `label_image`. With `None`, use `{"footprint": disk(9)}`.
            Supply a footprint matching the spatial dimensions for
            non-2D images.
        regionprops_kwargs : dict or None, optional
            Pass keyword arguments to `skimage.measure.regionprops_table`.
            With `None`, measure `label`, `intensity_mean`,
            `intensity_max`, `intensity_min`, and `intensity_std`, using
            `"-"` as the separator. When a supplied mapping lacks
            `separator`, insert `"-"`. Use `extra_properties` here for
            additional region measurements.
        erosion_warning : bool, optional
            Print a warning if erosion changes the number of unique
            label values. Default: `True`.
        h_eigenval_position : int, optional
            Keep the Hessian eigenvalue axis at `-1`. The method asserts
            this value. Default: `-1`.
        sep : str or None, optional
            Separate the Hessian, eigenvalue, property, and sigma parts
            of output column names. With `None`, use `"_"`. Require a
            different value from `regionprops_kwargs["separator"]`.

        Returns
        -------
        h_eigen_measurement : pandas.DataFrame
            Return one row per label retained after erosion. With the
            default properties, include `label` and the mean, maximum,
            minimum, and standard deviation of each eigenvalue image.
            Name intensity columns with one-based eigenvalue numbers;
            append zero-based sigma indices when multiple scales are
            measured and zero-based channel indices when multiple
            channels are present. For example, with the default
            separators, use `hessian_eigv_1_intensity_mean_0-1` for the
            first eigenvalue at the first scale in the second channel.
            Leave columns without a regionprops separator unchanged.

        Raises
        ------
        AssertionError
            Raise if `mbf_kwargs` contains a reserved argument, if
            `h_eigenval_position` is not `-1`, if the two separators
            match, or if the computed feature count is inconsistent.
        KeyError
            Raise if a column suffix from `regionprops_table` does not
            match a computed eigenvalue index.
        RuntimeError
            Propagate an erosion footprint whose dimensions do not
            match `label_image`.
        TypeError
            Propagate unsupported keyword arguments forwarded through
            `mbf_kwargs`, `erosion_kwargs`, or `regionprops_kwargs`.
        ValueError
            Propagate invalid axes, image shapes, or scales rejected by
            NumPy or scikit-image.

        Notes
        -----
        Request only Hessian texture features from
        [`multiscale_basic_features`](https://scikit-image.org/docs/0.26.x/api/skimage.feature.html#skimage.feature.multiscale_basic_features)
        by setting `intensity=False`, `edges=False`, and `texture=True`.
        Measure their regional statistics with
        [`regionprops_table`](https://scikit-image.org/docs/0.26.x/api/skimage.measure.html#skimage.measure.regionprops_table).

        Erode integer labels with the supplied footprint before measuring.
        The default `disk(9)` footprint is two-dimensional and may remove
        small objects. The `erosion_warning` check compares only the
        counts of unique labels; it does not check label identities.

        Treat any supplied `axis` as channels; the method does not detect
        time axes. Avoid `"_"` as the regionprops `separator`: the method
        prints a warning, and splitting column names on that value can
        produce incorrect names. It also interprets any indexed
        `regionprops_table` column as an eigenvalue measurement, so
        multidimensional non-intensity properties may be misnamed or
        raise `KeyError`.

        Examples
        --------
        >>> import numpy as np
        >>> from acid.feature_extraction.measure_hessian_matrix import (
        ...     MeasureHessianMatrix,
        ... )
        >>> image = np.arange(25, dtype=np.uint8).reshape(5, 5)
        >>> label_image = np.ones((5, 5), dtype=np.uint8)
        >>> measurer = MeasureHessianMatrix(image)
        >>> h_eigen_measurement = measurer.measure_obj_hessian_matrix_eigenval(
        ...     label_image,
        ...     num_sigma=1,
        ...     erosion_kwargs={"footprint": np.ones((1, 1), dtype=bool)},
        ...     mbf_kwargs={"workers": 1},
        ... )
        >>> h_eigen_measurement.shape
        (1, 9)
        >>> h_eigen_measurement["label"].tolist()
        [1]
        >>> "hessian_eigv_1_intensity_mean" in h_eigen_measurement
        True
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
                    # mapper[i]=f"hessian{eigv}eigen{eigv}{sep}{si_gma}{regionprops_kwargs['separator']}{ch}"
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
