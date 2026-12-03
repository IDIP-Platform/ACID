"""Extract per-object features from every segmented field of view.

This module is the feature-extraction stage (`part6` notebook). For each
processed metadata row it loads the background-corrected field of view and
its segmentation mask, smooths the image, drops objects touching the image
edge, measures region properties plus Hessian and structure-tensor eigenvalue
features, saves one CSV per field of view and returns one result record
(see `acid.utils.row_processing`).

Most functions take the `feature_extraction` configuration section;
`paths` refers to `shared.paths`. Each helper describes the keys it reads.

Notes
-----
The stage expects fixed-sample images with no time axis. It uses the
configured channel axis without inspecting named TIFF axes or explicitly
checking for a time axis.
"""

import logging
from collections.abc import Hashable
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import DictConfig
from scipy.ndimage import gaussian_filter
from skimage.measure import regionprops_table

from acid.feature_extraction.default_regionprops import default_regionpros_props
from acid.feature_extraction.extra_regionprops import regionpros_extra_props
from acid.feature_extraction.measure_hessian_matrix import MeasureHessianMatrix
from acid.feature_extraction.measure_structure_tensor import MeasureStructureTensor
from acid.io.image_loading import load_field_of_view, load_segmentation_mask
from acid.utils.label_image_utils import exclude_label_on_edge
from acid.utils.metadata.rows import get_required_filename
from acid.utils.row_processing import (
    make_failure_result,
    make_success_result,
    process_rows,
    update_metadata_with_results,
)

# ---- Setting built-in logging
logger = logging.getLogger(__name__)

#: Keys of `feature_extraction.metadata.dataframe_columns` whose values are the
#: metadata columns written by this stage, in output order.
FEATURE_METADATA_COLUMN_CONFIG_KEYS = (
    "metadata_df_date_clm_name",
    "metadata_df_file_name_clm_name",
    "metadata_df_method_clm_name",
)


# ----------------------------------------------------------
# ---------------  PUBLIC INTERFACE  -----------------------
# ----------------------------------------------------------


def get_feature_metadata_columns(dataframe_columns: DictConfig) -> list[str]:
    """Return the metadata column names written by feature extraction.

    Parameters
    ----------
    dataframe_columns : omegaconf.DictConfig
        The `feature_extraction.metadata.dataframe_columns` section. Read the
        keys listed in `FEATURE_METADATA_COLUMN_CONFIG_KEYS`.

    Returns
    -------
    column_names : list of str
        Column names for the extraction date, feature table file name and
        preprocessing description, in that order.
    """
    return [dataframe_columns[key] for key in FEATURE_METADATA_COLUMN_CONFIG_KEYS]


def preprocess_field_of_view(
    field_of_view: np.ndarray, config: DictConfig
) -> np.ndarray:
    """Prepare a field of view for `skimage.measure.regionprops_table`.

    Move the channel axis to the last position, the layout `regionprops`
    expects for multichannel intensity images, and apply a Gaussian filter.

    Parameters
    ----------
    field_of_view : numpy.ndarray
        Background-corrected field of view, e.g. `(channels, y, x)`.
    config : omegaconf.DictConfig
        The whole `feature_extraction` section. Read `processing.channel_axis`,
        `processing.sigma` and `processing.axes`. The filter axes refer to the
        array after the channel axis has been moved last. With the default
        `processing.axes=-1`, the filter smooths across channels, not across
        pixels. The default `processing.sigma` is `3`.

    Returns
    -------
    preprocessed : numpy.ndarray
        Smoothed image with channels last, e.g. `(y, x, channels)`, in the dtype
        of `field_of_view`. The input is not modified.

    Examples
    --------
    >>> import numpy as np
    >>> from omegaconf import OmegaConf
    >>> from acid.feature_extraction.pipeline import preprocess_field_of_view
    >>> config = OmegaConf.create({"processing": {
    ...     "channel_axis": 0, "sigma": 3, "axes": -1,
    ... }})
    >>> image = np.zeros((3, 5, 5), dtype=float)
    >>> image[0, 2, 2] = 1.0
    >>> preprocessed = preprocess_field_of_view(image, config)
    >>> preprocessed.shape
    (5, 5, 3)
    >>> bool(np.all(preprocessed[2, 2] > 0))
    True
    >>> int(np.count_nonzero(preprocessed))
    3
    """
    preprocessed = np.moveaxis(field_of_view, config.processing.channel_axis, -1)

    return gaussian_filter(
        preprocessed,
        sigma=config.processing.sigma,
        axes=config.processing.axes,
    )


def preprocess_segmentation_mask(segmentation: np.ndarray) -> np.ndarray:
    """Remove segmented objects that touch the image edge.

    Edge objects may be cut off by the field-of-view border, biasing their
    shape and intensity features.

    Parameters
    ----------
    segmentation : numpy.ndarray
        Label mask, usually `(y, x)`; `0` is background.

    Returns
    -------
    label_image : numpy.ndarray
        Copy of the mask with edge-touching labels set to `0`; the input is
        not modified. Remove an entire label if any of its pixels lies on the
        first or last index of any axis. Remaining labels are not renumbered.
    """
    return exclude_label_on_edge(segmentation)


def extract_regionprops_features(
    label_image: np.ndarray,
    intensity_image: np.ndarray,
    properties: list[str],
    extra_properties: list,
) -> pd.DataFrame:
    """Measure standard and custom region properties of every object.

    Parameters
    ----------
    label_image : numpy.ndarray
        Label mask, `(y, x)`; `0` is background and positive labels identify
        objects.
    intensity_image : numpy.ndarray
        Image with channels last, `(y, x, c)`, usually from
        `preprocess_field_of_view`. Its spatial shape must match `label_image`.
    properties : list of str
        `regionprops` property names, usually from `default_regionpros_props`.
        Include `"label"` so tables can be merged. Pass the requested properties
        directly to `skimage.measure.regionprops_table`.
    extra_properties : list of callable
        Custom property functions, usually from `regionpros_extra_props`.

    Returns
    -------
    regionprops_features_df : pandas.DataFrame
        One row per positive label. Multichannel intensity properties have
        channel-index suffixes, e.g. `intensity_mean-0`.
    """
    return pd.DataFrame(
        regionprops_table(
            label_image,
            intensity_image=intensity_image,
            properties=properties,
            extra_properties=extra_properties,
        )
    )


def extract_hessian_features(
    label_image: np.ndarray, intensity_image: np.ndarray
) -> pd.DataFrame:
    """Measure Hessian-matrix eigenvalue statistics of every object.

    Use `MeasureHessianMatrix` with its defaults: compute eigenvalues per
    channel and summarize their mean, maximum, minimum and standard deviation
    inside each object after eroding the label mask with a disk of radius 9.
    This footprint can remove small or thin objects, which then get no row.
    There is no universal object-width cutoff for grayscale label erosion.
    See `MeasureHessianMatrix` for intensity scaling and
    `MeasureHessianMatrix.measure_obj_hessian_matrix_eigenval` for grayscale
    erosion and neighboring-label effects.

    Parameters
    ----------
    label_image : numpy.ndarray
        Label mask, `(y, x)`; `0` is background.
    intensity_image : numpy.ndarray
        Image with channels last, `(y, x, c)`, with the same spatial shape as
        `label_image`.

    Returns
    -------
    hessian_features_df : pandas.DataFrame
        One row per remaining positive label, with a `label` column. With
        multiple channels, columns include `hessian_eigv_1_intensity_mean-0`.
        A single-channel image omits the channel suffix.
    """
    hessian_measurer = MeasureHessianMatrix(intensity_image)

    return hessian_measurer.measure_obj_hessian_matrix_eigenval(
        label_image=label_image,
        axis=-1,
    )


def extract_structure_tensor_features(
    label_image: np.ndarray, intensity_image: np.ndarray
) -> pd.DataFrame:
    """Measure structure-tensor eigenvalue statistics of every object.

    Use `MeasureStructureTensor` with its defaults: compute eigenvalues per
    channel and summarize their mean, maximum, minimum and standard deviation
    inside each object after eroding the mask. As with `extract_hessian_features`,
    small objects can vanish in the radius-9 erosion and get no row. See the
    Notes of `MeasureStructureTensor` for neighboring-label effects.

    Parameters
    ----------
    label_image : numpy.ndarray
        Label mask, `(y, x)`; `0` is background.
    intensity_image : numpy.ndarray
        Image with channels last, `(y, x, c)`, with the same spatial shape as
        `label_image`.

    Returns
    -------
    structure_tensor_features_df : pandas.DataFrame
        One row per remaining positive label, with a `label` column and columns
        such as `str_tens_eigv_1_intensity_mean-0`. The explicit channel axis
        adds a channel suffix even for a single-channel image.
    """
    structure_tensor_measurer = MeasureStructureTensor(intensity_image)

    return structure_tensor_measurer.measure_obj_struct_tensor_eigenval(
        label_image=label_image,
        axis=-1,
    )


def merge_feature_tables(
    regionprops_features_df: pd.DataFrame,
    hessian_features: pd.DataFrame,
    structure_tensor_features: pd.DataFrame,
) -> pd.DataFrame:
    """Merge the per-object feature tables on the `label` column.

    Right-join region properties to Hessian features, then right-join that
    result to structure-tensor features. Retain all structure-tensor rows;
    missing measurements from the earlier join become `NaN`. A label can
    therefore survive without a matching Hessian row. All three tables must
    include `label`.

    Parameters
    ----------
    regionprops_features_df : pandas.DataFrame
        Output of `extract_regionprops_features`.
    hessian_features : pandas.DataFrame
        Output of `extract_hessian_features`.
    structure_tensor_features : pandas.DataFrame
        Output of `extract_structure_tensor_features`.

    Returns
    -------
    merged_features : pandas.DataFrame
        Merged feature table. With unique labels, return one row per
        structure-tensor label in that table's order. Duplicate labels can
        multiply rows through the joins.

    Examples
    --------
    >>> import pandas as pd
    >>> from acid.feature_extraction.pipeline import merge_feature_tables
    >>> regionprops = pd.DataFrame({"label": [1, 2], "area": [10, 20]})
    >>> hessian = pd.DataFrame({"label": [1], "h": [0.5]})
    >>> tensor = pd.DataFrame({"label": [2, 1], "t": [0.2, 0.1]})
    >>> features = merge_feature_tables(regionprops, hessian, tensor)
    >>> features["label"].tolist()
    [2, 1]
    >>> bool(features.set_index("label").loc[2, ["area", "h"]].isna().all())
    True
    """
    merged_features = regionprops_features_df.merge(
        hessian_features,
        on="label",
        how="right",
    )

    return merged_features.merge(
        structure_tensor_features,
        on="label",
        how="right",
    )


def make_features_output_filename(field_of_view_file: str, config: DictConfig) -> str:
    """Create the file name of the feature table of one field of view.

    Remove the OME suffix only when it matches the end of `field_of_view_file`,
    then append the output suffix. For example, `a_bg.ome.tif` becomes
    `a_bg.csv` with the default configuration. Directory components are preserved.

    Parameters
    ----------
    field_of_view_file : str
        File name of the corrected field of view.
    config : omegaconf.DictConfig
        The whole `feature_extraction` section. Read `features_saving.ome_suffix`
        and `features_saving.output_suffix`.

    Returns
    -------
    output_filename : str
        Feature table file name, retaining any directory components supplied
        in `field_of_view_file`.

    Examples
    --------
    >>> from omegaconf import OmegaConf
    >>> from acid.feature_extraction.pipeline import make_features_output_filename
    >>> config = OmegaConf.create({"features_saving": {
    ...     "ome_suffix": ".ome.tif", "output_suffix": ".csv",
    ... }})
    >>> make_features_output_filename("nested/a_bg.ome.tif", config)
    'nested/a_bg.csv'
    >>> make_features_output_filename("a_bg.ome.tif.bak", config)
    'a_bg.ome.tif.bak.csv'
    """
    stem = str(field_of_view_file).removesuffix(config.features_saving.ome_suffix)

    return f"{stem}{config.features_saving.output_suffix}"


def save_features_dataframe(
    features_df: pd.DataFrame,
    output_filename: str,
    config: DictConfig,
    output_directory: str | Path,
) -> Path:
    """Save the feature table of one field of view as CSV.

    Create the output file's parent directories and overwrite an existing file
    at the same path.

    Parameters
    ----------
    features_df : pandas.DataFrame
        Merged feature table, usually from `merge_feature_tables`.
    output_filename : str
        File name, usually from `make_features_output_filename`. Join relative
        names to `output_directory`; an absolute name overrides that directory.
    config : omegaconf.DictConfig
        The whole `feature_extraction` section. Read
        `features_saving.save_csv_index`.
    output_directory : str or pathlib.Path
        Target directory, usually `shared.paths.feature_tables_dir`.

    Returns
    -------
    output_path : pathlib.Path
        Path of the written CSV file, which can be relative.

    Examples
    --------
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> import pandas as pd
    >>> from omegaconf import OmegaConf
    >>> from acid.feature_extraction.pipeline import save_features_dataframe
    >>> config = OmegaConf.create({"features_saving": {"save_csv_index": False}})
    >>> with TemporaryDirectory() as directory:
    ...     path = save_features_dataframe(
    ...         pd.DataFrame({"label": [1], "area": [4]}), "features.csv", config,
    ...         output_directory=Path(directory) / "tables",
    ...     )
    ...     saved = pd.read_csv(path).to_dict("records")
    >>> path.name, saved
    ('features.csv', [{'label': 1, 'area': 4}])
    """
    output_path = Path(output_directory) / output_filename
    output_path.parent.mkdir(parents=True, exist_ok=True)

    features_df.to_csv(
        output_path,
        index=config.features_saving.save_csv_index,
    )

    return output_path


def make_feature_success_result(
    row_index: Hashable,
    field_of_view_file: str,
    segmentation_file: str,
    output_file: str,
    config: DictConfig,
) -> dict:
    """Build the result record of one field of view whose features were saved.

    Parameters
    ----------
    row_index : collections.abc.Hashable
        Index of the row in the metadata dataframe.
    field_of_view_file : str
        File name of the corrected field of view.
    segmentation_file : str
        File name of the segmentation mask; store it under the extra key
        `segmentation_file`.
    output_file : str
        File name of the saved feature table.
    config : omegaconf.DictConfig
        The whole `feature_extraction` section. Read output column names from
        `metadata.dataframe_columns` using `FEATURE_METADATA_COLUMN_CONFIG_KEYS`,
        plus `metadata.dataframe_columns.metadata_df_meta_date_format` and
        `metadata.dataframe_columns.preprocessing_steps`.

    Returns
    -------
    result : dict
        Success record (see `acid.utils.row_processing`) with the extraction
        date, feature table file name and preprocessing description in the
        configured metadata columns. Include `row_index`, `input_file`,
        `segmentation_file`, `output_file`, `success=True`, and `None` for
        `stage`, `error_type` and `error_message`.

    Notes
    -----
    Format the timezone-aware local system date/time using the configured date
    format. Formats containing `%z` or `%Z` include the local timezone information.
    Copy the configured `preprocessing_steps` text verbatim into the method
    column.
    """
    columns = config.metadata.dataframe_columns

    return make_success_result(
        row_index=row_index,
        input_file=field_of_view_file,
        output_file=output_file,
        metadata_values={
            columns.metadata_df_date_clm_name: datetime.now()
            .astimezone()
            .strftime(columns.metadata_df_meta_date_format),
            columns.metadata_df_file_name_clm_name: output_file,
            columns.metadata_df_method_clm_name: columns.preprocessing_steps,
        },
        segmentation_file=segmentation_file,
    )


def extract_features_for_fov(
    row_index: Hashable,
    metadata_row: pd.Series,
    config: DictConfig,
    properties: list[str],
    extra_properties: list,
    paths: DictConfig,
) -> dict:
    """Extract and save the per-object features of one field of view.

    Read the field-of-view and mask file names from the row, load both, smooth
    the image (`preprocess_field_of_view`), drop edge objects
    (`preprocess_segmentation_mask`), measure region properties, Hessian and
    structure-tensor features, merge them, and save the table as CSV.
    Processing errors propagate to the caller; `extract_features_batch`
    converts per-row exceptions into failure records.

    Parameters
    ----------
    row_index : collections.abc.Hashable
        Index of the row in the metadata dataframe.
    metadata_row : pandas.Series
        The row. Read file names from the columns named by
        `metadata.dataframe_columns.fov_column_name` and
        `metadata.dataframe_columns.segmentation_column_name` in `config`.
    config : omegaconf.DictConfig
        The whole `feature_extraction` section. Read `metadata.dataframe_columns`,
        `processing` and `features_saving` through the helpers described above.
    properties : list of str
        `regionprops` property names; include `"label"` for the table joins.
    extra_properties : list of callable
        Custom `regionprops` property functions.
    paths : omegaconf.DictConfig
        The `shared.paths` section. Read `corrected_fov_dir`,
        `segmentation_masks_dir` and `feature_tables_dir`.

    Returns
    -------
    result : dict
        Success record from `make_feature_success_result` after saving the CSV.

    Raises
    ------
    ValueError
        If a required file name is missing or empty in the row.
    OSError
        If the field of view or mask cannot be read, or the CSV cannot be written.
    """
    logger.info("---------    ---------")

    # 1. Extract the filename from the row
    field_of_view_file = get_required_filename(
        metadata_row=metadata_row,
        column_name=config.metadata.dataframe_columns.fov_column_name,
    )
    logger.info(f"Field of view filename: {field_of_view_file}")

    # 2. Load the field of view
    field_of_view = load_field_of_view(field_of_view_file, paths.corrected_fov_dir)
    logger.info(f"Working on {field_of_view_file}")

    # 3. Extract the filename from the row
    segmentation_file = get_required_filename(
        metadata_row=metadata_row,
        column_name=config.metadata.dataframe_columns.segmentation_column_name,
    )
    logger.info(f"Mask filename: {segmentation_file}")

    # 4. Load segmentation mask
    segmentation = load_segmentation_mask(
        segmentation_file, paths.segmentation_masks_dir
    )
    logger.info(f"Fetched segmentation file: {segmentation_file}")

    # 5. Preprocess field of view
    preprocessed = preprocess_field_of_view(field_of_view, config)
    logger.info(f"preprocessed fov: {preprocessed.shape}")

    # 6. Preprocess segmentation mask
    label_image = preprocess_segmentation_mask(segmentation)
    logger.info(f"preprocessed label_image: {label_image.shape}")

    # 7. Extract region proposed features
    regionprops_features_df = extract_regionprops_features(
        label_image=label_image,
        intensity_image=preprocessed,
        properties=properties,
        extra_properties=extra_properties,
    )
    logger.info(
        "Region properties features\t | Objects: %d | Features: %d",
        regionprops_features_df.shape[0],
        regionprops_features_df.shape[1],
    )

    # 8. Extract Hessian features
    hessian_features_df = extract_hessian_features(
        label_image=label_image,
        intensity_image=preprocessed,
    )
    logger.info(
        "Hessian features\t\t | Objects: %d | Features: %d",
        hessian_features_df.shape[0],
        hessian_features_df.shape[1],
    )

    # 9. Extract structure tensor features
    structure_tensor_features_df = extract_structure_tensor_features(
        label_image=label_image,
        intensity_image=preprocessed,
    )
    logger.info(
        "Structure tensor features\t | Objects: %d | Features: %d",
        structure_tensor_features_df.shape[0],
        structure_tensor_features_df.shape[1],
    )

    # 10. Merging all features into a single dataframe
    merged_features = merge_feature_tables(
        regionprops_features_df, hessian_features_df, structure_tensor_features_df
    )
    logger.debug("Merged features shape: %s", merged_features.shape)
    logger.info("Feature extraction finished!")

    # 11. Save metadata file with features
    output_filename = make_features_output_filename(field_of_view_file, config)

    output_path = save_features_dataframe(
        features_df=merged_features,
        output_filename=output_filename,
        config=config,
        output_directory=paths.feature_tables_dir,
    )
    logger.info(f"Output file: {output_path}")

    return make_feature_success_result(
        row_index=row_index,
        field_of_view_file=field_of_view_file,
        segmentation_file=segmentation_file,
        output_file=output_filename,
        config=config,
    )


def extract_features_batch(
    metadata_df: pd.DataFrame,
    config: DictConfig,
    paths: DictConfig,
    max_rows: int | None = None,
) -> list[dict]:
    """Extract features for rows of the metadata dataframe.

    Use `default_regionpros_props` and `regionpros_extra_props` for the region
    properties. An exception in `extract_features_for_fov` is logged and
    converted to a failure record with `stage="extract_features_for_fov"`, so
    one bad file does not stop the remaining rows. Setup errors and errors
    constructing a failure record propagate and stop the batch.

    Parameters
    ----------
    metadata_df : pandas.DataFrame
        Rows to process, usually the segmentation output metadata. Process rows
        in index order; use a unique index to identify individual rows.
    config : omegaconf.DictConfig
        The whole `feature_extraction` section. Read
        `metadata.dataframe_columns`, and pass the configuration to
        `extract_features_for_fov` for image processing and saving.
    paths : omegaconf.DictConfig
        The `shared.paths` section, passed to `extract_features_for_fov`.
    max_rows : int or None, optional
        Limit processing using `metadata_df.index[:max_rows]`, e.g. for a quick
        test run. With `None`, process all rows; `0` processes none. Negative
        values omit rows from the end. Default: `None`.

    Returns
    -------
    results : list of dict
        One result record per processed row, in index order. Each record also
        has `segmentation_file`. Failed rows have the feature metadata columns
        set to `metadata.dataframe_columns.null_value` from `config`.
    """
    columns = config.metadata.dataframe_columns
    properties = default_regionpros_props()
    extra_properties = regionpros_extra_props()

    def process_row(row_index: Hashable, metadata_row: pd.Series) -> dict:
        """Process one metadata row and build a success or failure record."""
        try:
            return extract_features_for_fov(
                row_index=row_index,
                metadata_row=metadata_row,
                config=config,
                properties=properties,
                extra_properties=extra_properties,
                paths=paths,
            )
        except Exception as error:
            logger.exception("Feature extraction failed for row %s", row_index)
            return make_failure_result(
                row_index=row_index,
                input_file=metadata_row.get(columns.fov_column_name),
                error=error,
                metadata_columns=get_feature_metadata_columns(columns),
                null_value=columns.null_value,
                stage="extract_features_for_fov",
                segmentation_file=metadata_row.get(columns.segmentation_column_name),
            )

    return process_rows(
        metadata_df, process_row, description="Extracting features", max_rows=max_rows
    )


def update_metadata_with_feature_results(
    metadata_df: pd.DataFrame,
    results: list[dict],
    dataframe_columns: DictConfig,
    copy_dataframe: bool = True,
) -> pd.DataFrame:
    """Write feature-extraction results into the metadata dataframe.

    Match results to metadata rows by `row_index`. For nonempty results, add
    missing feature columns and cast all feature columns to `object` dtype.
    Unprocessed rows receive `pandas.NA` only in newly added columns; existing
    feature values in those rows are preserved.

    Parameters
    ----------
    metadata_df : pandas.DataFrame
        Metadata whose rows were processed. Use a unique index to identify
        individual rows.
    results : list of dict
        Output of `extract_features_batch`. Each record should contain
        `row_index` and the feature columns named by `dataframe_columns`.
    dataframe_columns : omegaconf.DictConfig
        The `feature_extraction.metadata.dataframe_columns` section. Read the
        keys listed in `FEATURE_METADATA_COLUMN_CONFIG_KEYS`.
    copy_dataframe : bool, optional
        Whether to copy the input before processing. Default: `True`. With
        empty `results`, `False` returns the original object. With nonempty
        `results`, a new DataFrame is returned with either setting.

    Returns
    -------
    updated_metadata : pandas.DataFrame
        Metadata with the feature columns filled from `results`, including the
        configured failure values for failed rows. The input is not modified.
        Empty results add no columns and preserve dtypes, returning the input
        or a copy according to `copy_dataframe`.

    Raises
    ------
    KeyError
        If `row_index` or a required feature column is absent from the assembled
        result table, or a result index is not present in `metadata_df`.

    Notes
    -----
    Feature columns are checked across the assembled result table. If one
    record omits a column supplied by another record, the omitted value becomes
    `NaN`. With a unique metadata index, repeated results for one `row_index`
    are applied in input order; the last result wins.

    Examples
    --------
    >>> import pandas as pd
    >>> from omegaconf import OmegaConf
    >>> from acid.feature_extraction.pipeline import update_metadata_with_feature_results
    >>> columns = OmegaConf.create({
    ...     "metadata_df_date_clm_name": "date",
    ...     "metadata_df_file_name_clm_name": "file",
    ...     "metadata_df_method_clm_name": "method",
    ... })
    >>> metadata = pd.DataFrame({"file": ["before.csv", "keep.csv"]}, index=[10, 20])
    >>> results = [{"row_index": 10, "date": "2026-01-01",
    ...             "file": "new.csv", "method": "configured"}]
    >>> updated = update_metadata_with_feature_results(metadata, results, columns)
    >>> updated.loc[10, "file"], updated.loc[20, "file"]
    ('new.csv', 'keep.csv')
    >>> bool(updated.loc[20, ["date", "method"]].isna().all())
    True
    >>> metadata.loc[10, "file"]
    'before.csv'
    """
    return update_metadata_with_results(
        metadata_df,
        results,
        get_feature_metadata_columns(dataframe_columns),
        copy_dataframe=copy_dataframe,
    )
