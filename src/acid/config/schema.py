"""Define the type and path contracts used by the configuration loader.

``FIELD_TYPES`` maps a setting's final key to its allowed exact Python types;
the same contract applies wherever that key occurs in the configuration.
Unlisted leaf settings must be strings. The loader handles two exceptions
separately: keys ending in ``_kwargs`` accept a mapping or ``None`` without
validating the mapping's contents, and ``axes`` accepts an integer, a list of
integers, or ``None``. Booleans do not count as integers or numbers.

``PATH_FIELDS`` lists full, dotted setting names whose relative values the
loader anchors to the workspace before resolving configuration references.
The settings and their defaults are defined in ``default.yaml``; this module
declares validation types and path locations, not default values.

Examples:
    >>> from acid.config import schema
    >>> schema.FIELD_TYPES["channel_axis"] == (int,)
    True
    >>> "shared.paths.extracted_fov_dir" in schema.PATH_FIELDS
    True
"""

# Explicit field contracts; all other declared leaf fields contain text.
INTEGER_FIELDS = {
    "actin_position",
    "axis_calc_bg",
    "background_function_strategy",
    "channel",
    "channel_axis",
    "concanavalin_position",
    "experiment_index",
    "filename_date_position",
    "flag_value",
    "med_filter_concactin_merge",
    "med_filter_nucleus",
    "median_size",
    "n_workers",
    "nucleus_position",
    "ok_value",
    "order",
    "random_state",
    "test",
    "train",
    "validation",
}
NUMBER_FIELDS = {
    "ball_radius",
    "cellprob_threshold",
    "diameter",
    "downsampling_factor",
    "epsilon",
    "flow_threshold",
    "gau_smooth",
    "max_clip_value",
    "min_clip_value",
    "null_value",
    "offset",
    "range",
    "sample_fraction",
    "sigma",
    "test_fraction",
    "value",
}
BOOLEAN_FIELDS = {
    "anti_aliasing",
    "clip_corrected_image",
    "median_smooth",
    "offset_background",
    "preserve_range",
    "sample_df",
    "save_avg_background_function_image",
    "save_csv_index",
    "save_graphs",
    "save_imagej_compatible",
    "verbose",
    "verbose_calc_bg",
}
LIST_FIELDS = {
    "channels",
    "condition_1_bitinfo",
    "condition_2_bitinfo",
    "imaging_hours_bitinfo",
    "infectious_organism_bitinfo",
    "well_bitinfo",
    "normalize",
    "polynomial_order_x",
    "polynomial_order_y",
    "white_background",
    "mean_over_std_highpass_thresholds",
    "mean_over_std_lowpass_thresholds",
    "bottom_percentile_fraction_highpass_thresholds",
    "bottom_percentile_fraction_lowpass_thresholds",
}
MAPPING_FIELDS = {
    "acquisitions",
    "background_correction",
    "background_function_calculation",
    "background_function_selection",
    "concat_kwargs",
    "dataframe_columns",
    "dataset_split",
    "dataset_splitting",
    "experiment",
    "experiment_directory_selection",
    "feature_extraction",
    "features_saving",
    "field_of_view_extraction",
    "file_selection",
    "graphs_saving",
    "image_metadata",
    "image_saving",
    "labels",
    "mean_over_std",
    "metadata",
    "naming",
    "object_segmentation",
    "paths",
    "plate_layout",
    "processing",
    "project_identity",
    "quality_control",
    "ravel_kwargs",
    "sample_kwargs",
    "saving",
    "shared",
    "skewness",
    "visualization",
}

# Exact scalar/container types; axes have an additional element-type check.
FIELD_TYPES: dict[str, tuple[type, ...]] = {
    **dict.fromkeys(MAPPING_FIELDS, (dict,)),
    **dict.fromkeys(INTEGER_FIELDS, (int,)),
    **dict.fromkeys(NUMBER_FIELDS, (int, float)),
    **dict.fromkeys(BOOLEAN_FIELDS, (bool,)),
    **dict.fromkeys(LIST_FIELDS, (list,)),
    "include": (str, list, type(None)),
    "exclude": (str, list, type(None)),
    "created": (str, int, type(None)),
    "dtype": (str, type(None)),
    "output_dtype": (str, type(None)),
    "mask": (list, type(None)),
    "max_clip_value": (int, float, type(None)),
}


PATH_FIELDS = (
    "shared.output_root",
    "shared.paths.raw_acquisitions_dir",
    "shared.paths.extracted_fov_dir",
    "shared.paths.background_functions_dir",
    "shared.paths.corrected_fov_dir",
    "shared.paths.segmentation_masks_dir",
    "shared.paths.feature_tables_dir",
    "shared.paths.metadata_dir",
    "shared.paths.quality_control_reports_dir",
    "shared.paths.background_function_reports_dir",
    "shared.paths.background_correction_reports_dir",
    "field_of_view_extraction.acquisitions.directory",
    "field_of_view_extraction.image_saving.directory",
    "field_of_view_extraction.metadata.directory",
    "dataset_splitting.metadata.directory",
    "dataset_splitting.plate_layout.directory",
    "quality_control.metadata.directory",
    "quality_control.processing.fov_directory",
    "quality_control.graphs_saving.graph_saving_directory",
    "background_function_calculation.metadata.directory",
    "background_function_calculation.processing.fov_directory",
    "background_function_calculation.image_saving.directory",
    "background_function_calculation.image_saving.average_background_directory",
    "background_correction.background_function_selection.directory",
    "background_correction.metadata.directory",
    "background_correction.image_saving.directory",
    "background_correction.graphs_saving.graph_saving_directory",
    "object_segmentation.metadata.directory",
    "feature_extraction.metadata.directory",
)
