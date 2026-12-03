| Python file (`src` relative) | Detected docstring style | Ruff findings | Refactorization status |
|---|---|---:|---|
| `acid/__init__.py` | NumPy | 0 | Implemented |
| `acid/config/__init__.py` | NumPy | 0 | Implemented |
| `acid/config/loader.py` | NumPy | 0 | Implemented |
| `acid/config/schema.py` | NumPy | 0 | Implemented |
| `acid/config/snapshot.py` | NumPy | 0 | Implemented |
| `acid/data_preparation/__init__.py` | NumPy | 0 | Implemented |
| `acid/data_preparation/configured_split.py` | NumPy | 0 | Implemented |
| `acid/data_preparation/format_str.py` | NumPy | 0 | Implemented |
| `acid/data_preparation/map_category.py` | NumPy | 0 | Implemented |
| `acid/data_preparation/train_test_split.py` | NumPy | 0 | Implemented |
| `acid/feature_extraction/__init__.py` | NumPy | 0 | Implemented |
| `acid/feature_extraction/default_regionprops.py` | NumPy | 0 | Implemented |
| `acid/feature_extraction/extra_regionprops.py` | NumPy | 0 | Implemented |
| `acid/feature_extraction/graycoprops_compiled.py` | NumPy | 0 | Implemented |
| `acid/feature_extraction/measure_haralick.py` | NumPy | 0 | Implemented |
| `acid/feature_extraction/measure_hessian_matrix.py` | Hybrid | 11 | Implemented |
| `acid/feature_extraction/measure_intensity_correlation.py` | Google | 6 | Not implemented |
| `acid/feature_extraction/measure_object_instensity.py` | Simple | 16 | Not implemented |
| `acid/feature_extraction/measure_structure_tensor.py` | NumPy | 29 (0 docstring findings) | Issues 1–8 verified: class/method contracts, ratio descriptions, sigma behavior and terminology, regionprops_table arguments, erosion messages, full-label erosion/footprint errors, and dimensionality claims; remaining review pending |
| `acid/feature_extraction/pipeline.py` | Google | 0 | Not implemented |
| `acid/image_measurement/__init__.py` | Simple | 0 | Not implemented |
| `acid/image_measurement/measure_glob_image_stat.py` | NumPy | 5 | Not implemented |
| `acid/image_measurement/measure_local_image_stat.py` | NumPy | 34 | Not implemented |
| `acid/image_processing/__init__.py` | Simple | 0 | Not implemented |
| `acid/image_processing/background/__init__.py` | Simple | 0 | Not implemented |
| `acid/image_processing/background/apply_background_correction.py` | Google | 1 | Not implemented |
| `acid/image_processing/background/compute_background_function.py` | Google | 0 | Not implemented |
| `acid/image_processing/background/load_background_function.py` | Simple | 3 | Not implemented |
| `acid/image_processing/calculate_background_function.py` | NumPy | 14 | Not implemented |
| `acid/image_processing/correct_background.py` | Simple | 3 | Not implemented |
| `acid/image_processing/extract_metadata.py` | Simple | 8 | Not implemented |
| `acid/image_processing/filter_image.py` | None | 3 | Not implemented |
| `acid/image_processing/fov_extraction.py` | Google | 0 | Not implemented |
| `acid/image_processing/make_imagej_metadata.py` | None | 2 | Not implemented |
| `acid/image_processing/name_metadata.py` | None | 4 | Not implemented |
| `acid/image_processing/rescale_intensity.py` | Simple | 4 | Not implemented |
| `acid/image_processing/resize_image.py` | Simple | 4 | Not implemented |
| `acid/image_processing/save_metadata.py` | None | 4 | Not implemented |
| `acid/image_processing/segmentation_preprocessing.py` | Google | 0 | Not implemented |
| `acid/image_quality_control/__init__.py` | Simple | 0 | Not implemented |
| `acid/image_quality_control/display_qc.py` | Google | 4 | Not implemented |
| `acid/image_quality_control/flag_column.py` | NumPy | 8 | Not implemented |
| `acid/image_quality_control/fov_quality.py` | Google | 0 | Not implemented |
| `acid/image_quality_control/local_qc.py` | None | 2 | Not implemented |
| `acid/image_quality_control/measure_blur_effect.py` | Simple | 2 | Not implemented |
| `acid/image_quality_control/measure_laplacian_var.py` | Google | 4 | Not implemented |
| `acid/image_quality_control/measure_mean_over_std.py` | Google | 4 | Not implemented |
| `acid/image_quality_control/measure_percentil_fraction_stat.py` | NumPy | 1 | Not implemented |
| `acid/image_quality_control/measure_percentile_fraction.py` | Simple | 5 | Not implemented |
| `acid/image_quality_control/measure_plls.py` | NumPy | 5 | Not implemented |
| `acid/image_quality_control/test_compute_plls.py` | NumPy | 3 | Not implemented |
| `acid/image_quality_control/test_measure_percentile_fraction.py` | NumPy | 5 | Not implemented |
| `acid/image_visualization/__init__.py` | Simple | 0 | Not implemented |
| `acid/image_visualization/display_illumination_correction.py` | NumPy | 2 | Not implemented |
| `acid/io/__init__.py` | Simple | 0 | Not implemented |
| `acid/io/image_loading.py` | Google | 0 | Not implemented |
| `acid/pipeline/__init__.py` | Simple | 0 | Not implemented |
| `acid/pipeline/__main__.py` | None | 1 | Not implemented |
| `acid/pipeline/cli.py` | Google | 0 | Not implemented |
| `acid/pipeline/fov_jobs.py` | Google | 0 | Not implemented |
| `acid/pipeline/merge_jobs.py` | Google | 0 | Not implemented |
| `acid/pipeline/records.py` | Google | 0 | Not implemented |
| `acid/segmentation/__init__.py` | Simple | 0 | Not implemented |
| `acid/segmentation/base.py` | Simple | 2 | Not implemented |
| `acid/segmentation/models/__init__.py` | Simple | 0 | Not implemented |
| `acid/segmentation/models/cellpose.py` | None | 4 | Not implemented |
| `acid/segmentation/pipeline.py` | Google | 0 | Not implemented |
| `acid/segmentation/registry.py` | None | 2 | Not implemented |
| `acid/utils/__init__.py` | Simple | 0 | Not implemented |
| `acid/utils/filesystem/__init__.py` | Simple | 0 | Not implemented |
| `acid/utils/filesystem/filesystem.py` | Google | 0 | Not implemented |
| `acid/utils/fov_axis_utils.py` | Google | 5 | Not implemented |
| `acid/utils/get_defaults.py` | Google | 9 | Not implemented |
| `acid/utils/label_image_utils.py` | Mixed | 21 | Not implemented |
| `acid/utils/listdirNHF.py` | Simple | 5 | Not implemented |
| `acid/utils/metadata/__init__.py` | Simple | 0 | Not implemented |
| `acid/utils/metadata/filtering.py` | Google | 1 | Not implemented |
| `acid/utils/metadata/loading.py` | Google | 1 | Not implemented |
| `acid/utils/metadata/rows.py` | Google | 0 | Not implemented |
| `acid/utils/metadata/saving.py` | Google | 0 | Not implemented |
| `acid/utils/miscellaneous_utils.py` | Google | 2 | Not implemented |
| `acid/utils/mksubdir.py` | Simple | 8 | Not implemented |
| `acid/utils/natural_image.py` | Simple | 3 | Not implemented |
| `acid/utils/open_image.py` | Simple | 5 | Not implemented |
| `acid/utils/row_processing.py` | Google | 0 | Not implemented |
| `acid/utils/save_image.py` | Simple | 2 | Not implemented |
| `acid/utils/str_utils.py` | NumPy | 6 | Not implemented |
| `main.py` | Simple | 0 | Not implemented |
