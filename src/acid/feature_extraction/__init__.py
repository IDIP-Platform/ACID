"""Extract per-object intensity, texture, and structural features.

Notes:
-----
Modules:

- [default_regionprops.py][acid.feature_extraction.default_regionprops]: List the standard region properties measured per object.
- [extra_regionprops.py][acid.feature_extraction.extra_regionprops]: List custom region property measurements.
- [graycoprops_compiled.py][acid.feature_extraction.graycoprops_compiled]: Compute properties from gray-level co-occurrence matrices.
- [measure_haralick.py][acid.feature_extraction.measure_haralick]: Measure Haralick texture features in images and labeled objects.
- [measure_hessian_matrix.py][acid.feature_extraction.measure_hessian_matrix]: Measure Hessian eigenvalue features for labeled objects.
- [measure_intensity_correlation.py][acid.feature_extraction.measure_intensity_correlation]: Measure inter-channel intensity correlations within labeled objects.
- [measure_object_instensity.py][acid.feature_extraction.measure_object_instensity]: Measure intensity distributions and integrated intensity within objects.
- [measure_structure_tensor.py][acid.feature_extraction.measure_structure_tensor]: Measure structure-tensor eigenvalue features for labeled objects.
- [pipeline.py][acid.feature_extraction.pipeline]: Run the feature extraction processing stage.
"""

__all__ = [
    "default_regionprops",
    "extra_regionprops",
    "measure_haralick",
    "measure_hessian_matrix",
    "measure_intensity_correlation",
    "measure_object_intensity",
    "measure_structure_tensor",
]
