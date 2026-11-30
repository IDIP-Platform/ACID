"""Extract fields of view and metadata, correct backgrounds, and transform images.

Subpackages:

- [acid.image_processing.background][acid.image_processing.background]: Compute, load, and apply background correction functions.

Modules:

- [calculate_background_function.py][acid.image_processing.calculate_background_function]: Estimate background functions for image correction.
- [correct_background.py][acid.image_processing.correct_background]: Correct image backgrounds using a background function.
- [extract_metadata.py][acid.image_processing.extract_metadata]: Extract acquisition and image metadata.
- [filter_image.py][acid.image_processing.filter_image]: Filter images with configurable numerical operations.
- [fov_extraction.py][acid.image_processing.fov_extraction]: Extract fields of view and record their image metadata.
- [make_imagej_metadata.py][acid.image_processing.make_imagej_metadata]: Prepare ImageJ-compatible image metadata.
- [name_metadata.py][acid.image_processing.name_metadata]: Extract experimental metadata from acquisition filenames.
- [rescale_intensity.py][acid.image_processing.rescale_intensity]: Rescale image intensity values.
- [resize_image.py][acid.image_processing.resize_image]: Resize image arrays.
- [save_metadata.py][acid.image_processing.save_metadata]: Save XML metadata elements and strings.
- [segmentation_preprocessing.py][acid.image_processing.segmentation_preprocessing]: Prepare microscopy channels for segmentation.
"""

all = [
    "extract_metadata",
    "make_imagej_metadata",
    "name_metadata",
    "save_metadata",
    "calculate_background_function",
    "apply_illumination_correction",
    "correct_background",
    "filter_image",
    "resize_image",
    "segmentation_preprocessing",
    "rescale_intensity",
    "fov_extraction",
    "background",
]
