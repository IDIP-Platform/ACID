"""Handle files, metadata, axes, labels, strings, and processing records.

Subpackages:

- [acid.utils.filesystem][acid.utils.filesystem]: Select filesystem inputs using naming and date conventions.
- [acid.utils.metadata][acid.utils.metadata]: Load, filter, update, and save metadata tables.

Modules:

- [fov_axis_utils.py][acid.utils.fov_axis_utils]: Interpret field-of-view axis metadata.
- [get_defaults.py][acid.utils.get_defaults]: Choose default files using modification times or filename dates.
- [label_image_utils.py][acid.utils.label_image_utils]: Filter and manipulate label images.
- [listdirNHF.py][acid.utils.listdirNHF]: List visible files in natural order.
- [miscellaneous_utils.py][acid.utils.miscellaneous_utils]: Map image filenames to experimental conditions.
- [mksubdir.py][acid.utils.mksubdir]: Create subdirectories for processing outputs.
- [natural_image.py][acid.utils.natural_image]: Generate natural-image patterns.
- [open_image.py][acid.utils.open_image]: Open microscopy image files.
- [row_processing.py][acid.utils.row_processing]: Process metadata rows and record success or failure.
- [save_image.py][acid.utils.save_image]: Write microscopy image arrays and metadata.
- [str_utils.py][acid.utils.str_utils]: Parse and transform strings.
"""

# __all__ = ["listdirNHF", "mksubdir", "open_image","save_image","label_image_utils", "get_defaults",
#           "natural_image", "str_utils", "fov_axis_utils"]
