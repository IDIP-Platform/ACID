"""Format metadata, map experimental categories, and assign dataset splits.

Modules:

- [configured_split.py][acid.data_preparation.configured_split]: Assign reproducible train, validation, and test codes from configuration.
- [format_str.py][acid.data_preparation.format_str]: Format metadata strings and category values.
- [map_category.py][acid.data_preparation.map_category]: Map metadata fields of view to experimental categories.
- [train_test_split.py][acid.data_preparation.train_test_split]: Assign legacy train/test metadata splits.
"""

all = ["format_str", "map_category", "train_test_split"]
