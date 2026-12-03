"""Prepare field-of-view metadata for downstream processing.

This package formats metadata values, maps treatments from a plate layout to
fields of view by experiment and well, and assigns reproducible dataset split
labels.

The current pipeline uses a two-way train/test split. A separate helper
supports configured train, validation, and test fractions.

Notes
-----
Splits operate on metadata rows, so fields of view from the same well can
receive different labels.
"""
