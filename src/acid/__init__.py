"""Process microscopy images and extract cellular measurements.

ACID supports fixed-sample microscopy workflows for a dengue study. Its
subpackages separate configuration, preparation, processing, quality control,
segmentation, measurement, and orchestration. Subpackages are not imported
eagerly.

Notes
-----
Read acquisition axes by name and preserve their metadata. Stages that cannot
handle multiple time points must reject them before writing derived results.
"""
