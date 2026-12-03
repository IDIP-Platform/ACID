"""List standard region properties used for object measurements."""


def default_regionpros_props() -> list[str]:
    """Return standard property names for scikit-image regionprops.

    Returns:
    -------
    props : list[str]
        A new list of geometry and intensity property names, including
        "label" for joining measurements by object identity.

    Examples:
    --------
    >>> from acid.feature_extraction.default_regionprops import default_regionpros_props
    >>> default_regionpros_props()[:3]
    ['label', 'area', 'area_bbox']
    """
    props = [
        "label",
        "area",
        "area_bbox",
        "area_convex",
        "area_filled",
        "axis_major_length",
        "axis_minor_length",
        "eccentricity",
        "equivalent_diameter_area",
        "euler_number",
        "extent",
        "feret_diameter_max",
        "intensity_max",
        "intensity_mean",
        "intensity_min",
        "intensity_std",
        "orientation",
        "perimeter",
        "perimeter_crofton",
        "solidity",
        "centroid",
    ]
    return props
