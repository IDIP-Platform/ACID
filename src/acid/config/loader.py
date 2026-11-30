"""Load experiment settings and record output configuration snapshots.

Merge packaged defaults with an optional experiment YAML, then record resolved settings before processing.
"""

import math
import re
from datetime import date
from importlib.resources import files
from os import PathLike
from pathlib import Path

from omegaconf import DictConfig, OmegaConf


def _root(project_root: str | PathLike[str] | None) -> Path:
    """Resolve an explicit project root or discover it from the working directory.

    Args:
        project_root: Root path, or None to search the working directory and its
            parents for the nearest pyproject.toml. Explicit paths need not exist.

    Returns:
        Absolute root path with home-directory notation and symlinks resolved.

    Raises:
        ValueError: If discovery finds no pyproject.toml.
    """
    if project_root is not None:
        return Path(project_root).expanduser().resolve()
    for candidate in (Path.cwd(), *Path.cwd().parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise ValueError("Cannot find project root; pass project_root explicitly.")


def _valid_axes(value: object) -> bool:
    """Check the scalar and container types of an axis setting.

    Args:
        value: Candidate axis setting; tuples and booleans are not supported.

    Returns:
        True for None, a built-in int, or a list of built-in ints, including an
        empty list. Axis bounds, order, and duplicates are not checked.
    """
    return (
        value is None
        or type(value) is int
        or (isinstance(value, list) and all(type(axis) is int for axis in value))
    )


def _matches_default_type(value: object, reference: object) -> bool:
    """Check whether a value has a type compatible with its default.

    Args:
        value: Setting to check.
        reference: Default whose type defines compatibility.

    Returns:
        Whether value matches the default's type. Integer and float defaults
        accept either numeric type but reject booleans; other defaults use
        isinstance semantics. Numeric ranges and semantic validity are not checked.
    """
    expected = type(reference)
    if expected in (int, float):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, expected)


def _check_types(value: object, reference: object, path: str = "") -> None:
    """Check setting types against defaults without modifying either input.

    None defaults leave values unrestricted. Nested paths ending in .axes also
    accept None or integer lists. Unknown mapping keys are ignored here;
    OmegaConf merge handles key validation separately.

    Args:
        value: Settings converted to plain Python containers or scalar values.
        reference: Corresponding defaults in plain Python containers.
        path: Dot-separated setting path used in errors and axis-type checks;
            the empty string represents the root.

    Raises:
        ValueError: If a value is None for a non-null default, or its type is
            incompatible, except for the supported axis settings.
    """
    if path.endswith(".axes") and _valid_axes(value):
        return
    if isinstance(reference, dict) and isinstance(value, dict):
        for key, item in value.items():
            if key in reference:
                _check_types(item, reference[key], f"{path}.{key}".strip("."))
        return
    if reference is None:
        return
    if value is None:
        raise ValueError(f"{path}: null is not supported for this setting")
    if not _matches_default_type(value, reference):
        raise ValueError(
            f"{path}: expected {type(reference).__name__}, got {type(value).__name__}"
        )


def _validate_experiment(config: DictConfig) -> None:
    """Check experiment identifiers, text fields, and the optional creation date.

    IDs must start with an ASCII letter or digit and contain only ASCII letters,
    digits, underscores, or hyphens. Creation dates are converted to strings and
    parsed with date.fromisoformat. The configuration is not modified.

    Args:
        config: Full configuration with an experiment section containing id, title,
            description, author, notes, and created. The four text fields must
            be strings; created may be None.

    Raises:
        ValueError: If the identifier or creation date is invalid.
        TypeError: If title, description, author, or notes is not a string.
    """
    if not isinstance(config.experiment.id, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_-]*", config.experiment.id
    ):
        raise ValueError(
            "experiment.id must contain only letters, digits, underscores or hyphens"
        )
    for key in ("title", "description", "author", "notes"):
        if not isinstance(config.experiment[key], str):
            raise TypeError(f"experiment.{key} must be a string")
    if config.experiment.created is not None:
        try:
            date.fromisoformat(str(config.experiment.created))
        except ValueError as exc:
            raise ValueError("experiment.created must be a valid ISO date") from exc


def _validate_processing(config: DictConfig) -> None:
    """Check selected segmentation and background-correction settings.

    Diameter and downsampling_factor must be finite and positive. Channel
    positions must be nonnegative built-in integers. Correction must use
    division or subtraction. No image dimensions or channel counts are checked.

    Args:
        config: Full configuration. Reads object_segmentation.processing keys
            diameter, downsampling_factor, nucleus_position,
            concanavalin_position, and actin_position, plus
            background_correction.processing.method. It is not modified.

    Raises:
        ValueError: If a checked value violates these constraints; booleans are
            invalid for the numeric and channel-position settings.
    """
    proc = config.object_segmentation.processing
    for key in ("diameter", "downsampling_factor"):
        value = proc[key]
        if (
            not isinstance(value, (float, int))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"object_segmentation.processing.{key} must be positive")
    for key in ("nucleus_position", "concanavalin_position", "actin_position"):
        if type(proc[key]) is not int or proc[key] < 0:
            raise ValueError(
                f"object_segmentation.processing.{key} must be a nonnegative integer"
            )
    if config.background_correction.processing.method not in (
        "division",
        "subtraction",
    ):
        raise ValueError(
            "background_correction.processing.method must be division or subtraction"
        )


def _validate(config: DictConfig) -> None:
    """Validate experiment metadata and selected processing settings.

    Args:
        config: Full merged configuration; it is not modified. Validation does
            not inspect microscopy inputs or cover every scientific parameter.

    Raises:
        ValueError: If an experiment identifier, date, or processing constraint
            is invalid.
        TypeError: If an experiment text field is not a string.
    """
    _validate_experiment(config)
    _validate_processing(config)


def _normalize_paths(node: DictConfig, root: Path) -> None:
    """Resolve directory settings in a writable configuration in place.

    Traverse nested mappings and normalize keys ending in _dir or _directory,
    plus directory and output_root. Expand home-directory notation and resolve
    relative paths against root; absolute paths keep their own root. Earlier
    updates remain if a later setting fails. No directories are created.

    Args:
        node: Writable DictConfig containing directory-path strings.
        root: Absolute base directory for relative paths.

    Raises:
        ValueError: If a directory setting is not a string, is empty, or contains
            only whitespace.
    """
    for key in node:
        if not isinstance(key, str):
            continue
        value = node[key]
        if isinstance(value, DictConfig):
            _normalize_paths(value, root)
        elif key.endswith(("_dir", "_directory")) or key in (
            "directory",
            "output_root",
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{key} must be a nonempty path string")
            node[key] = str((root / Path(value).expanduser()).resolve())


def load_config(
    config_file: str | PathLike[str] | None = None,
    *,
    project_root: str | PathLike[str] | None = None,
    preview: bool = True,
) -> DictConfig:
    r"""Load defaults with an optional experiment override.

    Merge mappings recursively, replace lists, and resolve interpolations. Expand ~ and
    resolve directory paths against the project root. No outputs are created.

    Args:
        config_file: Override YAML (absolute or root-relative); None uses defaults.
            The filename stem must match experiment.id: ASCII letters/digits,
            underscores or hyphens, starting with a letter/digit.
        project_root: Base for relative paths; None finds the nearest
            pyproject.toml in the working directory or its parents. Explicit
            roots need not exist.
        preview: Print the experiment, overrides, and shared paths to stdout.

    Returns:
        DictConfig: Independent, read-only settings with absolute directory paths.

    Raises:
        FileNotFoundError: Override path is not a file.
        ValueError: Root discovery fails, loaded YAML is not a mapping, or
            settings are invalid.
        omegaconf.errors.ConfigKeyError: Unknown override key.
        omegaconf.errors.OmegaConfBaseException: Merge or interpolation failure.
        yaml.YAMLError: Malformed configuration YAML.
        OSError: Unreadable configuration or unsupported scalar YAML root.

    Examples:
        >>> from pathlib import Path
        >>> from tempfile import TemporaryDirectory
        >>> from acid.config import load_config
        >>> with TemporaryDirectory() as directory:
        ...     root = Path(directory)
        ...     _ = (root / "demo.yaml").write_text(
        ...         "experiment: {id: demo, title: Trial}\n", encoding="utf-8"
        ...     )
        ...     config = load_config("demo.yaml", project_root=root, preview=False)
        ...     print(config.experiment.title)
        Trial

    Notes:
        Validation covers default types and selected stage constraints; image
        and axis checks belong to processing stages. Call
        [prepare_output][acid.config.loader.prepare_output] before writing results.
    """
    root = _root(project_root)
    default = OmegaConf.create(
        files("acid.config").joinpath("default.yaml").read_text()
    )
    if not isinstance(default, DictConfig):
        raise ValueError(  # noqa: TRY004 - malformed YAML roots are configuration errors
            "Packaged default configuration must be a YAML mapping"
        )
    baseline = OmegaConf.to_container(default, resolve=True)
    OmegaConf.set_struct(default, True)
    override = OmegaConf.create({})
    if config_file is not None:
        path = root / Path(config_file).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Configuration file not found: {path}")
        loaded_override = OmegaConf.load(path)
        if not isinstance(loaded_override, DictConfig):
            raise ValueError("Configuration must be a YAML mapping")
        override = loaded_override
        if OmegaConf.select(override, "experiment.id") != path.stem:
            raise ValueError(
                f"experiment.id must match configuration filename: {path.stem}"
            )
    config = OmegaConf.merge(default, override)
    if not isinstance(config, DictConfig):
        raise ValueError(  # noqa: TRY004 - keep YAML root errors consistent
            "Merged configuration must be a YAML mapping"
        )
    OmegaConf.resolve(config)
    _check_types(OmegaConf.to_container(config), baseline)
    _validate(config)
    _normalize_paths(config, root)
    if preview:
        print(f"Experiment: {config.experiment.id} — {config.experiment.title}")
        print("Overrides:\n" + OmegaConf.to_yaml(override))
        print("Resolved directories:\n" + OmegaConf.to_yaml(config.shared.paths))
    OmegaConf.set_readonly(config, True)
    return config


def prepare_output(config: DictConfig) -> Path:
    """Create or check the experiment's configuration snapshot.

    Write shared.output_root/config.resolved.yaml, creating missing parents.
    Existing snapshots must match the supplied settings after YAML resolution
    and key sorting.

    Args:
        config: Resolved settings from
            [load_config][acid.config.loader.load_config]; not modified.

    Returns:
        Path: Existing or newly created snapshot.

    Raises:
        ValueError: Snapshot differs; choose a new experiment ID or output root.
        OSError: Snapshot/directory I/O fails, including concurrent creation.
        omegaconf.errors.OmegaConfBaseException: Missing settings or
            resolution/serialization failure.
        yaml.YAMLError: Malformed snapshot YAML.

    Examples:
        >>> from tempfile import TemporaryDirectory
        >>> from acid.config import load_config, prepare_output
        >>> with TemporaryDirectory() as directory:
        ...     config = load_config(project_root=directory, preview=False)
        ...     snapshot = prepare_output(config)
        ...     print(prepare_output(config) == snapshot)
        True

    Notes:
        Missing snapshots are recreated, even beside existing results; this does
        not verify those results' settings. Later stages may overwrite results.
        Snapshots omit input checksums and software versions.
    """
    output = Path(config.shared.output_root)
    snapshot = output / "config.resolved.yaml"
    text = OmegaConf.to_yaml(config, resolve=True, sort_keys=True)
    if snapshot.exists():
        previous = OmegaConf.to_yaml(
            OmegaConf.load(snapshot), resolve=True, sort_keys=True
        )
        if previous != text:
            raise ValueError(
                f"Configuration differs from {snapshot}. Choose a new experiment ID "
                "or output root to retain separate results."
            )
        return snapshot
    output.mkdir(parents=True, exist_ok=True)
    with snapshot.open("x", encoding="utf-8") as stream:
        stream.write(text)
    return snapshot
