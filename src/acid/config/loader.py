"""Load experiment settings from packaged defaults and workspace overrides.

Merge defaults with an optional override in a workspace's configs folder. Resolve
default paths from the repository root when called within a checkout, without
creating outputs.
"""

import math
import re
from datetime import date
from importlib.resources import files
from pathlib import Path

from omegaconf import DictConfig, ListConfig, OmegaConf
from omegaconf.errors import OmegaConfBaseException, ValidationError
from yaml import YAMLError

from acid.config import schema


def _find_repository_root(start_directory: Path) -> Path | None:
    """Find the nearest repository root containing a directory.

    Recognize this repository by its project file and packaged default settings.

    Parameters
    ----------
    start_directory : Path
        Directory from which to search upward.

    Returns:
    -------
    Path | None
        Repository root, or None if no checkout is found.
    """
    for candidate_directory in (start_directory, *start_directory.parents):
        if (candidate_directory / "pyproject.toml").is_file() and (
            candidate_directory / "src/acid/config/default.yaml"
        ).is_file():
            return candidate_directory
    return None


def _workspace_root(config_file: Path | None) -> Path:
    """Find the directory used to resolve relative configuration paths.

    Parameters
    ----------
    config_file : Path | None
        Absolute override path, or None for defaults only.

    Returns:
    -------
    Path
        Override workspace, repository root, or working directory.

    Raises:
    ------
    ValueError
        Override is not directly inside a configs directory.
    """
    if config_file is None:
        working_directory = Path.cwd()
        repository_root = _find_repository_root(working_directory)
        return repository_root if repository_root is not None else working_directory
    # Check physical placement too, so a file symlink cannot hide another workspace.
    if (
        config_file.parent.name != "configs"
        or config_file.resolve().parent != config_file.parent.resolve()
    ):
        raise ValueError(
            f"{config_file}: override must be directly inside its workspace's configs directory"
        )
    return config_file.parent.parent


def _load_defaults() -> DictConfig:
    """Read fresh packaged defaults without resolving their references.

    Returns:
    -------
    DictConfig
        Defaults with unknown core keys disabled; kwargs remain open.

    Raises:
    ------
    ValueError
        The packaged YAML root is not a mapping.
    """
    config = OmegaConf.create(
        files("acid.config").joinpath("default.yaml").read_text(encoding="utf-8")
    )
    if not isinstance(config, DictConfig):
        raise ValueError(  # noqa: TRY004 - invalid YAML document shape is a configuration error
            "Packaged default configuration must be a YAML mapping"
        )
    OmegaConf.set_struct(config, True)

    def allow_kwargs(node: DictConfig) -> None:
        for key in node:
            # Do not evaluate references before overrides have been merged.
            if OmegaConf.is_interpolation(node, key):
                continue
            value = node[key]
            if isinstance(value, DictConfig):
                if key.endswith("_kwargs"):
                    OmegaConf.set_struct(value, False)
                else:
                    allow_kwargs(value)

    allow_kwargs(config)
    return config


def _read_override(config_file: Path) -> DictConfig:
    """Read an experiment mapping with its own explicit identifier.

    Parameters
    ----------
    config_file : Path
        Override YAML inside configs.

    Returns:
    -------
    DictConfig
        Unmerged experiment settings.

    Raises:
    ------
    OSError
        The file cannot be read.
    ValueError
        The root is not a mapping or experiment.id is missing/invalid.
    yaml.YAMLError
        YAML syntax is invalid.
    """
    try:
        config = OmegaConf.create(config_file.read_text(encoding="utf-8"))
    except (ValidationError, AssertionError) as exc:
        raise ValueError(
            f"{config_file}: configuration must be a YAML mapping"
        ) from exc
    if not isinstance(config, DictConfig):
        raise ValueError(  # noqa: TRY004 - invalid YAML document shape is a configuration error
            f"{config_file}: configuration must be a YAML mapping"
        )

    def reject_missing(node: DictConfig | ListConfig, prefix: str = "") -> None:
        keys = node.keys() if isinstance(node, DictConfig) else range(len(node))
        for key in keys:
            field = f"{prefix}.{key}".strip(".")
            if OmegaConf.is_missing(node, key):
                raise ValueError(
                    f"{field}: override contains a missing mandatory value"
                )
            if not OmegaConf.is_interpolation(node, key) and isinstance(
                node[key], (DictConfig, ListConfig)
            ):
                reject_missing(node[key], field)

    reject_missing(config)
    identifier = OmegaConf.select(config, "experiment.id")
    if not isinstance(identifier, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_-]*", identifier
    ):
        raise ValueError(f"{config_file}: override must provide a valid experiment.id")
    return config


def _field_references(values: dict[str, object], field: str) -> list[str]:
    r"""Find configuration references without evaluating their expressions.

    Parameters
    ----------
    values : dict[str, object]
        Unresolved configuration as plain containers.
    field : str
        Dot-separated setting whose references should be inspected.

    Returns:
    -------
    list[str]
        Referenced fields in dotted form, with relative references
        made absolute.
    """
    raw: object = values
    for part in field.split("."):
        if not isinstance(raw, dict) or part not in raw:
            return []
        raw = raw[part]
    if not isinstance(raw, str):
        return []

    references = re.findall(r"(?<!\\)\$\{([.\w\[\]]+)\}", raw)
    for index, reference in enumerate(references):
        levels = len(reference) - len(reference.lstrip("."))
        parts = re.findall(r"\w+", reference)
        if levels:
            parts = field.split(".")[:-levels] + parts
        references[index] = ".".join(parts)
    return references


def _resolve_path(config: DictConfig, field: str, workspace_root: Path) -> None:
    """Anchor one declared directory to the workspace in place.

    Parameters
    ----------
    config : DictConfig
        Writable configuration with this field's dependencies resolved.
    field : str
        Dot-separated directory setting.
    workspace_root : Path
        Absolute base for relative paths.

    Raises:
    ------
    ValueError
        The setting is not a nonempty path string.
    omegaconf.errors.OmegaConfBaseException
        The setting cannot be resolved.
    """
    value = OmegaConf.select(config, field, throw_on_missing=True)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field}: expected a nonempty path string")
    OmegaConf.update(
        config,
        field,
        str(workspace_root / Path(value).expanduser()),
        merge=False,
    )


def _resolve_config(config: DictConfig, workspace_root: Path) -> None:
    """Resolve references and declared paths in place without creating directories.

    Parameters
    ----------
    config : DictConfig
        Fresh merged settings.
    workspace_root : Path
        Absolute base for relative configured paths.

    Raises:
    ------
    ValueError
        A directory is not a nonempty string, or references cycle.
    omegaconf.errors.OmegaConfBaseException
        A reference or mandatory value is missing.
    """
    unresolved = OmegaConf.to_container(config, resolve=False)
    pending: set[str] = set()
    complete: set[str] = set()

    def resolve_field(field: str) -> None:
        if field in complete:
            return
        if field in pending:
            raise ValueError(f"{field}: cyclic configuration reference")
        pending.add(field)
        for reference in _field_references(unresolved, field):
            resolve_field(reference)
        if field in schema.PATH_FIELDS:
            _resolve_path(config, field, workspace_root)
        pending.remove(field)
        complete.add(field)

    # Finalize path dependencies before materializing references in other text.
    for field in schema.PATH_FIELDS:
        resolve_field(field)
    OmegaConf.resolve(config)
    OmegaConf.to_container(config, resolve=True, throw_on_missing=True)


def _validate_field_type(field: str, value: object) -> None:
    """Check a setting's exact type, including the supported axis forms.

    Parameters
    ----------
    field : str
        Dot-separated setting used to select its contract and report errors.
    value : object
        Resolved setting value.

    Raises:
    ------
    ValueError
        The value does not match the field's type contract.
    """
    key = field.rsplit(".", 1)[-1]
    if key == "axes":
        valid = value is None or type(value) is int
        if isinstance(value, list):
            valid = all(type(axis) is int for axis in value)
        if not valid:
            raise ValueError(f"{field}: expected an integer, integer list, or null")
        return

    expected = (
        (dict, type(None))
        if key.endswith("_kwargs")
        else schema.FIELD_TYPES.get(key, (str,))
    )
    if type(value) not in expected:
        names = " or ".join(kind.__name__ for kind in expected)
        raise ValueError(f"{field}: expected {names}, got {type(value).__name__}")


def _validate_field_types(node: dict[str, object], prefix: str = "") -> None:
    """Check nested setting types while leaving backend keyword contents open.

    Parameters
    ----------
    node : dict[str, object]
        Resolved settings as a plain mapping.
    prefix : str
        Parent setting path; empty for the configuration root.

    Raises:
    ------
    ValueError
        A setting does not match its declared type.
    """
    for key, value in node.items():
        field = f"{prefix}.{key}".strip(".")
        _validate_field_type(field, value)
        if isinstance(value, dict) and not key.endswith("_kwargs"):
            _validate_field_types(value, field)


def _validate_config(config: DictConfig) -> None:
    """Check explicit field types and configuration-only processing constraints.

    Parameters
    ----------
    config : DictConfig
        Resolved settings; image availability and dimensions are not checked.

    Raises:
    ------
    ValueError
        A setting violates its type, identity, date, or value constraint.
    """
    values = OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
    _validate_field_types(values)
    _validate_experiment(config)
    _validate_processing(config)


def _validate_experiment(config: DictConfig) -> None:
    """Check experiment identifiers, text fields, and the optional creation date.

    IDs must start with an ASCII letter or digit and contain only ASCII letters,
    digits, underscores, or hyphens. Creation dates are converted to strings and
    parsed with date.fromisoformat. The configuration is not modified.

    Parameters
    ----------
    config : DictConfig
        Full configuration with an experiment section containing id, title,
        description, author, notes, and created. The four text fields must
        be strings; created may be None.

    Raises:
    ------
    ValueError
        If the identifier or creation date is invalid.
    TypeError
        If title, description, author, or notes is not a string.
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

    Parameters
    ----------
    config : DictConfig
        Full configuration. Reads object_segmentation.processing keys
        diameter, downsampling_factor, nucleus_position,
        concanavalin_position, and actin_position, plus
        background_correction.processing.method. It is not modified.

    Raises:
    ------
    ValueError
        If a checked value violates these constraints; booleans are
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


def load_config(
    config_file: Path | None = None,
    *,
    show_config: bool = False,
) -> DictConfig:
    r"""Load defaults with an optional experiment override.

    Merge mappings recursively and replace lists. Relative directories use the
    workspace containing configs. Defaults use the repository root when loaded
    from within a checkout, or the working directory elsewhere.
    Loading creates no outputs. Checks cover types and selected constraints;
    input availability and image-dependent checks belong to processing stages.

    Parameters
    ----------
    config_file : Path | None
        Override directly inside configs. Relative filenames use the
        working directory. None loads packaged default.yaml. Overrides must
        declare experiment.id; it need not match the filename.
    show_config : bool
        Print the validated, resolved YAML to stdout. Defaults to False.

    Returns:
    -------
    DictConfig
        Independent, read-only settings with absolute directory paths.

    Raises:
    ------
    OSError
        A configuration file cannot be read.
    ValueError
        Override placement, document shape, or a setting is invalid.
    omegaconf.errors.OmegaConfBaseException
        An unknown key, missing value,
        or invalid reference prevents construction.
    yaml.YAMLError
        Configuration YAML is malformed.

    Examples:
    --------
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> from acid.config import load_config
    >>> with TemporaryDirectory() as directory:
    ...     folder = Path(directory) / "configs"
    ...     folder.mkdir()
    ...     source = folder / "settings.yaml"
    ...     _ = source.write_text("experiment: {id: demo, title: Trial}\n")
    ...     config = load_config(source)
    ...     print(config.experiment.title)
    Trial
    """
    if config_file is not None:
        config_file = Path(config_file).absolute()
    workspace_root = _workspace_root(config_file)
    config = _load_defaults()
    try:
        if config_file is not None:
            config = OmegaConf.merge(config, _read_override(config_file))
        _resolve_config(config, workspace_root)
        _validate_config(config)
    except (ValueError, TypeError, OmegaConfBaseException, YAMLError) as exc:
        exc.add_note(f"Configuration source: {config_file or 'packaged default.yaml'}")
        raise
    OmegaConf.set_readonly(config, True)
    if show_config:
        print(OmegaConf.to_yaml(config), end="")
    return config
