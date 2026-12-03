"""Save resolved configuration snapshots and verify existing matches."""

from pathlib import Path

from omegaconf import DictConfig, OmegaConf


def ensure_config_snapshot(config: DictConfig) -> Path:
    r"""Create a configuration snapshot or verify an existing match.

    Save shared.output_root/config.resolved.yaml, creating missing parents.
    Compare all resolved settings with sorted keys; never replace an existing snapshot.

    Parameters
    ----------
    config : DictConfig
        Resolved experiment settings; not modified.

    Returns:
    -------
    Path
        Existing or newly created snapshot file.

    Raises:
    ------
    ValueError
        Existing settings differ; choose a new experiment ID or output root.
    OSError
        A snapshot or directory cannot be read or written.
    omegaconf.errors.OmegaConfBaseException
        Settings cannot be resolved or serialized.
    yaml.YAMLError
        Existing snapshot YAML is malformed.

    Examples:
    --------
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> from acid.config import ensure_config_snapshot, load_config
    >>> with TemporaryDirectory() as directory:
    ...     folder = Path(directory) / "configs"
    ...     folder.mkdir()
    ...     source = folder / "demo.yaml"
    ...     _ = source.write_text("experiment: {id: demo}\n", encoding="utf-8")
    ...     snapshot_path = ensure_config_snapshot(load_config(source))
    ...     print(snapshot_path.name)
    config.resolved.yaml

    Notes:
    -----
    Missing snapshots are recreated beside existing results; this does not
    establish those results' provenance or prevent later output overwrites.
    """
    output_dir = Path(config.shared.output_root)
    snapshot_path = output_dir / "config.resolved.yaml"
    current_yaml = OmegaConf.to_yaml(config, resolve=True, sort_keys=True)
    if snapshot_path.exists():
        existing_yaml = OmegaConf.to_yaml(
            OmegaConf.load(snapshot_path), resolve=True, sort_keys=True
        )
        if existing_yaml != current_yaml:
            raise ValueError(
                f"Configuration differs from {snapshot_path}. Choose a new experiment ID "
                "or output root to retain separate results."
            )
        return snapshot_path
    output_dir.mkdir(parents=True, exist_ok=True)
    with snapshot_path.open("x", encoding="utf-8") as stream:
        stream.write(current_yaml)
    return snapshot_path
