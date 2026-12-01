"""Tests for configuration loading and workspace paths."""

from pathlib import Path

import pytest
from omegaconf import OmegaConf
from omegaconf.errors import ConfigKeyError, OmegaConfBaseException, ReadonlyConfigError

from acid.config import load_config, loader

ROOT = Path(__file__).resolve().parents[3]


def override(tmp_path, text):
    """Write an experiment override in the temporary workspace configs folder."""
    directory = tmp_path / "configs"
    directory.mkdir(exist_ok=True)
    path = directory / "exp_003.yaml"
    path.write_text("experiment:\n  id: exp_003\n" + text)
    return path


def test_defaults_and_experiment_isolation(tmp_path):
    """Keep defaults independent from experiment-specific overrides."""
    default = load_config()
    first = load_config(ROOT / "configs/exp_001.yaml")
    (tmp_path / "configs").mkdir()
    second_file = tmp_path / "configs/exp_002.yaml"
    second_file.write_text("experiment:\n  id: exp_002\n")
    second = load_config(second_file)
    assert default.object_segmentation.processing.diameter == 75
    assert first.object_segmentation.processing.diameter == 100
    assert second.object_segmentation.processing.diameter == 75
    assert first.shared.paths.extracted_fov_dir != second.shared.paths.extracted_fov_dir
    assert first.shared.paths.corrected_fov_dir != second.shared.paths.corrected_fov_dir
    assert (
        first.background_correction.metadata.directory
        == first.shared.paths.metadata_dir
    )
    assert (
        first.object_segmentation.metadata.directory
        == first.background_correction.metadata.directory
    )


def test_paths_from_notebook_directory(monkeypatch):
    """Anchor an absolute override independently of the notebook working directory."""
    monkeypatch.chdir(ROOT / "notebooks_refactored")
    config = load_config(ROOT / "configs/exp_001.yaml")
    assert config.shared.output_root == str(ROOT / "data/processed/exp_001")


@pytest.mark.parametrize("directory", [ROOT, ROOT / "notebooks_refactored"])
def test_default_paths_use_repository_root(directory, monkeypatch):
    """Anchor packaged defaults to the checkout from its root or a notebook."""
    monkeypatch.chdir(directory)
    config = load_config()
    assert config.shared.paths.raw_acquisitions_dir == str(ROOT / "data/raw")
    assert config.shared.output_root == str(ROOT / "data/processed/default")


@pytest.mark.parametrize(
    "text,error",
    [
        ("object_segmentation:\n  processing:\n    diamter: 80\n", ConfigKeyError),
        ("object_segmentation:\n  processing:\n    diameter: wrong\n", ValueError),
        ("object_segmentation:\n  processing:\n    diameter: -1\n", ValueError),
    ],
)
def test_bad_overrides(tmp_path, text, error):
    """Reject unknown keys and invalid processing values."""
    path = override(tmp_path, text)
    with pytest.raises(error):
        load_config(path)


def test_missing_and_differently_named_file(tmp_path):
    """Report missing sources and allow filenames independent of experiment IDs."""
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "configs/missing.yaml")
    path = override(tmp_path, "")
    path.rename(path.with_name("settings.yaml"))
    assert load_config(path.with_name("settings.yaml")).experiment.id == "exp_003"


def test_packaged_default_must_be_a_mapping(tmp_path, monkeypatch):
    """Report a clear error when the packaged YAML has the wrong root type."""
    (tmp_path / "default.yaml").write_text("- invalid\n")
    monkeypatch.setattr(loader, "files", lambda _package: tmp_path)

    with pytest.raises(
        ValueError, match="Packaged default configuration must be a YAML mapping"
    ):
        load_config()


def test_list_replacement_and_nullable_default(tmp_path):
    """Accept an axis list and a value for a nullable default."""
    path = override(
        tmp_path,
        "feature_extraction:\n  processing:\n    axes: [0]\nbackground_correction:\n  processing:\n    max_clip_value: 100\n",
    )
    config = load_config(path)
    assert list(config.feature_extraction.processing.axes) == [0]
    assert config.background_correction.processing.max_clip_value == 100


@pytest.mark.parametrize(
    "axes, expected",
    [("null", None), ("-1", -1), ("[0, 2]", [0, 2])],
)
def test_valid_axis_overrides(tmp_path, axes, expected):
    """Accept null, integer, and integer-list axis settings."""
    path = override(tmp_path, f"feature_extraction:\n  processing:\n    axes: {axes}\n")
    config = load_config(path)
    actual = config.feature_extraction.processing.axes
    assert (list(actual) if isinstance(expected, list) else actual) == expected


@pytest.mark.parametrize(
    "setting, message",
    [
        (
            "feature_extraction:\n  processing:\n    axes: true\n",
            "axes: expected an integer, integer list, or null",
        ),
        (
            "feature_extraction:\n  processing:\n    axes: [0, true]\n",
            "axes: expected an integer, integer list, or null",
        ),
        (
            "shared:\n  dataset_split:\n    labels:\n      train: true\n",
            "train: expected int, got bool",
        ),
        (
            "project_identity:\n  project_name: null\n",
            "project_name: expected str, got NoneType",
        ),
    ],
)
def test_invalid_fixed_default_types(tmp_path, setting, message):
    """Reject invalid axis, fixed numeric, and null types."""
    path = override(tmp_path, setting)
    with pytest.raises(ValueError, match=message):
        load_config(path)


@pytest.mark.parametrize("created", ["20260101", '"20260101"', "2026-01-01"])
def test_created_accepts_existing_date_forms(tmp_path, created):
    """Accept integer, compact string, and dashed date forms."""
    path = override(tmp_path, f"  created: {created}\n")
    config = load_config(path)
    assert str(config.experiment.created).replace("-", "") == "20260101"


def test_invalid_created_names_setting(tmp_path):
    """Identify the metadata field when a date is invalid."""
    path = override(tmp_path, "  created: not-a-date\n")
    with pytest.raises(
        ValueError, match=r"experiment\.created must be a valid ISO date"
    ):
        load_config(path)


def test_all_stages_share_one_metadata_directory():
    """Point every stage at the shared metadata directory."""
    config = load_config()
    for stage in (
        "field_of_view_extraction",
        "dataset_splitting",
        "quality_control",
        "background_function_calculation",
        "background_correction",
        "object_segmentation",
        "feature_extraction",
    ):
        assert config[stage].metadata.directory == str(
            Path(config.shared.output_root) / "metadata"
        )
        assert "output_directory" not in config[stage].metadata


def test_background_functions_belong_to_selected_experiment():
    """Isolate background functions by experiment."""
    for name in (None, "configs/exp_001.yaml"):
        config = load_config(ROOT / name if name else None)
        expected = str(Path(config.shared.output_root) / "background_functions")
        assert config.shared.paths.background_functions_dir == expected
        assert config.background_function_calculation.image_saving.directory == expected
        assert (
            config.background_correction.background_function_selection.directory
            == expected
        )


def test_extracted_fov_belongs_to_selected_experiment():
    """Isolate extracted fields of view by experiment."""
    for name in (None, "configs/exp_001.yaml"):
        config = load_config(ROOT / name if name else None)
        expected = str(Path(config.shared.output_root) / "extracted_fov")
        assert config.shared.paths.extracted_fov_dir == expected
        assert config.field_of_view_extraction.image_saving.directory == expected
        assert config.quality_control.processing.fov_directory == expected
        assert (
            config.background_function_calculation.processing.fov_directory == expected
        )


def test_metadata_is_isolated_between_experiments():
    """Resolve metadata paths separately for each experiment."""
    default = load_config()
    experiment = load_config(ROOT / "configs/exp_001.yaml")
    assert default.shared.paths.metadata_dir != experiment.shared.paths.metadata_dir
    assert experiment.shared.paths.metadata_dir == str(
        ROOT / "data/processed/exp_001/metadata"
    )


@pytest.mark.parametrize(
    "relative", ["settings.yaml", "other/settings.yaml", "configs/nested/settings.yaml"]
)
def test_reject_overrides_outside_configs(tmp_path, relative):
    """Require overrides directly inside configs rather than arbitrary folders."""
    path = tmp_path / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("experiment: {id: demo}\n")
    with pytest.raises(ValueError, match="directly inside"):
        load_config(path)


@pytest.mark.parametrize(
    "document",
    [
        "[]",
        "42",
        "null",
        "",
        "experiment: {title: Missing}",
        "experiment: {id: '../escape'}",
        "experiment: {id: true}",
    ],
)
def test_override_requires_mapping_and_explicit_identity(tmp_path, document):
    """Never inherit a default experiment identity for an incomplete override."""
    path = override(tmp_path, "")
    path.write_text(document)
    with pytest.raises(ValueError):
        load_config(path)


def test_override_paths_ignore_working_directory(tmp_path, monkeypatch):
    """Resolve an override identically from different working directories."""
    path = override(tmp_path, "")
    other = tmp_path / "unrelated"
    other.mkdir()
    monkeypatch.chdir(other)
    config = load_config(path)
    assert config.shared.paths.raw_acquisitions_dir == str(tmp_path / "data/raw")
    monkeypatch.chdir(tmp_path)
    assert (
        load_config(Path("configs/exp_003.yaml")).shared.output_root
        == config.shared.output_root
    )


def test_path_references_use_final_absolute_values(tmp_path):
    """Resolve forward path aliases and text references to finalized paths."""
    path = override(
        tmp_path,
        '  notes: "Results: ${shared.output_root}"\n'
        'shared:\n  output_root: "${shared.paths.metadata_dir}/results"\n'
        "  paths:\n    metadata_dir: metadata\n",
    )
    config = load_config(path)
    expected = str(tmp_path / "metadata/results")
    assert config.shared.output_root == expected
    assert config.experiment.notes == f"Results: {expected}"
    assert config.shared.paths.corrected_fov_dir == f"{expected}/corrected_fov"


@pytest.mark.parametrize(
    "reference",
    [
        "${shared.paths[metadata_dir]}",
        "${shared[paths][metadata_dir]}",
        "${[shared][paths][metadata_dir]}",
        "${.paths[metadata_dir]}",
    ],
)
@pytest.mark.parametrize("prefix", ["", "archive/"])
def test_bracket_path_references_match_dotted_notation(tmp_path, reference, prefix):
    """Keep absolute path construction independent of equivalent reference syntax."""
    settings = (
        '  notes: "Results: ${shared.output_root}"\n'
        'shared:\n  output_root: "PREFIXREFERENCE"\n'
        "  paths:\n    metadata_dir: metadata\n"
    ).replace("PREFIX", prefix)
    path = override(
        tmp_path, settings.replace("REFERENCE", "${shared.paths.metadata_dir}")
    )
    dotted = load_config(path)
    override(tmp_path, settings.replace("REFERENCE", reference))

    bracket = load_config(path)

    assert bracket.shared.output_root == dotted.shared.output_root
    assert bracket.shared.paths.metadata_dir == str(tmp_path / "metadata")
    assert (
        bracket.shared.paths.corrected_fov_dir == dotted.shared.paths.corrected_fov_dir
    )
    assert bracket.experiment.notes == dotted.experiment.notes
    assert not (tmp_path / "metadata").exists()
    assert not (tmp_path / "archive").exists()


def test_absolute_path_is_preserved(tmp_path):
    """Support explicitly selected inputs outside the experiment workspace."""
    external = tmp_path / "external"
    workspace = tmp_path / "study"
    workspace.mkdir()
    path = override(
        workspace, f'shared:\n  paths:\n    raw_acquisitions_dir: "{external}"\n'
    )
    assert load_config(path).shared.paths.raw_acquisitions_dir == str(external)
    assert not external.exists()


@pytest.mark.parametrize(
    "setting",
    [
        "shared:\n  processing:\n    channel_axis: 0.5\n",
        "shared:\n  processing:\n    channel_axis: true\n",
        "shared:\n  naming:\n    save_csv_index: 1\n",
        "background_correction:\n  processing:\n    zero_kwargs: 12\n",
    ],
)
def test_explicit_field_types(tmp_path, setting):
    """Reject coercion and wrong nullable types using field contracts."""
    with pytest.raises(ValueError):
        load_config(override(tmp_path, setting))


def test_open_keyword_mappings_and_list_replacement(tmp_path):
    """Allow backend keywords while replacing lists rather than appending."""
    path = override(
        tmp_path,
        "dataset_splitting:\n  processing:\n    concat_kwargs: {sort: false}\n"
        "feature_extraction:\n  processing:\n    axes: [0, 1]\n"
        "field_of_view_extraction:\n  image_metadata:\n    channels: [DNA]\n"
        "background_function_calculation:\n  processing:\n    gaussian_kwargs: {mode: nearest}\n",
    )
    config = load_config(path)
    assert config.dataset_splitting.processing.concat_kwargs.sort is False
    assert (
        config.background_function_calculation.processing.gaussian_kwargs.mode
        == "nearest"
    )
    assert list(config.field_of_view_extraction.image_metadata.channels) == ["DNA"]
    assert len(load_config().field_of_view_extraction.image_metadata.channels) == 5


@pytest.mark.parametrize(
    "setting",
    [
        'shared:\n  output_root: "${shared.paths.metadata_dir}"\n',
        'shared:\n  output_root: "${shared.paths[metadata_dir]}"\n',
        'shared:\n  output_root: "${.paths[metadata_dir]}"\n',
        'experiment:\n  id: exp_003\n  notes: "${experiment.notes}"\n',
        'shared:\n  output_root: "${shared.paths.missing}"\n',
        'shared:\n  output_root: "${shared.paths[missing]}"\n',
        "object_segmentation:\n  processing:\n    diameter: ???\n",
    ],
)
def test_invalid_references_do_not_print_or_create_outputs(tmp_path, capsys, setting):
    """Fail before displaying or persisting incomplete configuration."""
    path = override(tmp_path, "")
    # This parameter may supply its own experiment section.
    text = (
        setting
        if setting.startswith("experiment:")
        else "experiment: {id: exp_003}\n" + setting
    )
    path.write_text(text)
    with pytest.raises((ValueError, OmegaConfBaseException)):
        load_config(path, show_config=True)
    assert capsys.readouterr().out == ""
    assert not (tmp_path / "data").exists()


def test_override_symlink_cannot_select_a_different_workspace(tmp_path):
    """Reject a configs entry pointing to a source outside that folder."""
    source = tmp_path / "outside.yaml"
    source.write_text("experiment: {id: demo}\n")
    directory = tmp_path / "configs"
    directory.mkdir()
    alias = directory / "settings.yaml"
    alias.symlink_to(source)
    with pytest.raises(ValueError, match="directly inside"):
        load_config(alias)


def test_loading_is_readonly_and_does_not_write(tmp_path, monkeypatch, capsys):
    """Print only on request and never create workspace outputs during loading."""
    monkeypatch.chdir(tmp_path)
    config = load_config()
    assert config.shared.output_root == str(tmp_path / "data/processed/default")
    assert list(tmp_path.iterdir()) == []
    assert capsys.readouterr().out == ""
    with pytest.raises(ReadonlyConfigError):
        config.experiment.id = "changed"

    load_config(show_config=True)
    displayed = OmegaConf.create(capsys.readouterr().out)
    assert displayed.experiment.id == "default"
    assert displayed.shared.output_root == config.shared.output_root
    assert "${" not in OmegaConf.to_yaml(displayed)
    assert list(tmp_path.iterdir()) == []


def test_defaults_use_working_directory_outside_repository(tmp_path, monkeypatch):
    """Ignore an unrelated project marker outside the ACID checkout."""
    (tmp_path / "pyproject.toml").write_text("")
    notebook_directory = tmp_path / "notebooks"
    notebook_directory.mkdir()
    monkeypatch.chdir(notebook_directory)
    assert load_config().shared.paths.raw_acquisitions_dir == str(
        notebook_directory / "data/raw"
    )
