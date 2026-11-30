"""Tests for creating and checking resolved configuration snapshots."""

from pathlib import Path

import pytest
from omegaconf import OmegaConf
from yaml import YAMLError

from acid.config import ensure_config_snapshot, load_config


@pytest.fixture
def snapshot_config(tmp_path, monkeypatch):
    """Load independent settings anchored to a temporary workspace."""
    monkeypatch.chdir(tmp_path)
    return load_config()


def test_create_snapshot(snapshot_config):
    """Create the output directory and record all settings without modifying them."""
    original = OmegaConf.to_yaml(snapshot_config, resolve=True, sort_keys=True)
    output_dir = Path(snapshot_config.shared.output_root)

    snapshot_path = ensure_config_snapshot(snapshot_config)

    assert snapshot_path == output_dir / "config.resolved.yaml"
    assert snapshot_path.read_text(encoding="utf-8") == original
    assert list(output_dir.iterdir()) == [snapshot_path]
    assert OmegaConf.to_yaml(snapshot_config, resolve=True, sort_keys=True) == original
    assert OmegaConf.is_readonly(snapshot_config)


def test_matching_snapshot_is_reused(snapshot_config):
    """Reuse matching settings without rewriting the snapshot."""
    snapshot_path = ensure_config_snapshot(snapshot_config)
    original = snapshot_path.read_bytes()
    modified = snapshot_path.stat().st_mtime_ns

    assert ensure_config_snapshot(snapshot_config) == snapshot_path
    assert snapshot_path.read_bytes() == original
    assert snapshot_path.stat().st_mtime_ns == modified


@pytest.mark.parametrize(
    "overrides",
    [
        {"object_segmentation": {"processing": {"diameter": 90}}},
        {"experiment": {"notes": "Updated experiment description"}},
    ],
)
def test_mismatch_preserves_existing_snapshot(snapshot_config, overrides):
    """Reject changed processing settings or metadata without replacing the record."""
    snapshot_path = ensure_config_snapshot(snapshot_config)
    original = snapshot_path.read_bytes()
    changed = OmegaConf.merge(snapshot_config, overrides)

    with pytest.raises(ValueError, match="Configuration differs") as error:
        ensure_config_snapshot(changed)

    assert str(snapshot_path) in str(error.value)
    assert snapshot_path.read_bytes() == original


def test_snapshot_comparison_ignores_key_order_and_comments(snapshot_config):
    """Accept equivalent YAML without rewriting its formatting or comments."""
    snapshot_path = ensure_config_snapshot(snapshot_config)
    settings = OmegaConf.to_container(snapshot_config, resolve=True)
    reordered = OmegaConf.create(dict(reversed(settings.items())))
    original = "# Retained experiment settings\n" + OmegaConf.to_yaml(reordered)
    snapshot_path.write_text(original, encoding="utf-8")

    assert ensure_config_snapshot(snapshot_config) == snapshot_path
    assert snapshot_path.read_text(encoding="utf-8") == original


def test_recreate_deleted_snapshot_preserves_existing_files(snapshot_config):
    """Recreate a missing snapshot without disturbing output files."""
    snapshot_path = ensure_config_snapshot(snapshot_config)
    result = snapshot_path.parent / "existing_result.csv"
    result.write_text("value\n42\n", encoding="utf-8")
    original = snapshot_path.read_bytes()
    snapshot_path.unlink()

    assert ensure_config_snapshot(snapshot_config) == snapshot_path
    assert snapshot_path.read_bytes() == original
    assert result.read_text(encoding="utf-8") == "value\n42\n"


def test_create_snapshot_in_existing_input_folder(snapshot_config):
    """Create the snapshot when an existing metadata directory contains inputs."""
    metadata_dir = Path(snapshot_config.shared.paths.metadata_dir)
    metadata_dir.mkdir(parents=True)
    source = metadata_dir / "part_4a.csv"
    source.write_text("value\n1\n", encoding="utf-8")

    assert ensure_config_snapshot(snapshot_config).is_file()
    assert source.read_text(encoding="utf-8") == "value\n1\n"


def test_snapshot_writes_unicode_metadata(snapshot_config):
    """Preserve non-ASCII metadata when writing and rereading the snapshot."""
    config = OmegaConf.merge(
        snapshot_config, {"experiment": {"title": "Mikroskopie – Zellen"}}
    )

    snapshot_path = ensure_config_snapshot(config)

    assert "Mikroskopie – Zellen" in snapshot_path.read_text(encoding="utf-8")
    assert ensure_config_snapshot(config) == snapshot_path


def test_malformed_snapshot_is_not_replaced(snapshot_config):
    """Propagate YAML errors while retaining the existing snapshot contents."""
    snapshot_path = ensure_config_snapshot(snapshot_config)
    invalid_yaml = "shared: [\n"
    snapshot_path.write_text(invalid_yaml, encoding="utf-8")

    with pytest.raises(YAMLError):
        ensure_config_snapshot(snapshot_config)

    assert snapshot_path.read_text(encoding="utf-8") == invalid_yaml


def test_output_directory_error_preserves_existing_file(snapshot_config, tmp_path):
    """Propagate filesystem errors without altering a file blocking the output root."""
    output_path = tmp_path / "existing.csv"
    output_path.write_text("value\n42\n", encoding="utf-8")
    config = OmegaConf.merge(
        snapshot_config, {"shared": {"output_root": str(output_path)}}
    )

    with pytest.raises(FileExistsError):
        ensure_config_snapshot(config)

    assert output_path.read_text(encoding="utf-8") == "value\n42\n"
