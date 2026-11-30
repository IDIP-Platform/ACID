"""Execute the configuration API's published examples with pytest."""

import doctest

import pytest
from omegaconf import OmegaConf
from omegaconf.errors import ReadonlyConfigError

from acid.config import load_config, loader, snapshot


@pytest.mark.parametrize(
    "function", [loader.load_config, snapshot.ensure_config_snapshot]
)
def test_published_examples(function):
    """Run source examples rather than a separate copy of their instructions."""
    finder = doctest.DocTestFinder()
    examples = finder.find(function, name=function.__name__)
    assert examples and examples[0].examples
    runner = doctest.DocTestRunner()
    for example in examples:
        runner.run(example)
    result = runner.summarize()
    assert result.failed == 0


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


def test_defaults_use_working_directory_without_discovery(tmp_path, monkeypatch):
    """Use the exact working directory even beneath a project marker."""
    (tmp_path / "pyproject.toml").write_text("")
    notebook_directory = tmp_path / "notebooks"
    notebook_directory.mkdir()
    monkeypatch.chdir(notebook_directory)
    assert load_config().shared.paths.raw_acquisitions_dir == str(
        notebook_directory / "data/raw"
    )
