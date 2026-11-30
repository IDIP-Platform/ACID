"""Execute the configuration API's published examples with pytest."""

import doctest

import pytest
from omegaconf.errors import ReadonlyConfigError

from acid.config import load_config, loader


@pytest.mark.parametrize("function", [loader.load_config, loader.prepare_output])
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


def test_loading_is_readonly_and_does_not_write(tmp_path, capsys):
    """Keep configuration preview independent from output preparation."""
    config = load_config(project_root=tmp_path, preview=False)
    assert list(tmp_path.iterdir()) == []
    assert capsys.readouterr().out == ""
    with pytest.raises(ReadonlyConfigError):
        config.experiment.id = "changed"

    load_config(project_root=tmp_path)
    preview = capsys.readouterr().out
    assert "Experiment: default" in preview
    assert "Resolved directories:" in preview
    assert list(tmp_path.iterdir()) == []


def test_root_discovery_failure(tmp_path, monkeypatch):
    """Require an explicit root when no parent contains pyproject.toml."""
    # Use a directory whose ancestors do not contain a repository marker.
    assert not any((parent / "pyproject.toml").exists() for parent in tmp_path.parents)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="pass project_root explicitly"):
        load_config(preview=False)
