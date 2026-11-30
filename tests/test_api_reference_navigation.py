"""Check that API navigation exposes the source package/module hierarchy."""

import ast
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "acid"
DOCS = ROOT / "docs"


def api_packages():
    """Read the acid package's entries from the configured API sidebar."""
    config = tomllib.loads((ROOT / "zensical.toml").read_text())
    reference = next(
        item["Reference"] for item in config["project"]["nav"] if "Reference" in item
    )
    api = next(item["API Reference"] for item in reference if "API Reference" in item)
    return next(item["acid"] for item in api if "acid" in item)


def source_modules(package):
    """List implementation modules, excluding initializers and execution shims."""
    return {
        path
        for path in package.glob("*.py")
        if path.name not in {"__init__.py", "__main__.py"}
        and not path.name.startswith("test_")
    }


def test_root_lists_real_packages():
    """Expose every immediate subpackage beneath the root acid package."""
    packages = {next(iter(item)) for item in api_packages()} - {"Overview"}
    expected = {f"acid.{path.parent.name}" for path in SOURCE.glob("*/__init__.py")}
    assert packages == expected


@pytest.mark.parametrize(
    "package", sorted(path.parent for path in SOURCE.glob("*/__init__.py"))
)
def test_package_lists_modules_and_nested_packages(package):
    """Keep actual module files visible and nested packages discoverable."""
    label = f"acid.{package.name}"
    entries = next(item[label] for item in api_packages() if label in item)
    navigation = {key: value for entry in entries for key, value in entry.items()}
    modules = source_modules(package)
    nested = sorted(path.parent for path in package.glob("*/__init__.py"))
    assert set(navigation) == {"Overview"} | {p.name for p in modules} | {
        f"{label}.{p.name}" for p in nested
    }
    for module in modules:
        page = DOCS / navigation[module.name]
        assert page.is_file()
        assert f"::: {label}.{module.stem}\n" in page.read_text()
    for child in nested:
        # Nested package modules belong to its overview rather than the parent menu.
        overview = DOCS / navigation[f"{label}.{child.name}"]
        assert overview.is_file()
        for module in source_modules(child):
            assert f"::: {label}.{child.name}\n" in overview.read_text()
            assert (overview.parent / f"{module.stem}.md").is_file()


@pytest.mark.parametrize("initializer", sorted(SOURCE.rglob("__init__.py")))
def test_package_description_is_rendered_from_source(initializer):
    """Render every package's own documentation without copying its summary."""
    relative = initializer.parent.relative_to(SOURCE)
    name = ".".join(("acid", *relative.parts))
    docstring = ast.get_docstring(ast.parse(initializer.read_text()))
    assert docstring
    pages = [
        page
        for page in (DOCS / "reference/api_reference").rglob("*.md")
        if f"::: {name}\n" in page.read_text()
    ]
    assert len(pages) == 1
    assert docstring.splitlines()[0] not in pages[0].read_text()
