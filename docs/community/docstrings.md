# Docstring guide

Write documentation in Python docstrings. API Markdown pages render those docstrings with mkdocstrings; do not copy descriptions, export lists, or function summaries into Markdown.

## Structure

Follow [PEP 257](https://peps.python.org/pep-0257/#multi-line-docstrings) for structure and Google style for sections:

- Use a one-line summary ending with a period, then a blank line before further detail. Use imperative summaries for functions and methods.
- Use triple double quotes, with closing quotes on their own line for multi-line docstrings. Use a raw string when the docstring contains backslashes.
- Package `__init__.py` docstrings describe the package’s purpose and shared conventions. Generate child-module and subpackage summaries from their own docstrings.
- Module docstrings describe purpose, shared behavior, side effects, and limitations. Member inventories are optional; prefer generated summaries to duplicated descriptions.
- Class docstrings describe public methods, attributes, state, and any subclass interface. Document constructor arguments on `__init__` and individual methods in their own docstrings.
- Put short descriptions of class attributes in a Google `Attributes:` section; render them as a compact table on the class page. Reserve separate attribute entries for members that need their own detailed documentation.

## Callable contracts

Use applicable Google sections and omit empty ones:

| Section | Content |
| --- | --- |
| `Args:` | Every parameter, accepted values, meaningful defaults, `None`, keyword-only arguments, and forwarded options. Prefer signature annotations for types. |
| `Returns:` / `Yields:` | Returned or yielded values, including tuple components, shape, dtype, units, ordering, and ownership. |
| `Raises:` | Caller-relevant exceptions and their conditions, including propagated dependency errors. |
| `Attributes:` | Public state users can inspect or configure. |
| `Examples:` | Deterministic, executable examples with observable results. |
| `Notes:` | Relevant side effects, limitations, formulas, references, and interpretation. |

For scientific APIs, document applicable axes, time support, channel identity, dtype/range, NaNs, empty inputs, label/background conventions, table columns, mutation, and file overwrites. Name the configuration section and keys consumed. Describe current behavior; track scientific defects separately rather than changing algorithms during documentation work.

## Rendering and examples

Package and module pages use the mkdocstrings root heading as their single page title; do not add a Markdown heading for the same symbol. The root package overview generates its subpackage table with `summary.modules`; each package index generates an immediate-module table with `summary.modules`, explicit members, and the `.py` suffix. Descriptions come from the first line of each child’s docstring, so do not repeat module inventories in package docstrings. Keep the root introduction in `acid/__init__.py` without copying child descriptions. Keep the sidebar shallow: root package → package → immediate module; nested packages link to their own overview.

Use source-level references such as `[loader.py][acid.config.loader]`. Render functions and classes inline on their owning module’s page; methods remain with their class. Select members explicitly to avoid rendering imported objects or private helpers. Preserve old page URLs with redirects when moving entries; do not add visible blocks of legacy API links.

Use synthetic arrays or temporary files in examples; require no private ND2 data, network, or GPU. Execute examples through pytest. The [configuration loader](../reference/api_reference/config/loader.md) is the maintained pilot.

## Verification

Run focused tests, the required full suite for Python changes, Ruff lint/format checks, a strict documentation build, and pre-commit on changed files. Check generated links, anchors, and rendered sections. Report commands, results, skips, and blockers. See the [audit roadmap](api-documentation-roadmap.md) for remaining contract reviews.
