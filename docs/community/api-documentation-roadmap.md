# API documentation roadmap

The [API reference](../reference/api_reference/index.md) renders package and module docstrings from `src/acid`. Maintain descriptions there; do not create parallel inventories or copied summaries in Markdown. Navigation follows the package hierarchy and keeps nested modules on their package overview.

## Remaining audits

1. **I/O and metadata:** named axes, time support, channel identity, image/label loading, file selection, metadata schemas, and errors.
2. **Data preparation and image processing:** splitting, configuration consumers, extraction, background correction, filtering, resizing, and scaling.
3. **Segmentation and QC:** model interfaces, channels, labels, dtypes, metric definitions, flags, and failures.
4. **Feature extraction and measurement:** formulas, references, feature columns, units, numerical edge cases, and label/row identity.
5. **Pipeline, visualization, utilities:** orchestration, result records, CLI relationships, plotting, and file side effects.

For each area, inspect exports, callers, and tests; apply the [docstring standard](docstrings.md), add executable synthetic examples, and verify the generated reference. Inclusion in the reference does not mean every callable contract has been audited. Test modules and execution shims remain outside the callable API; experimental code must be identified in its source documentation.

Keep existing import paths and scientific behavior. Handle algorithmic defects separately, with appropriate tests and real-image validation when measurements change.
