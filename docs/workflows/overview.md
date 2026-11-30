# Workflow Overview

ACID processes fixed-sample microscopy acquisitions through reusable modules in `src/acid`. Run stages interactively with the [refactored notebooks](notebooks.md) or orchestrate them with the [Snakemake pipeline](snakemake.md). The [API overview](../reference/api_reference/index.md) describes package responsibilities; the diagram below describes data flow.

## Pipeline flow

```mermaid
flowchart TD
    YAML[Experiment YAML and packaged defaults] --> Config[Resolved configuration and output snapshot]
    Raw[Raw ND2 acquisitions] --> Extract[FOV extraction]
    Extract --> Images[Extracted FOV images]
    Extract --> M1[part_1 metadata]
    M1 --> Split[Dataset splitting]
    Split --> M2[part_2 metadata]
    M2 --> QC[Quality measurement and flags]
    Images --> QC
    QC --> M3[part_3 metadata and QC reports]
    M3 --> Estimate[Background estimation]
    Images --> Estimate
    Estimate --> Background[Background functions and part_4a metadata]
    Background --> Correct[Background correction]
    Images --> Correct
    Correct --> Corrected[Corrected FOV images and part_4b metadata]
    Corrected --> Segment[Object segmentation]
    Segment --> Masks[Label masks and part_5 metadata]
    Masks --> Features[Feature extraction]
    Corrected --> Features
    Features --> Tables[Per-FOV feature tables and part_6 metadata]
    Config -. settings for all stages .-> Extract
    Config -.-> Split
    Config -.-> QC
    Config -.-> Estimate
    Config -.-> Correct
    Config -.-> Segment
    Config -.-> Features
```

The diagram summarizes handoffs; row selection and failure handling are stage-specific. In the current workflow, QC, correction, and segmentation select training FOVs; background estimation uses unflagged FOVs. Feature extraction processes the supplied metadata rows. See the [configuration guide](../reference/configuration.md) and [Snakemake pipeline](snakemake.md) for selection and output rules.

## Metadata and image identity

Stage metadata links acquisition identifiers and FOV filenames to corrected images, label masks, and feature tables. A successful metadata write does not imply that every FOV succeeded; inspect result records and failure reports. Notebook outputs can include date prefixes, while Snakemake uses stable stage metadata names.

Acquisition axes must be read by name and preserved in metadata. Time points must not be interpreted as FOVs or channels. A workflow that cannot process multiple time points must reject that acquisition before writing derived results; configuration loading alone cannot establish compatibility.
