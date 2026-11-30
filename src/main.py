"""Preview a pipeline configuration without processing images."""

import argparse
from pathlib import Path

from acid.config import load_config


def main() -> None:
    """Display resolved settings without processing images."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config",
        nargs="?",
        type=Path,
        help="Override inside configs/; omit for defaults",
    )
    args = parser.parse_args()
    load_config(args.config, show_config=True)


if __name__ == "__main__":
    main()
