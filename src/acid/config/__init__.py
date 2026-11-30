"""Load experiment configuration and record output settings."""

from .loader import load_config
from .snapshot import ensure_config_snapshot

__all__ = ["ensure_config_snapshot", "load_config"]
