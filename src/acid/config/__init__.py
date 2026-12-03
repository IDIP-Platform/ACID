"""Load experiment configuration and record output settings.

Combine packaged defaults with an optional experiment override, resolve
configuration references and paths, and validate selected settings.
Save the resolved configuration as a snapshot to record the settings
associated with an experiment.
"""

from .loader import load_config
from .snapshot import ensure_config_snapshot

__all__ = ["ensure_config_snapshot", "load_config"]
