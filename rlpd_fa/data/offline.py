"""Offline dataset loading with failure annotations.

Mirrors ``reference/upstream_jax/rlpd/data/d4rl_datasets.py`` and
``binary_datasets.py`` as recorded in ``docs/upstream_spec.md`` section
6 (action clipping, masks, episode-boundary detection), then adds
failure flags and horizon labels per ``docs/implementation_spec.md``
section 7. Adroit AWAC data is read from ``$RLPD_DATA_DIR/awac-data``.
"""

from rlpd_fa import types


def load_offline(task: str) -> types.OfflineData:
    """Loads and annotates the offline dataset for a task.

    Args:
        task: Environment name; D4RL tasks load through
            ``d4rl.qlearning_dataset``, pen-binary through the AWAC
            files, with BC data included per the configuration.

    Returns:
        The annotated transitions.

    Raises:
        FileNotFoundError: If required dataset files are missing.
    """
    raise NotImplementedError
