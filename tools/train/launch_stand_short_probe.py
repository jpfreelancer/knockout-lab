"""Backward-compatible re-export of launch_short_probe (stand-era module name)."""
from tools.train.launch_short_probe import (  # noqa: F401
    assert_exact_epochs,
    main,
    resolve_experiment,
)
