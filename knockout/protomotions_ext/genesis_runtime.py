"""Genesis integration shims required for training on the vendored stack.

Eval applies these from knockout.eval.harness; training loads them via the
experiment module so train_agent needs no vendor edits."""
from __future__ import annotations

from knockout.eval.harness import _patch_genesis_contact_buf_return_type


def apply_genesis_integration_shims() -> None:
    _patch_genesis_contact_buf_return_type()
