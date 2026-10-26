"""Compiler settings for reproducible web demo builds.

Empty flags override host-specific Cargo configuration. Callers can set the build job count,
target directory and debug profiles.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

CLEARED = ("LD_PRELOAD",)
FIXED = {
    "CARGO_ENCODED_RUSTFLAGS": "",
    "CARGO_INCREMENTAL": "0",
    "RUSTC_WORKSPACE_WRAPPER": "",
    "RUSTC_WRAPPER": "",
    "RUSTFLAGS": "",
}
DEFAULT_BUILD_JOBS = "2"


def declared_environment(base: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a copy of ``base`` (default: this process) with the declared map applied."""
    env = dict(os.environ if base is None else base)
    for key in CLEARED:
        env.pop(key, None)
    env.update(FIXED)
    if not env.get("CARGO_BUILD_JOBS"):
        env["CARGO_BUILD_JOBS"] = DEFAULT_BUILD_JOBS
    return env
