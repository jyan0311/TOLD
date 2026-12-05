"""Deprecated shim. Prefer ``recipe.TOLD`` (shared chat + reasoning package)."""

import warnings

warnings.warn(
    "recipe.TOLD_IGD is deprecated; import recipe.TOLD instead "
    "(reasoning scripts live under recipe/TOLD/reasoning/).",
    DeprecationWarning,
    stacklevel=2,
)
