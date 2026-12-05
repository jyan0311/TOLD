"""Backward-compatible alias for ``gad_losses``.

Prefer::

    from recipe.TOLD.gad_losses import igd_distill_loss, gad_distill_loss
"""

from .gad_losses import gad_distill_loss, igd_distill_loss

__all__ = ["igd_distill_loss", "gad_distill_loss"]
