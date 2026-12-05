"""Deprecated entrypoint. Forwards to ``recipe.TOLD.main``."""

from recipe.TOLD.main import *  # noqa: F401,F403
from recipe.TOLD.main import main

if __name__ == "__main__":
    main()
