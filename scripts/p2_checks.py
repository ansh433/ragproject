"""Kept for the experiment scripts: the checks now live in app/checks.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.checks import *  # noqa: E402,F401,F403
from app.checks import _is_year, _label_words  # noqa: E402,F401
