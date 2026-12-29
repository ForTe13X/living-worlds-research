# SPDX-License-Identifier: MIT
"""Fixtures for checks that run without Houdini or Blender."""

import sys
from pathlib import Path
from types import SimpleNamespace

# Use the same import root as render_atelier.py, once per interpreter.
BRIDGE = Path(__file__).resolve().parents[2] / "research" / "houdini_22_bridge"
if str(BRIDGE) not in sys.path:
    sys.path.insert(0, str(BRIDGE))


def pose(turn=True, **changes):
    from atelier import sitting

    return SimpleNamespace(**(sitting.presets(turn) | changes))


def review(test):
    """Defer expensive sweeps and file round trips only in the edit command."""
    test.review = True
    return test
