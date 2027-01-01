# SPDX-License-Identifier: MIT
"""À ton tour. Picture edits shared by the Houdini timeline and offline projector."""

from __future__ import annotations

from typing import NamedTuple

STEM = "A-Ton-Tour"
SIZE = (1920, 1024)
COUNT = 33 * 24

# Programme key, source folder, study, size before the final centre cut.
# Each scale retains the native aspect exactly, including the two wider gates.
REELS = {
    "sourire": ("Le-Sourire", "smile", (1926, 1070)),
    "poste": ("Poste-Restante", "poste", (1920, 1152)),
    "signet": ("Le-Signet", "signet", (1924, 1040)),
    "passante": ("La-Passante", "passante", (1924, 1040)),
    "encore": ("Second-Sitting", "doublure", (1926, 1070)),
    "miroir": ("Le-Miroir", "miroir", (1924, 1040)),
    "bleue": ("Heure-Bleue", "bleue", (2048, 1024)),
}


class Cut(NamedTuple):
    key: str
    start: int
    end: int
    title: str


# Keep the walk on the same foot through both changes of scenery.
# The two mirror takes lift opposite hands at the same instant. The
# last shot completes the smile begun in the first.
EDIT = (
    Cut("sourire", 1, 48, "Two sitters"),
    Cut("poste", 1, 216, "The calling card"),
    Cut("signet", 1, 72, "Between the pages"),
    Cut("passante", 1, 39, "The bookshop"),
    Cut("encore", 160, 248, "A change of scene"),
    Cut("passante", 129, 144, "The hat"),
    Cut("miroir", 1, 41, "Behind the glass"),
    Cut("encore", 294, 323, "The touch"),
    Cut("miroir", 72, 120, "The other hand"),
    Cut("bleue", 1, 144, "The arcade"),
    Cut("sourire", 49, 96, "Your turn"),
)


def plan():
    """All numbers are inclusive and start at one, including source in-points."""
    first = 1
    for cue in EDIT:
        _, study, scale = REELS[cue.key]
        last = first + cue.end - cue.start
        # Retain headroom across the park cut from the bench to the woman.
        tops = [[first, 82], [first + 48, 24]] if study == "poste" else [[first, (scale[1] - SIZE[1]) // 2]]
        yield {
            "key": cue.key,
            "study": study,
            "title": cue.title,
            "first": first,
            "last": last,
            "source": cue.start,
            "scale": list(scale),
            "tops": tops,
        }
        first = last + 1
    if first != COUNT + 1:
        raise ValueError("Unexpected running time")
