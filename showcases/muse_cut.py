# SPDX-License-Identifier: MIT
"""Picture edits shared by the Houdini timeline and the offline projector."""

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


# Order follows the physical surface selector after the filmed material.
SURFACES = ("clay", "bare", "groom")

# The stills retain the original camera and gate for each film.
STILLS = {
    "relais": ("Le-Relais", 144, (3840, 1920)),
    "verriere": ("La-Verriere", 144, (3840, 1920)),
    "papillon": ("Le-Papillon", 144, (3840, 1920)),
    "secret": ("Le-Secret", 144, (3840, 1920)),
    "doublure": ("La-Doublure", 360, (3888, 2160)),
    "smile": ("Le-Sourire", 96, (3888, 2160)),
    "bleue": ("Heure-Bleue", 144, (3840, 1920)),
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


class Film(NamedTuple):
    study: str
    stem: str
    size: tuple[int, int]
    count: int
    reels: dict[str, tuple[str, str, tuple[int, int]]]
    cuts: tuple[Cut, ...]
    notes: str


TOUR = Film("tour", STEM, SIZE, COUNT, REELS, EDIT, "Tour.md")

# Change rooms four frames before the right heel lands. This keeps
# both shoes inside the gate and carries the same step into the arcade.
SCOPE = (1920, 960)
FIL = Film(
    "fil",
    "Le-Fil-Rouge",
    SCOPE,
    15 * 24,
    {k: (STILLS[k][0], k, SCOPE) for k in ("verriere", "papillon", "relais")},
    (
        Cut("verriere", 1, 115, "The glasshouse"),
        Cut("papillon", 27, 144, "Paper wings"),
        Cut("relais", 18, 144, "The velvet curtain"),
    ),
    "Fil.md",
)


def source_for(key, *, sculpt=False, film=TOUR):
    """Keep the cue and its timing stable when replacing both ends of Le sourire."""
    name = film.reels[key][0]
    return ("visage", name + "-Refit") if sculpt and key == "sourire" else (key, name)


def plan(film=TOUR):
    """All numbers are inclusive and start at one, including source in-points."""
    first = 1
    for cue in film.cuts:
        _, study, scale = film.reels[cue.key]
        last = first + cue.end - cue.start
        # Retain headroom across the park cut from the bench to the woman.
        tops = (
            [[first, 82], [first + 48, 24]]
            if study == "poste"
            else [[first, (scale[1] - film.size[1]) // 2]]
        )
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
    if first != film.count + 1:
        raise ValueError("Unexpected running time")


def detail_path(study, camera, frames=None):
    """Follow points projected from the actor in the uncut camera gate."""
    if study not in {spec[1] for spec in REELS.values()} or not camera.get("size"):
        return []
    width, height = camera["size"]
    offsets = {name: 3 * i for i, name in enumerate(camera["names"])}

    def subject(n):
        if study == "poste":
            return ("Centre",) if n < 49 else ("Left eye", "Right eye", "Nose")
        if study == "signet":
            return ("finger2-3.R", "finger4-1.R")
        if study == "passante":
            return ("foot.L", "foot.R") if n < 28 else ("eye.L", "eye.R")
        if study == "doublure" and 73 <= n <= 120:
            return ("Bookmark · Index pad", "Bookmark · Garnet")
        if study == "doublure" and 265 <= n <= 328:
            return ("Answer · Index pad", "Visitor · Index pad")
        if study == "bleue":
            role = "Promenade"
        elif study == "miroir" or n > 264:
            role = "Answer"
        elif n > 120:
            role = "Salute"
        else:
            role = "Conjuror" if study == "smile" and (n < 10 or n > 58) else "Reader"
        return (role + " · Left iris", role + " · Right iris")

    points = []
    for n in frames if frames is not None else range(1, len(camera["frames"]) + 1):
        marks = camera["frames"][n - 1].get("marks", ())
        visible = []
        for label in subject(n):
            j = offsets.get(label)
            if j is None or j + 3 > len(marks):
                continue
            x, y, depth = marks[j : j + 3]
            if depth > 0 and 0 <= x < width and 0 <= y < height:
                visible.append((x / width, y / height))
        points.append([round(sum(axis) / len(axis), 7) for axis in zip(*visible)] if visible else None)
    return points


def cut_path(shots, entries, size=SIZE):
    """Carry the point through the edit at its original exposure, including the low camera."""
    result = []
    w, h = size
    for shot in shots:
        points = entries[shot["key"]].get("centres")
        sx, sy = shot["scale"]
        for n in range(shot["first"], shot["last"] + 1):
            point = points and points[n - shot["first"] + shot["source"] - 1]
            if not point:
                result.append(None)
                continue
            top = next(y for f, y in reversed(shot["tops"]) if f <= n)
            x, y = point
            result.append([round((x * sx - (sx - w) // 2) / w, 7), round((y * sy - top) / h, 7)])
    return result
