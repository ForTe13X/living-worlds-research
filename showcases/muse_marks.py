# SPDX-License-Identifier: MIT
"""Present small subsets of filmed USD measurements without projecting a second rig."""

from __future__ import annotations

import math

# Keep joint names here rather than inferring anatomy from array offsets.
_BODY = {
    "root": "Pelvis",
    "neck01": "Neck",
    "upperarm01": "Shoulder",
    "lowerarm01": "Elbow",
    "wrist": "Wrist",
    "upperleg01": "Hip",
    "lowerleg01": "Knee",
    "foot": "Ankle",
    "sole": "Sole",
    "heel": "Heel",
    "toe1-1": "Toe",
    "eye": "Eye",
}
_FACE = (
    "Left iris",
    "Right iris",
    "Left cheek",
    "Right cheek",
    "Nose",
    "Left lip",
    "Right lip",
    "Incisor",
    "Chin",
    "Front curl",
)
PAPER = ("Index nail", "Paper keel", "Left wing", "Right wing")
REACTION = (
    "Left iris",
    "Left upper lid",
    "Left lower lid",
    "Right iris",
    "Right upper lid",
    "Right lower lid",
    "Left cheek",
    "Right cheek",
    "Nose",
    "Left lip",
    "Upper lip",
    "Right lip",
    "Lower lip",
    "Incisor",
    "Chin",
)
_REQUIRED = ("sole.L", "sole.R", "heel.L", "heel.R", "gaze.L", "gaze.R")


def entrances(info, roster, *, solo):
    """Use the very same six-second schedule in the editor and the projector."""
    schedule = info["entrances"]
    centres = info["centres"]
    first = 1
    if len(schedule) != (1 if solo else 6):
        raise ValueError("Expected one player" if solo else "Expected the six entrances")
    for cut in schedule:
        if cut["player"] not in roster or cut["first"] != first or not first <= cut["last"] <= 144:
            raise ValueError("Invalid change of player")
        first = cut["last"] + 1
    if (
        first != 145
        or [c["player"] for c in schedule] != info["players"]
        or len(centres) != 144
        or any(not isinstance(p, list) or len(p) != 2 or not all(0 <= v <= 1 for v in p) for p in centres)
    ):
        raise ValueError("The camera and cast must share the full shot")
    return schedule


def relay(camera, info):
    """Bind the world survey to these exact entrances and the eye path in the camera log."""
    names = camera["names"]
    frames = camera["frames"]
    extra = {"papillon": PAPER, "secret": REACTION}.get(info.get("study"), ())
    end = (*extra, *_REQUIRED)
    if (
        len(set(names)) != len(names)
        or len(names) != 104 + len(end)
        or tuple(names[104:]) != end
        or camera["size"] != [info["width"], info["height"]]
        or len(frames) != len(info["centres"])
    ):
        raise ValueError("Incompatible blocking survey")
    for segment in info["entrances"]:
        for i in range(segment["first"] - 1, segment["last"]):
            row = frames[i]
            xyz = row["world"]
            p = row["marks"]
            if (
                row["player"] != segment["player"]
                or len(xyz) != 3 * len(names)
                or len(p) != len(xyz)
                or not all(math.isfinite(v) for array in (xyz, p) for v in array)
                or any(v <= 0 for v in p[2::3])
                or any(
                    abs((p[-6 + j] + p[-3 + j]) / 2 - c * extent) > 0.002
                    for j, (c, extent) in enumerate(zip(info["centres"][i], camera["size"], strict=True))
                )
            ):
                raise ValueError(f"Blocking differs from the photographed player at frame {i + 1}")
            if extra == REACTION and i + 1 <= 121:
                upper = names.index("Upper lip") * 3
                lower = names.index("Lower lip") * 3
                if math.dist(xyz[upper : upper + 3], xyz[lower : lower + 3]) > 1e-6:
                    raise ValueError(f"Open lips in the held smile at frame {i + 1}")
            if info.get("study") == "papillon" and 96 <= i + 1 <= 111:
                # These points come from two independent geometry bindings.
                # Contact has to hold in metres and in the photographed gate.
                a = 104 * 3
                gap = math.dist(xyz[a : a + 3], xyz[a + 3 : a + 6])
                if gap > 5e-6 or math.dist(p[a : a + 2], p[a + 3 : a + 5]) > 0.05:
                    raise ValueError(f"The paper left the fingernail at frame {i + 1}")
    return survey("relais", camera)


def label(study, mark):
    if study == "signet":
        if mark == "wrist.R":
            return "Wrist"
        if mark.startswith("finger") and mark.endswith("-3.R"):
            return ("Thumb", "Index", "Middle", "Ring", "Little finger")[int(mark[6]) - 1]
        return
    if study == "poste":
        return (
            mark
            if mark in ("Centre", "Left eye", "Right eye", "Nose", "Upper lip", "Lower lip", "Chin")
            else None
        )
    if study == "miroir":
        return mark if mark != "Ring" else None
    if study == "relais" and (mark in PAPER or mark in REACTION):
        return mark
    if mark in _FACE or mark in ("Index pad", "Left sole", "Right sole", "Garnet"):
        return mark
    joint, _, side = mark.partition(".")
    if joint in _BODY and (joint != "eye" or study in ("relais", "passante")):
        prefix = {"L": "Left ", "R": "Right ", "": ""}[side]
        return prefix + (_BODY[joint].lower() if prefix else _BODY[joint])


def survey(study, camera):
    """Compact tracks for local, file:// playback. Keep the full precision source linked."""
    w, h = camera["size"]
    names = {}
    for i, key in enumerate(camera["names"]):
        role, _, mark = str(key).rpartition(" · ")
        if mark in ("eye.L", "eye.R") and "Left upper lid" in camera["names"]:
            continue
        caption = label(study, mark)
        if caption:
            names[key] = (i * 3, role, mark, (role + " · " if role else "") + caption)
    if not names:
        return None

    # Use only the current performer. A track may remain inside frame
    # through hair, cloth or a wipe. Projection does not imply visibility.
    samples = []
    for f, row in enumerate(camera["frames"], 1):
        batch = []
        marks = row["marks"]
        for i, role, mark, _ in names.values():
            if (
                role
                and "active" in row
                and role not in row["active"]
                or (study == "poste" and (mark == "Centre") != (f < 49))
            ):
                batch.append(None)
                continue
            x, y, z = marks[i : i + 3]
            if z <= 0 or not (0 <= x < w and 0 <= y < h):
                batch.append(None)
                continue
            point = [round(x, 2), round(y, 2)]
            if study == "relais" and mark in _REQUIRED[:4]:
                point.append(round(row["world"][i + 1] * 1000, 2))
            batch.append(point)
        samples.append(batch)

    pairs = [("root", "neck01")]
    if study == "relais" and "Paper keel" in names:
        pairs.extend([("wrist.R", "Index nail"), ("Left wing", "Paper keel"), ("Paper keel", "Right wing")])
    for side in (".L", ".R"):
        for start, route in (
            ("root", ("upperleg01", "lowerleg01", "foot", "toe1-1")),
            ("neck01", ("upperarm01", "lowerarm01", "wrist")),
        ):
            for dst in route:
                pairs.append((start, dst + side))
                start = dst + side
    index = {name: i for i, name in enumerate(names)}
    links = [[index[a], index[b]] for a, b in pairs if a in index and b in index]
    return {"labels": [row[3] for row in names.values()], "links": links, "samples": samples}


def cut_survey(shots, entries, size):
    """Carry the measured pixels through the full-aperture cuts of Le fil rouge."""
    labels, links, samples = {}, set(), []
    for shot in shots:
        work = entries[shot["key"]]
        tracks = work["survey"]
        width, height = work["size"]
        if width * size[1] != height * size[0]:
            raise ValueError("The measured set needs its full camera aperture")
        scale = size[0] / width
        index = [labels.setdefault(label, len(labels)) for label in tracks["labels"]]
        links.update((index[a], index[b]) for a, b in tracks["links"])
        for frame in range(shot["first"], shot["last"] + 1):
            source = frame - shot["first"] + shot["source"] - 1
            row = tracks["samples"][source]
            points = {}
            for i, point in zip(index, row, strict=True):
                if point is not None:
                    x, y, *height_mm = point
                    points[i] = [round(x * scale, 2), round(y * scale, 2), *height_mm]
            samples.append(points)
    return {
        "labels": list(labels),
        "links": [list(pair) for pair in sorted(links)],
        "samples": [[points.get(i) for i in range(len(labels))] for points in samples],
    }
