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
_REQUIRED = ("sole.L", "sole.R", "heel.L", "heel.R", "gaze.L", "gaze.R")


def relay(camera, info):
    """Bind the world survey to these exact entrances and the eye path in the camera log."""
    names = camera["names"]
    frames = camera["frames"]
    end = (*PAPER, *_REQUIRED) if info.get("study") == "papillon" else _REQUIRED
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
    if study == "relais" and mark in PAPER:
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
