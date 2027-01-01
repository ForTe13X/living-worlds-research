# SPDX-License-Identifier: MIT
"""Read a small casting sheet or the earlier v3 role generator's JSON.

Only visual controls are consumed. A target name is a description of a
measurement. Nothing in the sheet is an asset path or an instruction to run.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class Face:
    jaw_square: float = 0
    cheek_full: float = 0
    cheek_bone: float = 0
    chin_length: float = 0
    chin_depth: float = 0
    face_width: float = 0
    eye_spacing: float = 0
    eye_tilt: float = 0
    eye_size: float = 0
    brow_arch: float = 0
    nose_width: float = 0
    nose_length: float = 0
    bridge: float = 0
    lip_full: float = 0
    lip_span: float = 0
    lip_turn: float = 0
    asymmetry: float = 0
    cleft: float = 0
    eye_bag: float = 0
    nose_tip: float = 0
    cupids_bow: float = 0


@dataclass(frozen=True)
class Build:
    shoulder: float = 0
    chest: float = 0
    waist: float = 0
    seat: float = 0
    frame: float = 0


@dataclass(frozen=True)
class Walk:
    """Physical measurements in the earlier role sheets. Cadence is set on stage."""

    arm_swing_deg: float = 23.0
    arm_clearance_deg: float = 0.0
    elbow_base_deg: float = 18.0
    pelvis_bob_m: float = 0.024
    pelvis_sway_deg: float = 5.2
    pelvis_twist_deg: float = 8.5
    spine_pitch_deg: float = 1.0
    chest_twist_deg: float = 8.0
    head_pitch_deg: float = -1.25
    mood_hand_curl: float = 23.0
    smile_peak: float = 1.0
    smile_delay_frames: float = 0.0


def walk_style(profile):
    bounds = {
        "arm_swing_deg": (5, 45),
        "arm_clearance_deg": (0, 8),
        "elbow_base_deg": (5, 40),
        "pelvis_bob_m": (0.0, 0.05),
        "pelvis_sway_deg": (0, 12),
        "pelvis_twist_deg": (0, 16),
        "spine_pitch_deg": (-10, 20),
        "chest_twist_deg": (0, 18),
        "head_pitch_deg": (-12, 18),
        "mood_hand_curl": (0, 75),
        "smile_peak": (0, 1),
        "smile_delay_frames": (-8, 8),
    }
    settings = {key: value(profile[key], *bounds[key]) for key in profile if key in bounds}
    # Interpret an earlier sheet's positive resting cues as direction for
    # the walk. Resolved measurements always record the two explicit dials.
    cues = section(profile, "resting_facs")
    if any(cues.get(k) for k in ("Smile", "BrowRaise", "BrowFurrow")):
        smile = value(cues.get("Smile", 0))
        brow = value(cues.get("BrowRaise", 0)) - value(cues.get("BrowFurrow", 0))
        settings.setdefault("smile_peak", round(min(1.0, 0.62 + 0.45 * smile + 0.09 * brow), 4))
        settings.setdefault("smile_delay_frames", round(3.6 - 7.6 * smile - 1.2 * brow, 4))
    return Walk(**settings)


@dataclass(frozen=True)
class Role:
    key: str
    name: str
    age: float
    height_cm: float
    face: Face
    build: Build
    melanin: float
    hair: str
    depth: float
    red: float
    silver: float
    stubble: float
    eyes: str
    glasses: str
    hat: str
    vest: tuple
    shirt: tuple
    trousers: tuple
    smile: float
    brow: float
    unmade: tuple
    walk: Walk = Walk()


HAIR = ("swept_bob", "short_textured", "curly_crop", "long_layered", "neat_part", "soft_waves", "pageboy")
IRISES = {
    "Deep-Chestnut": (0.053, 0.019, 0.010),
    "Warm-Brown": (0.126, 0.052, 0.021),
    "Amber-Brown": (0.148, 0.065, 0.028),
    "Amber-Hazel": (0.123, 0.069, 0.028),
    "Hazel-Green": (0.078, 0.110, 0.059),
    "Steel-Blue": (0.059, 0.102, 0.144),
    "Grey-Green": (0.102, 0.139, 0.122),
}

# The old generator stores positive magnitudes on separate directions.
# Pairs of left and right targets express one measurement in this rig.
TARGETS = {
    "chin-cleft": ("cleft", 0.94),
    "cheek-bones-out": ("cheek_bone", 0.92),
    "eye-bag": ("eye_bag", 0.95),
    "mouth-cupidsbow": ("cupids_bow", 0.94),
    "mouth-upperlip-height": ("lip_full", 0.42),
    "nose-curve-convex": ("bridge", 0.74),
    "nose-point": ("nose_tip", 0.86),
    "nose-scale-vert": ("nose_length", 0.68),
    "nose-volume": ("nose_width", 0.62),
    "torso-scale-depth": ("waist", 0.54),
    "chin-width": ("jaw_square", 0.85),
    "chin-bones": ("jaw_square", 0.54),
    "chin-prominent": ("chin_depth", 0.88),
    "chin-jaw-drop": ("chin_length", 0.83),
    "chin-triangle": ("jaw_square", -0.85),
    "head-rectangular": ("jaw_square", 0.63),
    "head-square": ("jaw_square", 0.77),
    "head-round": ("cheek_full", 0.77),
    "head-oval": ("chin_length", 0.47),
    "head-diamond": ("cheek_bone", 0.79),
    "head-invertedtriangular": ("jaw_square", -0.81),
    "head-triangular": ("jaw_square", 0.8),
    "head-scale-horiz": ("face_width", 0.85),
    "head-scale-vert": ("chin_length", 0.76),
    "cheek-bones": ("cheek_bone", 0.92),
    "cheek-volume": ("cheek_full", 0.74),
    "eye-corner2": ("eye_tilt", 0.87),
    "eye-scale": ("eye_size", 0.95),
    "eye-eyefold": ("brow_arch", 0.66),
    "nose-width3": ("nose_width", 0.78),
    "nose-greek": ("bridge", 0.75),
    "nose-length": ("nose_length", 0.9),
    "mouth-scale-horiz": ("lip_span", 0.95),
    "mouth-scale-vert": ("lip_full", 0.73),
    "mouth-upperlip-volume": ("lip_full", 0.58),
    "mouth-lowerlip-volume": ("lip_full", 0.52),
    "mouth-angles": ("lip_turn", 0.91),
    "torso-scale-horiz": ("waist", 0.79),
    "stomach-tone": ("waist", -0.47),
    "hip-scale-horiz": ("seat", 0.79),
    "hip-scale-depth": ("seat", 0.56),
    "torso-muscle-dorsi": ("shoulder", 0.63),
    "torso-muscle-pectoral": ("chest", 0.48),
}


def value(x, low=0, high=1):
    if type(x) not in (int, float) or not math.isfinite(x) or not low <= x <= high:
        raise ValueError(f"Expected a finite number in [{low}, {high}], got {x!r}")
    return x


def word(x):
    if (
        not isinstance(x, str)
        or not 1 <= len(x.strip()) <= 96
        or x != x.strip()
        or any(ord(c) < 32 for c in x)
    ):
        raise ValueError("Expected a short single-line label")
    return x


def section(parent, key):
    data = parent.get(key, {})
    if not isinstance(data, dict):
        raise TypeError(f"Expected a record for {key}")
    return data


def measurements(body, frame):
    # Use the earlier generator's own pattern block when present. A
    # direct figure.frame setting takes precedence over the block.
    muscle = value(body.get("muscle", 0.5)) - 0.5
    weight = value(body.get("weight", 0.5)) - 0.5
    extra = {
        "shoulder": 0.98 * muscle + 0.44 * weight,
        "seat": 0.7 * weight,
        "waist": 0.86 * weight - 0.46 * muscle,
        "chest": 0.59 * muscle + 0.52 * weight,
    }
    unmapped = set()
    controls = body.get("hm08_targets", [])
    if not isinstance(controls, list):
        raise TypeError("Expected a list of named targets")
    for control in controls:
        if not isinstance(control, list) or len(control) != 2:
            raise ValueError("Expected a pair of target name and strength")
        target, amount = control
        amount = value(amount, -2, 2)
        # Never use population tags to infer appearance. Individual measurements win.
        label = word(target).split("/")[-1].removesuffix(".target")
        if target.startswith(("macrodetails/", "bodyshapes/")):
            continue
        piece = re.sub("^[lr]-", "", label)
        base = re.sub("-(incr|decr|up|down)$", "", piece)
        if base not in TARGETS:
            unmapped.add(label)
            continue
        axis, k = TARGETS[base]
        sign = -1 if piece.endswith(("-decr", "-down")) else 1
        extra[axis] = extra.get(axis, 0) + k * sign * amount * (0.5 if label != piece else 1)

    def dimensions(cls, key):
        morphs = section(body, key)
        available = {f.name for f in fields(cls)}
        if set(morphs) - available:
            raise ValueError(f"Unknown {key} measures {sorted(set(morphs) - available)}")
        return cls(
            **{
                k: max(
                    -1, min(1, value(morphs.get(k, frame if k == "frame" else 0), -1, 1) + extra.get(k, 0))
                )
                for k in available
            }
        )

    return dimensions(Face, "face_dna"), dimensions(Build, "figure"), unmapped


def role(data):
    if not isinstance(data, dict):
        raise TypeError("Each role must be a JSON object")
    key = word(data.get("role_id"))
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,39}", key):
        raise ValueError("Use a short role_id beginning with a letter, then letters, digits, - or _")
    identity = section(data, "identity")
    body = section(data, "biometrics")
    groom = section(data, "grooming")
    suit = section(data, "wardrobe")
    props = section(suit, "accessories")
    profile = section(data, "animation_profile")
    cues = section(profile, "resting_facs")
    face, figure, unmade = measurements(body, 1 if identity.get("sex") == "male" else 0)

    def cloth(field):
        values = suit.get(field, [])
        if not isinstance(values, list) or len(values) not in (0, 3):
            raise ValueError(f"Supply three linear colour components for {field}")
        return tuple(value(x) for x in values)

    # The studio wardrobe is one cut. Preserve each palette, including
    # the generator's linear colours when an old hex swatch disagrees.
    for tag, item in props.items():
        if tag not in ("headwear", "glasses") and item and item != "none":
            unmade.add(word(item) if isinstance(item, str) else word(tag))
    for tag, item in cues.items():
        if tag not in ("Smile", "BrowRaise", "BrowFurrow") and item:
            unmade.add(word(tag))
    for name in ("garment_cut", "lower_cut", "textile_pattern"):
        if name in suit:
            unmade.add(word(suit[name]))
    hat = word(props.get("headwear", "none"))
    if hat not in ("none", "fedora"):
        unmade.add(hat)
        hat = "none"
    glasses = word(props.get("glasses", "none"))
    if glasses not in ("none", "thin_metal_rect", "tortoiseshell_round"):
        unmade.add(glasses)
        glasses = "none"
    haircut = word(groom.get("hair_style", "swept_bob"))
    if haircut not in HAIR:
        unmade.add(haircut)
        haircut = "swept_bob"
    iris = word(groom.get("eye_color", "Amber-Hazel"))
    if iris not in IRISES:
        unmade.add(iris)
        iris = "Amber-Hazel"
    stubble = value(groom.get("stubble_density", 0.5 if groom.get("has_stubble") else 0))
    return Role(
        key,
        word(identity.get("full_name", key)),
        value(identity.get("age", 30), 18, 90),
        value(body.get("height_cm", 178), 145, 208),
        face,
        figure,
        value(body.get("skin_melanin", 0.24)),
        haircut,
        value(groom.get("hair_melanin", 0.63)),
        value(groom.get("hair_redness", 0.42)),
        value(groom.get("gray_mix", 0)),
        stubble,
        iris,
        glasses,
        hat,
        cloth("outer_rgb"),
        cloth("inner_rgb"),
        cloth("trouser_rgb"),
        value(cues.get("Smile", 0)),
        value(cues.get("BrowRaise", 0)) - value(cues.get("BrowFurrow", 0)),
        tuple(sorted(unmade)),
        walk_style(profile),
    )


def read(path, select=None):
    data = json.loads(Path(path).read_bytes())
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list) or not data:
        raise ValueError("Expected a role or a nonempty array of roles")
    if any(not isinstance(row, dict) for row in data):
        raise ValueError("Expected a JSON object per role")
    by_key = {word(row.get("role_id")): row for row in data}
    if len({key.casefold() for key in by_key}) != len(data):
        raise ValueError("Use a unique role_id for each player")
    if select:
        if any(key not in by_key for key in select) or len(set(select)) != len(select):
            raise ValueError("Select distinct role IDs present in the cast sheet")
        data = [by_key[key] for key in select]
    return [role(row) for row in data]
