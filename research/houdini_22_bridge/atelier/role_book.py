# SPDX-License-Identifier: MIT
"""A reusable cast sheet. Every visual choice can be edited before another fitting."""

from __future__ import annotations

from dataclasses import asdict, fields

from . import role_sheet

# Full linear midtones. Preserve the original yarn contrast in all palettes.
WOOL = (
    ((0.059, 0.031, 0.019), (0.841, 0.643, 0.432), (0.121, 0.059, 0.034)),
    ((0.021, 0.052, 0.053), (0.723, 0.654, 0.511), (0.032, 0.033, 0.026)),
    ((0.092, 0.028, 0.025), (0.748, 0.55, 0.379), (0.042, 0.024, 0.026)),
    ((0.035, 0.038, 0.087), (0.698, 0.677, 0.659), (0.018, 0.026, 0.056)),
    ((0.119, 0.067, 0.034), (0.639, 0.546, 0.381), (0.060, 0.036, 0.026)),
    ((0.043, 0.072, 0.034), (0.848, 0.743, 0.506), (0.066, 0.055, 0.031)),
)


def record(r):
    """Publish resolved visual controls, never a private role biography."""
    return {
        "role_id": r.key,
        "identity": {"full_name": r.name, "age": r.age},
        "biometrics": {
            "height_cm": r.height_cm,
            "face_dna": asdict(r.face),
            "figure": asdict(r.build),
            "skin_melanin": r.melanin,
        },
        "grooming": {
            "hair_style": r.hair,
            "hair_melanin": r.depth,
            "hair_redness": r.red,
            "gray_mix": r.silver,
            "eye_color": r.eyes,
            "stubble_density": r.stubble,
        },
        "wardrobe": {
            "outer_rgb": list(r.vest),
            "inner_rgb": list(r.shirt),
            "trouser_rgb": list(r.trousers),
            "accessories": {"headwear": r.hat, "glasses": r.glasses},
        },
        "animation_profile": {
            **asdict(r.walk),
            "resting_facs": {"Smile": r.smile, "BrowRaise": max(0, r.brow), "BrowFurrow": max(0, -r.brow)},
        },
    }


def players(count, seed):
    """Stable per-seat random streams so extending the cast never recasts a lead."""
    import random

    if count < 1 or not 0 <= seed < 2**32:
        raise ValueError("Choose a positive number of players and a 32-bit unsigned seed")
    for i in range(count):
        rng = random.Random((seed << 16) + i)

        def between(low, high, rng=rng):
            return round(rng.uniform(low, high), 4)

        def vary(record, rng=rng):
            return {f.name: round(rng.triangular(-0.86, 0.86), 4) for f in fields(record)}

        face = vary(role_sheet.Face)
        frame = vary(role_sheet.Build)
        frame["frame"] = between(-0.19, 0.18) if i % 2 == 0 else between(0.68, 1.0)
        haircut = (
            rng.choice(("swept_bob", "long_layered", "pageboy", "soft_waves"))
            if i % 4 < 2
            else rng.choice(("curly_crop", "neat_part", "short_textured"))
        )
        age = rng.randint(21, 73)
        grey = max(0.0, min(1.0, (age - 46) / 28.0 + between(-0.19, 0.29)))
        coat, shirt, serge = WOOL[(seed + i) % len(WOOL)]
        key = f"C{seed:08X}-{i + 1:03d}"
        yield role_sheet.role(
            {
                "role_id": key,
                "identity": {"full_name": f"Player {i + 1:02d}", "age": age},
                "biometrics": {
                    "height_cm": round(rng.uniform(155, 191), 1),
                    "face_dna": face,
                    "figure": frame,
                    "skin_melanin": between(0.12, 0.91),
                },
                "grooming": {
                    "hair_style": haircut,
                    "eye_color": rng.choice(tuple(role_sheet.IRISES)),
                    "hair_melanin": between(0.32, 0.99),
                    "hair_redness": between(0.09, 0.76),
                    "gray_mix": round(grey, 4),
                    "stubble_density": between(0.34, 0.92) if i % 4 == 3 else 0,
                },
                "wardrobe": {
                    "outer_rgb": list(coat),
                    "inner_rgb": list(shirt),
                    "trouser_rgb": list(serge),
                    "accessories": {
                        "headwear": "fedora" if i % 5 == 1 else "none",
                        "glasses": ("none", "thin_metal_rect", "tortoiseshell_round", "none")[i % 4],
                    },
                },
                "animation_profile": {
                    "resting_facs": {"Smile": between(0.0, 0.72), "BrowRaise": between(0.0, 0.41)},
                    "arm_swing_deg": between(14, 33),
                    "arm_clearance_deg": between(0, 2.5),
                    "elbow_base_deg": between(12, 24),
                    "pelvis_bob_m": between(0.015, 0.032),
                    "pelvis_sway_deg": between(3.2, 7.3),
                    "pelvis_twist_deg": between(5.7, 11.7),
                    "spine_pitch_deg": between(-2.5, 5.4),
                    "chest_twist_deg": between(6, 11),
                    "head_pitch_deg": between(-4.5, 4.7),
                    "mood_hand_curl": between(17.0, 34.0),
                    "smile_peak": between(0.5, 1.0),
                    "smile_delay_frames": between(-5.25, 5.25),
                },
            }
        )
