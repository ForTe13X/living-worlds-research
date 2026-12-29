"""Layered, swept locks, traced strands and a pinched felt crown."""

from __future__ import annotations

import numpy as np

from .forms import (
    fade,
    mix,
    noise,
    profile,
    rotation,
    sat,
    spot,
    tint,
    v3,
)

_HAT_ROTATION = rotation(1.0, 10.17, 1.62)
_HAT_CENTER = np.array([-16.9, 41.21, -55.0])


# The brim starts just inside the crown. An untrimmed inner annulus
# would run through the crown and shade the whole centre part.
INNER = 0.287


def turn_up(angle):
    # Carry the turn into the brim, the bottom of the crown and the
    # ribbon. Their relative clearance must stay fixed at the welt.
    return profile(
        angle,
        [
            (-np.pi, 0.0),
            (-1.27, 0.0),
            (-0.93, -0.71),
            (-0.72, -0.16),
            (-0.49, 0.51),
            (-0.31, 3.86),
            (-0.12, 6.53),
            (0.05, 7.3),
            (0.24, 8.16),
            (0.43, 9.28),
            (0.61, 11.71),
            (0.764, 9.47),
            (0.886, 5.25),
            (1.06, 0.24),
            (1.34, 0.0),
            (np.pi, 0.0),
        ],
    )


def brim_height(angle, v):
    # Start the turn outside the footprint of the crown. Both the hair
    # envelope and the felt use this profile in the hat's local frame.
    tip = fade(0.34, 1.18, v)
    # A worn asymmetric flange. The front left rolls up while the felt
    # behind the ear curls under. Fade to a level seam at the ribbon.
    wave = profile(
        angle,
        [
            (-np.pi, 0.0),
            (-2.75, -7.5),
            (-2.51, -20.6),
            (-2.26, -20.1),
            (-1.87, -1.9),
            (-1.52, 20.8),
            (-1.24, 23.16),
            (-0.97, 13.1),
            (-0.64, 4.6),
            (-0.4, -0.94),
            (-0.16, -1.31),
            (0.04, -1.6),
            (0.37, 0.7),
            (0.72, 3.83),
            (1.12, 5.6),
            (1.48, -4.5),
            (1.92, -8.8),
            (2.32, -3.8),
            (2.69, -1.1),
            (np.pi, 0.0),
        ],
    )
    return (
        turn_up(angle) * fade(0.98, 0.361, v)
        - 43.7 * tip * np.sin(angle) ** 2
        + 2.33 * np.sin(angle * 2.0 + 0.53) * tip
        + 1.26 * tip**4
        + 8.58 * tip**3 * fade(-0.4, -0.955, np.sin(angle))
        - 9.8 * tip * fade(0.16, 0.85, np.sin(angle))
        + wave * fade(0.42, 1.0, v)
    )


def under_hat(points):
    p = (points - _HAT_CENTER) @ _HAT_ROTATION
    x, y, z = p.transpose(2, 0, 1)
    rho = np.hypot(x / 95.0, z / 110.0)
    angle = np.arctan2(x / 95.0, z / 110.0)
    v = 0.351 + (rho - 1.0) / 0.791
    limit = brim_height(angle, v) - 6.4
    beyond = np.maximum(y - limit, 0.0)
    y -= fade(0.801, 0.944, rho) * beyond
    return p @ _HAT_ROTATION.T + _HAT_CENTER


def marcel(draw, pose):
    from .waves import comb

    comb(draw, pose, under_hat)


def flange(u, radial):
    """Shared turned-up brim in millimetres, before blocking and posing."""
    radius = (
        66.1 + (78.9 - 10.4 * fade(0.19, 0.95, np.sin(u)) - 10.71 * fade(0.43, 0.98, -np.sin(u))) * radial
    )
    radius += radial**3 * (1.47 * spot((u + 1.63) / 0.53) - 3.76 * spot((u - 1.21) / 0.449))
    depth = 78.0 + 81.0 * radial
    z = depth * np.cos(u)
    y = brim_height(u, radial) + radial**3 * (
        1.93 * spot((u - 0.19) / 0.42) + 2.66 * spot((u + 1.13) / 0.38) - 9.73 * spot((u + 2.19) / 0.36)
    )
    # Turn up the far brim. Flattening the whole ellipse here would
    # lose the opening over the temple in three-quarter view.
    curl = (
        9.851 * spot((u - 0.69) / 0.34)
        + 2.082 * spot((u - 1.037) / 0.284)
        - 10.018 * spot((u - 1.576) / 0.337)
    )
    radius += radial**3 * curl
    y += radial**3 * (
        0.623 * spot((u + 1.1) / 0.107)
        - 0.767 * spot((u + 0.734) / 0.162)
        + 1.04 * spot((u - 0.413) / 0.236)
    )
    return v3(radius * np.sin(u), y, z)


def fedora(draw, *, open_band=False):
    """A swept brim, centre crease and rolled grosgrain ribbon."""
    u = np.linspace(-np.pi, np.pi, 1289, endpoint=False)[None, :]
    v = np.linspace(0.0, 1.0, 159)[:, None]
    orient = _HAT_ROTATION
    center = _HAT_CENTER

    def crown(f, height_bias=0.0, u=u):
        pinch = spot((abs(np.sin(u)) - 0.52) / 0.28, (f - 0.74) / 0.264) * fade(0.07, 0.86, np.cos(u))
        w = profile(f, [(0.0, 95.0), (0.36, 85.0), (0.78, 76.0), (0.84, 67.0), (0.95, 33.0), (1.0, 0.5)])
        length = profile(
            f, [(0.0, 110.0), (0.45, 102.0), (0.78, 96.0), (0.865, 84.0), (0.95, 45.0), (1.0, 0.5)]
        )
        return v3(
            (w - 9.0 * pinch + height_bias) * np.sin(u),
            82.31 * f
            + turn_up(u) * fade(0.411, 0.042, f)
            + 8.41 * np.cos(2 * u) * np.sin(np.pi * f) ** 2
            - 21.7 * fade(0.801, 1.0, f)
            - 7.01 * pinch
            + 3.74 * spot((u + 0.62) / 0.32, (f - 0.79) / 0.23),
            (length - 9.0 * pinch + height_bias) * np.cos(u),
        )

    def hatgrid(name, points, fabric, color):
        draw.grid(name, points @ orient.T + center, fabric, color, wrap=True)

    colors = mix(
        tint("1e1817"),
        tint("483c38"),
        sat(
            0.51
            + 0.56 * noise(155 * u, 93 * v)
            + 0.119 * noise(26 * u, 15 * v)
            + 0.11 * noise(21 * u, 6 * v)
        ),
    )
    # Handle the folded edge of felt more sharply than the body. A few
    # old creases break the lambertian wash on the pinched front left.
    crease = -1.57 + 1.348 * v + 0.035 * np.sin(6.94 * v)
    detail = spot((u - crease) / 0.086, (v - 0.65) / 0.234)
    folded = crown(v)
    folded[..., 2] -= 7.7 * detail
    folded[..., 1] += (
        2.68 * spot((u + 0.68) / 0.32, (v - 0.77) / 0.119)
        + 0.67 * noise(u * 7.0, v * 12.6)
        + 0.047 * noise(u * 96.1, v * 47.5)
    )
    folded[..., 0] += 2.42 * detail
    # Hand-blocked felt, the near crown high and the far side tucked down.
    # The same angular stations can be inspected from any camera.
    pull = profile(
        u,
        [
            (-np.pi, 1.0),
            (-2.3, 5.24),
            (-1.52, 8.96),
            (-1.16, 6.1),
            (-0.9, 2.63),
            (-0.64, 6.39),
            (-0.46, 9.17),
            (-0.29, 11.42),
            (-0.095, 1.76),
            (0.16, -2.56),
            (0.36, -6.4),
            (0.58, -18.69),
            (0.82, -21.45),
            (1.16, -19.23),
            (1.51, -13.84),
            (2.1, -6.86),
            (np.pi, 1.0),
        ],
    )
    folded[..., 1] += pull * fade(0.28, 0.796, v) * fade(1.0, 0.82, v)
    tuck = fade(0.02, 1.16, u) * fade(2.76, 1.62, u) * fade(0.21, 0.76, v)
    # A thumb blocks out the ridge over the near temple. Ease the
    # back of the crown in towards the skull below this crease.
    folded[..., 0] += 6.11 * spot((u + 1.83) / 0.318, (v - 0.624) / 0.171)
    folded[..., 1] += (3.382 * spot((u + 0.501) / 0.104) - 2.06 * spot((u - 0.011) / 0.213)) * spot(
        (v - 0.801) / 0.121
    )
    folded[..., 0] += 2.139 * spot((u - 0.373) / 0.162, (v - 0.576) / 0.221) + 1.494 * spot(
        (u - 0.405) / 0.121, (v - 0.408) / 0.085
    )
    folded[..., 0] -= 13.29 * tuck
    folded[..., 2] -= 6.32 * tuck
    folded[..., 1] -= 6.51 * spot((u - 0.92) / 0.47, (v - 0.51) / 0.198)
    fray = 0.86 + 0.43 * noise(u * 121.0, v * 122.0, 135) + 0.29 * noise(23.0 * u, 14.59 * v, 93)
    glow = spot((u - crease - 0.125) / 0.071, (v - 0.66) / 0.231)
    color = mix(colors, tint("d2a96a"), sat(0.336 * glow * fray))
    color = mix(color, tint("d39453"), sat(0.081 * fray * spot((u + 1.37) / 0.12, (v - 0.63) / 0.39)))
    color *= (
        1.0
        - 0.34 * detail
        - 0.312 * spot((u + 0.82) / 0.401, (v - 0.59) / 0.277)
        - 0.374 * spot((u + 1.35) / 0.263, (v - 0.54) / 0.44)
    )[..., None]
    nap = noise(162.1 * u + v * 49.1, 37.62 * v + u * 3.1, 48)
    edgewear = spot((u + 0.61) / 0.19, (v - 0.65) / 0.46) + 0.65 * spot(
        (u + 1.39) / 0.29, (v - 0.47) / 0.34
    )
    color = mix(color, tint("e6b36c"), sat(0.078 * edgewear * (0.43 + nap) ** 2))
    color *= (1.0 + 0.24 * nap + 0.13 * noise(213.0 * u, 48.0 * v))[..., None]
    # Nap laid up the pinch catches the raking key. The upper lip
    # wears bright above a deeper strip of undisturbed felt.
    polish = noise((u - 0.771 * v) * 144.0, v * 53.0, 104)
    lean = -1.532 + 1.264 * v + 0.027 * np.sin(v * 5.39)
    ridge = spot((u - lean) / 0.086, (v - 0.571) / 0.394)
    slope = spot((u + 1.41 - 0.487 * (v - 0.51)) / 0.193, (v - 0.612) / 0.326)
    rim = spot((u + 1.763) / 0.084, (v - 0.61) / 0.341)
    color *= np.exp(
        -1.041 * slope
        + 0.799 * spot((u + 1.152) / 0.27, (v - 0.404) / 0.216)
        + 0.517 * spot((u - 0.033) / 0.473, (v - 0.37) / 0.21)
        - 0.47 * spot((u + 0.703) / 0.243, (v - 0.646) / 0.216)
    )[..., None]
    color = mix(color, tint("dbba83"), sat((0.226 * ridge + 0.464 * rim) * (0.673 + polish)))
    hatgrid("Crown", folded, "Felt", color)
    # A narrow welt joins crown and flange under the band.
    seam = crown(0.044, 1.27) + v3(0.86 * np.sin(u), -6.55 * v, 0.86 * np.cos(u))
    hatgrid("Welt", seam, "Ribbon", tint("291d1a"))
    # Folded grosgrain keeper above the left temple.
    a = np.linspace(-0.943, -0.893, 28)[None, :]
    a = a + 0.049 + 0.067 * (0.51 - v)
    f = 0.085 + 0.264 * v
    clip = crown(f, 4.946 + 0.514 * spot((a + 0.871) / 0.017), a)
    draw.grid("Keeper", clip @ orient.T + center, "Ribbon", tint("181217"))
    # Continue the folded felt beneath the rear quarter. The turned view
    # used to see the unlit *inside* of the crown through this opening.
    facing = 0.274 * fade(-1.27, -1.546, u) * fade(-3.07, -2.61, u)
    inner = INNER - 0.212 * fade(-0.81, -1.16, u) - facing
    if open_band:
        inner = np.full_like(inner, INNER)
    radial = inner + (1.0 - inner) * v
    brim = flange(u, radial)
    hatgrid("Brim", brim, "Felt", colors)
    worn = spot((u + 0.452) / 0.341, (v - 0.936) / 0.063)
    thread = noise(u * 137.0 + v * 13.0, 119.0 * v, 64)
    warm = mix(colors, tint("a48362"), sat(0.417 * worn * (1.0 + 0.52 * thread)))
    warm = mix(
        warm,
        tint("a09486"),
        sat(0.333 * spot((u + 0.243) / 0.354, (v - 0.912) / 0.061) * (0.76 + 0.91 * thread)),
    )
    accents = 0.052 * sat(thread + 0.076) ** 3 * (0.71 + 0.43 * noise(u * 34.0, v * 17.0))
    warm = mix(warm, tint("d4bc97"), sat(accents))
    shade = spot((u - 0.03) / 0.926)
    feather = fade(0.114, 0.91, abs(np.sin(u))) * (0.632 + 0.368 * fade(0.35, 0.85, v))
    wear = spot((u + 0.467) / 0.512, (v - 0.959) / 0.053)
    warm *= np.exp(0.853 * feather - 0.147 * shade)[..., None]
    warm = mix(warm, tint("a3907b"), sat(0.686 * wear * (1.0 + 0.593 * thread)))
    warm *= (1.0 + 0.286 * thread)[..., None]
    hatgrid("Underside", brim - [0.0, 3.0, 0.0], "Felt", warm)
    # Close the inner rim as well as the outer hem. Light can escape
    # through the opening for the head, never through the felt itself.
    roll = np.linspace(0.0, np.pi, 10)[:, None]
    lining = brim[:1] + v3(
        -np.sin(u) * 1.18 * np.sin(roll), 1.5 * (np.cos(roll) - 1.0), -np.cos(u) * 1.18 * np.sin(roll)
    )
    hatgrid("Facing", lining[::-1], "Felt", np.broadcast_to(warm[:1], lining.shape))
    edge = brim[-1:]
    edge = edge + v3(
        np.sin(u) * 1.52 * np.sin(roll), 1.5 * (np.cos(roll) - 1.0), np.cos(u) * 1.52 * np.sin(roll)
    )
    hem = mix(
        tint("261d19"),
        tint("997454"),
        sat(
            0.083
            + 0.253 * noise(u * 115.0, roll * 1.7, 51)
            + 0.716 * spot((u + 1.59) / 0.34)
            + 0.58 * spot((u + 0.535) / 0.27, (roll - 0.79) / 1.98)
            + 0.32 * spot((u - 0.001) / 0.24, roll / 2.12)
        ),
    )
    hem *= (
        1.515
        + 0.334 * spot((u + 0.69) / 0.47)
        + 1.1 * spot((u - 1.031) / 0.589)
        - 1.154 * spot((u + 0.464) / 0.316, (roll - 0.641) / 1.063)
    )[..., None]
    hatgrid("TurnedEdge", edge, "Felt", hem)
    # Lay the ribs on a fine independent mesh. The embossed threads
    # must rise less than a millimetre and must clear the crown.
    a = np.linspace(-np.pi, np.pi, 2369, endpoint=False)[None, :]
    b = np.linspace(0.0, 1.0, 56)[:, None]
    low = 0.026 + 0.069 * spot((a + 0.846) / 0.625)
    high = (
        0.249
        + 0.038 * spot((a + 0.47) / 0.41)
        - 0.088 * fade(-1.0, -1.37, a) * fade(-3.0, -2.0, a)
        - 0.062 * fade(0.19, 0.62, a) * fade(2.0, 1.26, a)
    )
    low += 0.0364 * spot((a + 0.42) / 0.314) + 0.029 * spot((a + 1.231) / 0.22)
    high += (
        0.057 * spot((a + 0.723) / 0.437)
        + 0.031 * spot((a + 0.039) / 0.303)
        - 0.071 * spot((a - 0.523) / 0.266)
        + 0.018 * spot((a + 1.234) / 0.176)
    )
    rib = np.cos(379.0 * a + 0.712 * b + 0.17 * np.sin(a * 5.0))
    band = crown(low + b * (high - low), 3.67 + 0.157 * rib, a)
    color = mix(tint("0b090a"), tint("423a3b"), 0.25 + 0.248 * rib)
    color *= ((0.923 + 0.234 * noise(61.0 * a, 42.0 * b, 311)) * (1.0 - 0.65 * spot((a + 1.02) / 0.41)))[
        ..., None
    ]
    ribbon = spot((a + 0.993) / 0.229)
    lustre = spot((a + 0.309) / 0.275)
    color *= np.exp(
        -1.079 * ribbon
        + 0.13 * lustre
        - 0.367 * spot((a - 0.243) / 0.169)
        - 0.648 * spot((a + 0.579) / 0.451)
    )[..., None]
    color += tint("807979") * (np.maximum(rib, 0.0) ** 2.53 * lustre * 0.236)[..., None]
    hatgrid("Band", band, "Ribbon", color)
    for z, part in [(low, "BandLower"), (high, "BandUpper")]:
        line = crown(z, 3.83 + 0.087 * np.cos(379.0 * a), a)
        draw.lines(part, line @ orient.T + center, 0.51, "Ribbon", tint("382829"))
