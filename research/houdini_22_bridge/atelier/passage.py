# SPDX-License-Identifier: MIT
"""Bookshop on a covered passage. Set and props in metres, facing the street."""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from . import parterre
from .forms import TAU, fade, mix, noise, spot, tint, unit, v3
from .setpieces import SetPieces, yaw_matrix

Y = np.array([0.0, 1.0, 0.0])
Z = np.array([0.0, 0.0, 1.0])
X = np.array([1.0, 0.0, 0.0])
INK = "17352f"
TEAL = "31564d"
OLD = "648070"
HONEY = "d6a460"
GLAZE = "8f281f"
LEAVES = [
    "6d2018",
    "ba4927",
    "85492c",
    "392624",
    "cb8c41",
    "a99564",
    "21443b",
    "305858",
    "2e3030",
    "463042",
    "822e30",
    "4f603d",
]
BINDINGS = np.array([tint(k) for k in LEAVES])
WALL = 2.08
FRONT = yaw_matrix(-np.pi / 2).T

# A few narrow capitals drawn on the glass and on the clothbound book.
# Each stroke is a strip of gold, bent in the plane of the sign.
STROKES = {
    "L": ("090080",),
    "I": ("094989", "4940", "0080"),
    "V": ("094089",),
    "R": ("00095988765404", "4480"),
    "E": ("89090080", "0474"),
    "S": ("8769190706347482816001",),
    "T": ("0989", "4940"),
    "A": ("004980", "2373"),
    "M": ("0009448980",),
    "P": ("00096988765404",),
    "C": ("8769190703106082",),
    "U": ("09021130608189",),
    "N": ("00098089",),
}


def gilt(a, word, x, y, z, height, colour):
    width = height * 0.65
    for k, ch in enumerate(word):
        origin = np.array([x + (k - 0.5 * (len(word) - 1)) * height * 0.975 - 0.5 * width, y, z])
        for marks in STROKES[ch]:
            q = np.array([int(n) for n in marks]).reshape(-1, 2)
            u = origin + v3(q[:, 0] * width / 8.0, q[:, 1] * height / 9.0, 0.0)
            d = u[1:] - u[:-1]
            perpendicular = unit(np.cross(Z, d))
            thickness = (0.025 + 0.021 * abs(unit(d)[:, 1])) * height
            off = perpendicular * thickness[:, None]
            cap = 0.014 * height * unit(d)
            a.faces(
                "LeafGold",
                np.stack(
                    (u[:-1] - off - cap, u[1:] - off + cap, u[1:] + off + cap, u[:-1] + off - cap), axis=1
                ),
                colour,
            )
            for i, j in [(0, 0), (-1, -1)]:
                if abs(unit(d[j])[1]) > 0.68:
                    a.box("LeafGold", u[i], [0.218 * height, 0.048 * height, 0.00054], colour)


def spun(a, name, centre, profile, col, n=52, *, flip=False):
    """Turn a sequence of radius and height pairs, with optional coloured bands."""
    r, y = np.array(profile).T
    t = np.linspace(0.0, TAU, n, endpoint=False)[None]
    q = np.array(centre) + v3(r[:, None] * np.sin(t), y[:, None], r[:, None] * np.cos(t))
    a.patch(name, q, col, wrap=True, flip=flip)


def wall(a, rng, x, span):
    """Split the broad plaster into limestone courses, with mitred joints."""
    for row in range(10):
        y = 0.219 + 0.44 * row
        edge = np.linspace(x - 0.5 * span, x + 0.5 * span, 5 + row % 2)
        for i, (lo, hi) in enumerate(pairwise(edge)):
            u = np.r_[-0.5, -0.49, np.linspace(-0.474, 0.474, 20), 0.49, 0.5][None]
            v = np.r_[-0.5, -0.484, np.linspace(-0.458, 0.458, 12), 0.484, 0.5][:, None]
            px = 0.5 * (lo + hi) + (hi - lo) * u
            py = y + 0.44 * v
            corner = fade(0.467, 0.50, np.maximum(abs(u), abs(v)))
            grain = noise(px * 17.0, py * 27.0, i)
            p = v3(px, py, -0.114 - 0.018 * corner + 0.003 * grain)
            stain = (
                0.85
                + 0.107 * noise(px * 2, py * 2.3, row)
                + 0.076 * grain
                - 0.178 * corner
                + rng.uniform(-0.06, 0.075)
            )
            stain -= 0.30 * fade(0.64, 0.08, py) * (0.82 + 0.12 * noise(px * 39.0, py * 11.0, i))
            a.patch("GardenStone", p, tint("d7af83") * stain[..., None])
    a.box("GardenStone", [x, 0.122, -0.051], [span, 0.244, 0.142], "958471")
    a.box("GardenStone", [x, 0.267, -0.012], [span, 0.044, 0.139], "cfb796")


def books(a, rng, mid, y, z, width, clearance, warm):
    """A row of raised, banded spines with different trim and cover wear."""
    w = rng.uniform(0.017, 0.058, 102)
    ends = np.cumsum(w)
    w = w[ends < width]
    n = len(w)
    centres = np.cumsum(w) - 0.5 * (w + w.sum()) + mid
    h = np.minimum(clearance - 0.012, rng.uniform(0.128, 0.237, n) + w * 0.67)
    fore = z + rng.uniform(-0.012, 0.008, n)
    cover = BINDINGS[rng.integers(0, len(BINDINGS), n)] * warm
    a.box("Bindings", v3(centres, y + h * 0.5, fore - 0.087), v3(w - 0.0012, h, 0.174), cover)
    a.box("Card", v3(centres, y + h - 0.002, fore - 0.086), v3(w - 0.006, 0.0027, 0.151), "ac8a63")
    for b, r in ((0.09, 0.002), (0.135, 0.0011), (0.647, 0.0019), (0.829, 0.0016), (0.92, 0.0024)):
        a.box(
            "LeafGold",
            v3(centres, y + h * b, fore + 0.0012),
            v3(w * 0.85, r, 0.0029),
            tint("d5a056") * rng.uniform(0.3, 1.0, (n, 1)),
        )
    sel = rng.uniform(size=n) < 0.39
    a.box(
        "Card",
        v3(centres[sel], y + h[sel] * 0.735, fore[sel] + 0.001),
        v3(w[sel] * 0.66, h[sel] * 0.097, 0.00067),
        tint("c3a66b") * rng.uniform(0.44, 0.96, (sel.sum(), 1)),
    )


def shelf(a, rng, centre, side, p):
    a.box("Joinery", [centre, 1.293, -0.533], [2.69, 1.984, 0.07], "392b23")
    for j in range(3):
        x = centre + (j - 1) * 0.881
        for k in range(5):
            y = 0.487 + 0.298 * k
            z = -0.151 - rng.uniform(0.024, 0.095)
            a.box("Joinery", [x, y, z - 0.117], [0.865, 0.033, 0.348], "9d5c39")
            a.box("Joinery", [x, y + 0.006, z + 0.061], [0.87, 0.023, 0.018], "a27042")
            books(a, rng, x, y + 0.017, z, 0.849, 0.268, 0.796 + rng.uniform(0.0, 0.3))
        a.box("Joinery", [x + 0.439, 1.264, -0.308], [0.028, 1.626, 0.358], "6d4832")
    for y, h, z, d, c in [
        (0.068, 0.128, 0.071, 0.284, "172725"),
        (0.292, 0.34, 0.006, 0.168, TEAL),
        (0.451, 0.062, 0.05, 0.255, INK),
        (0.48, 0.022, 0.089, 0.273, OLD),
        (1.049, 0.149, 0.033, 0.132, INK),
        (1.121, 0.016, 0.074, 0.106, HONEY),
        (1.131, 0.021, 0.045, 0.126, TEAL),
        (0.975, 0.014, 0.061, 0.105, "92714d"),
        (1.991, 0.074, 0.017, 0.23, TEAL),
        (2.25, 0.068, 0.067, 0.225, INK),
    ]:
        a.box("Joinery", [centre, y, z], [2.79, h, d], c)
    for x in centre + np.arange(-1, 2) * 0.88:
        a.box("Joinery", [x, 0.29, 0.097], [0.807, 0.241, 0.027], INK)
        a.box("Joinery", [x, 0.288, 0.113], [0.748, 0.192, 0.019], TEAL)
    for dx in (-1.335, -0.438, 0.438, 1.335):
        x = centre + dx
        a.box("Joinery", [x, 1.391, 0.015], [0.05, 1.844, 0.131], TEAL)
        a.box("Joinery", [x, 1.391, 0.082], [0.024, 1.844, 0.024], INK)
        a.box("Joinery", [x - 0.009, 1.412, 0.096], [0.004, 1.753, 0.003], OLD)
    word = "LIVRES" if side < 0 else "ESTAMPES"
    for x in (-0.96, 0.96):
        for sign in (-1, 1):
            a.rod(
                "LeafGold",
                [centre + x - 0.259, 1.05 + sign * 0.011, 0.115],
                [centre + x + 0.259, 1.05 + sign * 0.011, 0.115],
                0.00174,
                "c1944c",
                n=5,
            )
    # A raised painted fascia, with separate metal strokes.
    a.box("Joinery", [centre, 1.047, 0.125], [1.233, 0.156, 0.074], "142f2b")
    gilt(a, word, centre, 0.993, 0.163, 0.102, HONEY)
    for x in [centre - 0.881, centre, centre + 0.881]:
        a.box("Windows", [x, 2.117, -0.131], [0.862, 0.207, 0.044], tint("f6c37b") * (0.41 + 0.15 * p.shop))
        for k in range(4):
            a.box("Joinery", [x + (k - 1.5) * 0.18, 2.115, -0.068], [0.014, 0.208, 0.023], INK)


def door(a):
    a.box("Joinery", [0, 1.105, -0.267], [1.45, 2.343, 0.072], "18191b")
    for x in [-0.316, 0.316]:
        a.box("Joinery", [x, 1.139, -0.108], [0.624, 2.262, 0.116], "19342f")
        for height, w, h, d, c in [
            (0.449, 0.521, 0.664, 0.018, OLD),
            (0.449, 0.504, 0.643, 0.022, "213a32"),
            (0.449, 0.461, 0.602, 0.029, TEAL),
            (1.502, 0.488, 1.23, 0.021, "30221c"),
        ]:
            a.box("Joinery", [x, height, -0.056 + 0.6 * d], [w, h, d], c)
        for i in range(2):
            for j in range(4):
                col = mix(tint("815233"), tint("38281f"), 0.79 - 0.087 * i - 0.12 * j)
                a.box(
                    "Mirror", [x + (i - 0.5) * 0.236, 1.059 + 0.295 * j, -0.038], [0.221, 0.277, 0.023], col
                )
        sign = np.sign(x)
        a.box("LeafGold", [0.073 * sign, 1.079, -0.039], [0.046, 0.353, 0.043], HONEY)
        a.rod("LeafGold", [0.073 * sign, 0.975, 0.041], [0.073 * sign, 1.196, 0.041], 0.013, "ba8353", n=15)
        for y in (0.984, 1.187):
            a.rod("LeafGold", [0.073 * sign, y, -0.016], [0.073 * sign, y, 0.041], 0.016, "926536")
    a.box("GardenStone", [0, 0.033, 0.107], [1.23, 0.066, 0.464], "97785b")
    a.box("Joinery", [0, 1.921, 0.088], [0.732, 0.261, 0.042], "221f1a")
    for x in (-0.27, 0.27):
        a.rod("LeafGold", [x, 2.051, 0.073], [x * 0.45, 2.293, 0.03], 0.0039, HONEY, n=7)
    gilt(a, "CARTES", 0.0, 1.872, 0.111, 0.103, "dfb677")


def valance(a):
    """Striped linen, sewn over a bent rail. The lower edge is scalloped."""
    lo, hi = -3.65, 3.65
    edges = np.linspace(lo, hi, 42)
    for k, (x0, x1) in enumerate(pairwise(edges)):
        dye = tint("ad3a29" if k % 2 == 0 else "f0c894")
        u = np.linspace(0.0, 1.0, 14)[None]
        v = np.linspace(0.0, 1.0, 13)[:, None]
        x = x0 + u * (x1 - x0)
        height = 2.962 - 0.57 * v - 0.043 * np.sin(np.pi * v)
        z = 0.168 + 1.038 * v
        a.patch("Awning", v3(x, height, z), dye * (0.91 + 0.04 * np.sin(11 * x + v))[..., None])
        flap = 0.148 + 0.065 * (np.sin(np.pi * u)) ** 0.62
        q = v3(x, 2.392 - flap * v, 1.206 + 0.019 * v * np.sin(12.5 * x + 0.6 * v))
        a.patch("Awning", q, dye * (0.854 + 0.084 * np.sin(18.0 * x))[..., None], flip=True)
        a.rod("Awning", q[-1, :-1], q[-1, 1:], 0.0035, "d3ab79", n=5, caps=False)
    for x in (-3.55, 3.55):
        a.rod("GardenIron", [x, 1.87, 0.166], [x, 2.375, 1.207], 0.019, INK, n=9)
    a.rod("GardenIron", [lo, 2.37, 1.177], [hi, 2.37, 1.177], 0.027, TEAL, n=13)


def shop(a, p):
    rng = np.random.default_rng(31071)
    for side in (-1, 1):
        wall(a, rng, 7.23 * side, 7.70)
        shelf(a, rng, 2.075 * side, side, p)
        for dx in (0.671, 3.51):
            x = dx * side
            for y, w, h, d, c in [
                (0.144, 0.288, 0.288, 0.37, INK),
                (1.269, 0.184, 2.02, 0.225, TEAL),
                (2.154, 0.229, 0.18, 0.26, INK),
                (2.248, 0.31, 0.053, 0.33, TEAL),
                (0.303, 0.258, 0.048, 0.31, OLD),
            ]:
                a.box("Joinery", [x, y, 0.026], [w, h, d], c)
            for u in (-1, 1):
                a.box("Joinery", [x + 0.063 * u, 1.221, 0.15], [0.019, 1.762, 0.03], OLD)
    door(a)
    a.box("Joinery", [0.0, 2.677, -0.11], [7.45, 0.842, 0.37], TEAL)
    for y, d, c in [
        (2.294, 0.244, "163429"),
        (2.336, 0.275, OLD),
        (2.415, 0.394, "284038"),
        (3.043, 0.463, TEAL),
    ]:
        a.box("Joinery", [0.0, y, 0.04], [7.42, 0.065, d], c)
    a.box("GardenStone", [0.0, 4.32, -0.148], [22.0, 2.61, 0.30], "d0a678")
    valance(a)


def cafe(a, centre):
    x, _, z = centre
    spun(
        a,
        "GardenIron",
        [x, 0, z],
        [
            (0.006, 0.006),
            (0.226, 0.006),
            (0.175, 0.037),
            (0.102, 0.048),
            (0.068, 0.112),
            (0.046, 0.154),
            (0.051, 0.172),
            (0.032, 0.206),
            (0.026, 0.626),
            (0.073, 0.69),
            (0.182, 0.705),
            (0.181, 0.722),
        ],
        "1d2522",
        n=39,
    )
    spun(a, "LeafGold", [x, 0, z], [(0.036, 0.198), (0.039, 0.206), (0.032, 0.218)], "89623e")
    a.rod("Marble", [x, 0.716, z], [x, 0.765, z], 0.389, "e1c49d", n=80)
    rr = np.linspace(0.0001, 0.391, 47)[:, None]
    th = np.linspace(0.0, TAU, 100, endpoint=False)[None]
    u, v = rr * np.sin(th), rr * np.cos(th)
    mark = noise(8 * u, 11 * v, 58)
    ochre = spot((0.7 * u + 0.19 * v + 0.11 * mark) / 0.019)
    colour = tint("d9bfa1") * (0.897 - 0.17 * ochre + 0.087 * noise(22 * u, 24 * v, 7))[..., None]
    a.patch("Marble", v3(x + u, 0.768, z + v), colour, wrap=True, flip=True)
    spun(
        a,
        "LeafGold",
        [x, 0, z],
        [
            (0.388, 0.711),
            (0.397, 0.722),
            (0.394, 0.731),
            (0.392, 0.752),
            (0.396, 0.756),
            (0.396, 0.765),
            (0.391, 0.771),
            (0.387, 0.767),
        ],
        "b38b54",
        98,
    )


def tasse(a, centre):
    # A broad porcelain handle and rings of hand-painted red slip.
    profile = [
        (0.0002, 0.002),
        (0.033, 0.002),
        (0.038, 0.004),
        (0.058, 0.007),
        (0.074, 0.016),
        (0.075, 0.018),
        (0.073, 0.02),
        (0.052, 0.012),
        (0.034, 0.009),
        (0.001, 0.009),
    ]
    spun(a, "Saucer", centre, profile, "eae2c5", n=67)
    spun(
        a,
        "Faience",
        centre,
        [
            (0.023, 0.009),
            (0.028, 0.011),
            (0.027, 0.016),
            (0.037, 0.029),
            (0.046, 0.064),
            (0.047, 0.077),
            (0.046, 0.08),
            (0.043, 0.079),
            (0.035, 0.023),
            (0.001, 0.014),
        ],
        "f5e6c9",
        n=67,
    )
    spun(a, "Faience", centre, [(0.0464, 0.071), (0.04695, 0.074)], GLAZE, n=67)
    spun(a, "Faience", centre, [(0.0457, 0.064), (0.0465, 0.066)], GLAZE, n=67)
    # A dark pool and a broken crescent of crema. Rise slightly at the
    # wall so the meniscus meets the inside of the flared cup.
    r = np.linspace(0.00002, 0.04215, 48)[:, None]
    t = np.linspace(0.0, TAU, 118, endpoint=False)[None]
    x, z = r * np.sin(t), r * np.cos(t)
    curl = noise(x * 118.0, z * 117.0, 220)
    fine = noise(x * 471.0, z * 469.0, 221)
    layer = fade(0.028, 0.042, r + 0.0019 * curl + 0.0026 * np.cos(t - 0.84) + 0.0012 * fine)
    foam = layer * (0.69 + 0.093 * curl + 0.16 * fine) + 0.079 * spot((r - 0.027 + 0.0019 * curl) / 0.0009)
    colour = mix(tint("28150c"), tint("d6964c"), foam)
    a.patch(
        "Coffee", centre + v3(x, 0.069 + 0.00087 * (r / 0.04215) ** 14, z), colour, wrap=True, flip=True
    )
    spun(a, "Saucer", centre, [(0.071, 0.019), (0.074, 0.0195), (0.074, 0.02015)], GLAZE, n=67)
    t = np.linspace(0.0, 3.73, 42)
    path = centre + v3(0.041 + 0.031 * np.sin(t), 0.045 + 0.023 * np.cos(t), 0.006 + 0.004 * np.sin(t))
    a.rod("Faience", path[:-1], path[1:], 0.0067, "f4e3c3", n=10, caps=False)


BOOK = np.array([-0.063, 0.0, 0.091])
BINDING = yaw_matrix(-0.31)
ESPRESSO = yaw_matrix(-0.67)
BOOKMARK = np.array([0.014, 0.0292, 0.148])


def book_frame(table):
    """Transform a row vector on the red book into the street's world."""
    xf = np.eye(4)
    xf[:3, :3] = BINDING @ ESPRESSO
    xf[3, :3] = table + BOOK @ ESPRESSO
    return xf


def ficelle(a):
    """Four-point gilt device from the film, on a slim book of cards."""
    rot, centre = BINDING, BOOK

    def board(x, y, z):
        return centre + np.stack(np.broadcast_arrays(x, y, z), axis=-1) @ rot

    for h, width, depth, thick, material, col in [
        (0.003, 0.177, 0.23, 0.005, "Bindings", GLAZE),
        (0.017, 0.168, 0.218, 0.023, "Card", "d8b989"),
        (0.0331, 0.168, 0.218, 0.0068, "Card", "d8b989"),
        (0.039, 0.177, 0.23, 0.006, "Bindings", "a72921"),
    ]:
        a.box(material, board(0.0, h, 0.0), [width, thick, depth], col, rot)
    a.rod("Bindings", board(-0.079, 0.022, -0.112), board(-0.079, 0.022, 0.112), 0.021, "a12d20", n=28)
    for c in (0.005, 0.01):
        x, y = 0.085 - c, 0.113 - c
        corners = board([x, x, -x, -x, x], 0.0425, [y, -y, -y, y, y])
        a.rod("LeafGold", corners[:-1], corners[1:], 0.00095, HONEY, n=5, caps=False)
    u = np.arange(9) * np.pi / 4.0
    r = 0.039 + 0.021 * np.cos(4 * u)
    star = board(0.74 * r * np.cos(u), 0.043, r * np.sin(u))
    a.rod("LeafGold", star[:-1], star[1:], 0.00176, "dcb666", n=7)
    a.rod("LeafGold", board(0.0, 0.042, 0.0), board(0.0, 0.0431, 0.0), 0.009, HONEY, n=24)
    # Borrow the actual two-sided handbill from the other shot. Rotate
    # the printed face toward the lens and tuck 9 mm into the page block.
    from . import cartomancy

    press = cartomancy._artwork(1.0)
    materials = {"Foil": "LeafGold", "Vellum": "Card", "Pigment": "Bindings"}
    # Use scalar offsets in the stock's native precision, as in the walk.
    x, y, z = BOOKMARK.tolist()
    for strip, ink, vertices, faces, colours in press.meshes():
        u, v, w = vertices.T
        pts = board(x + u, y + w, z - v)
        a.draw.mesh(f"Bookmark/{ink}_{strip}", pts, faces, materials[ink], colours)
    for h in [0.009, 0.011, 0.016, 0.018, 0.021, 0.026, 0.032, 0.035]:
        a.box("Card", board(0.004, h, 0.1091), [0.158, 0.0006, 0.00043], "bc9466", rot)


def chaise(a, centre, yaw):
    """Bentwood chair with two opposed loops and an inset cane seat."""
    rot = yaw_matrix(yaw)

    def chair(x, y, z):
        return centre + v3(x, y, z) @ rot

    frame = "7e3920"
    for s in (-1.0, 1.0):
        for t in (-1.0, 1.0):
            a.rod(
                "Bindings",
                chair(s * 0.168, 0.02, t * 0.161),
                chair(s * 0.122, 0.458, t * 0.127),
                0.014,
                frame,
                0.022,
                11,
            )
            a.rod(
                "GardenIron",
                chair(s * 0.168, 0, t * 0.161),
                chair(s * 0.168, 0.022, t * 0.161),
                0.015,
                INK,
                n=11,
            )
    a.rod("Bindings", chair(0.0, 0.417, 0.0), chair(0.0, 0.457, 0.0), 0.208, frame, n=43)
    a.rod("Card", chair(0.0, 0.458, 0.0), chair(0.0, 0.461, 0.0), 0.176, "bd8543", n=49)
    for radius, height, first, r in ((0.197, 0.869, 0.354, 0.018), (0.134, 0.769, 0.451, 0.011)):
        t = np.linspace(-np.pi / 2, np.pi / 2, 49)
        x = np.r_[-radius, np.sin(t) * radius, radius]
        y = np.r_[first, height + np.cos(t) * 0.151, first]
        q = chair(x, y, -0.175 - 0.12 * (y - 0.43))
        a.rod("Bindings", q[:-1], q[1:], r, frame, n=8, caps=False)
    for y, r in [(0.207, 0.181), (0.462, 0.189)]:
        spun(
            a,
            "Bindings",
            centre,
            [
                (r - 0.008, y - 0.011),
                (r + 0.006, y - 0.009),
                (r + 0.009, y + 0.009),
                (r - 0.008, y + 0.011),
                (r - 0.008, y - 0.011),
            ],
            "64351c",
        )
    for s in (-1.0, 1.0):
        x = np.linspace(-0.164, 0.164, 36)
        y = (0.171**2 - x * x) ** 0.5
        a.rod("Card", chair(x, 0.461, -y * s), chair(x, 0.461, y * s), 0.0018, "d29957", n=4, caps=False)


def pot(a, rng, centre, scale, bloom):
    base = np.array(centre)
    q = np.array(
        [
            (0.001, 0.0),
            (0.126, 0.0),
            (0.136, 0.017),
            (0.179, 0.248),
            (0.184, 0.26),
            (0.198, 0.263),
            (0.201, 0.303),
            (0.177, 0.313),
            (0.169, 0.259),
        ]
    )
    spun(a, "GardenStone", base, scale * q, "ac5034", n=37)
    a.rod("GardenStone", base + Y * 0.242 * scale, base + Y * 0.278 * scale, 0.168 * scale, "31221d", n=29)
    count = 26
    d = rng.uniform(0.0, TAU, count)
    bulbs = unit(v3(np.cos(d), rng.uniform(0.16, 1.2, count), np.sin(d)))
    bottom = base + (Y * 0.26 + bulbs * 0.065) * scale
    tops = bottom + (Y * 0.13 + bulbs * rng.uniform(0.072, 0.234, (count, 1))) * scale
    a.rod("GardenBark", bottom, tops, 0.0026, "5e6437", 0.001, n=5, caps=False)
    root = (bottom * 0.25 + tops * 0.75).repeat(4, axis=0)
    radial = unit(bulbs.repeat(4, axis=0) + rng.normal(0.0, 0.77, root.shape))
    parterre._leaves(a, rng, root, radial, rng.uniform(0.048, 0.083, len(root)) * scale, 0.83, True)
    centre = tops[::2].repeat(13, axis=0) + Y * scale * 0.035
    buds = centre + unit(rng.normal([0, 0.3, 0], 0.81, centre.shape)) * scale * 0.034
    a.rod("GardenBark", centre - Y * scale * 0.035, buds, 0.00082, "697034", n=4, caps=False)
    hue = mix(tint("b21716"), tint("ff895c"), rng.uniform(0.03, 0.76, len(buds)))
    parterre._rosettes(a, rng, buds, rng.uniform(0.013, 0.021, len(buds)) * scale, hue, bloom)


def stand(a, rng, x):
    a.box("Joinery", [x, 0.773, 0.599], [1.623, 0.049, 0.668], "645037")
    for side in (-1, 1):
        for end in (-1, 1):
            a.rod(
                "Joinery",
                [x + 0.7 * side, 0.017, 0.6 + 0.213 * end],
                [x + 0.604 * side, 0.777, 0.6 + 0.18 * end],
                0.032,
                "5b3927",
                0.019,
            )
        a.box("Joinery", [x + 0.755 * side, 0.865, 0.598], [0.026, 0.16, 0.561], "876139")
    for z in (0.334, 0.855):
        a.box("Joinery", [x, 0.866, z], [1.504, 0.16, 0.034], "986138")
    for z in (0.48, 0.732):
        books(a, rng, x, 0.798, z, 1.47, 0.24, 0.955)
    a.box("Card", [x, 0.87, 0.876], [0.253, 0.129, 0.004], "d8c6a7")
    gilt(a, "LIRE", x, 0.846, 0.88, 0.051, "77261e")


def alley(a, p):
    rng = np.random.default_rng(2832)
    # This scene shares its plant stock with Poste restante. The canes
    # grow against the jambs and leave a clear opening across the door.
    for side in (-1.0, 1.0):
        path = [
            [side * x, y, z]
            for x, y, z in [
                (3.92, 0.11, 0.219),
                (3.638, 1.13, 0.265),
                (3.89, 1.972, 0.257),
                (3.28, 2.321, 0.46),
                (2.629, 2.451, 0.815),
            ]
        ]
        parterre._climber(a, rng, path, 42, 0.023, 0.863, p.bloom, True)
        pot(a, rng, [3.781 * side, 0, 0.4], 1.68, p.bloom)
        pot(a, rng, [3.428 * side, 0, 0.742], 1.022, p.bloom)
    stand(a, rng, -2.22)
    stand(a, rng, 2.389)
    for x in (-0.927, 1.047):
        pot(a, rng, [x, 0, 0.495], 1.246 if x < 0 else 1.0, p.bloom)
    # Hang the lights on the outer mullions. On the door jambs they
    # passed behind her head during both turns of the follow camera.
    for x in (-2.513, 2.513):
        a.rod("GardenIron", [x, 1.834, 0.074], [x, 1.834, 0.422], 0.013, "142a26")
        a.rod("LeafGold", [x, 1.802, 0.418], [x, 1.875, 0.418], 0.008, "946635")
        spun(a, "Windows", [x, 1.592, 0.416], [(0.047, 0.0), (0.078, 0.191), (0.075, 0.202)], "ffd281", n=8)
        for base in [1.586, 1.789]:
            a.rod(
                "GardenIron",
                [x, base, 0.416],
                [x, base + 0.031, 0.416],
                0.068 if base < 1.7 else 0.099,
                "302d22",
                0.09 if base < 1.7 else 0.067,
                n=8,
            )
        for theta in np.arange(4) * np.pi / 2:
            a.rod(
                "GardenIron",
                [x + 0.055 * np.sin(theta), 1.594, 0.416 + 0.055 * np.cos(theta)],
                [x + 0.083 * np.sin(theta), 1.792, 0.416 + 0.083 * np.cos(theta)],
                0.0046,
                "433324",
            )


def street(stage, p):
    from .passante import TABLE
    from .stage import Drawing, surface

    # Wood, stone and fabric share display colours. Keep the metallic
    # gold and overglaze distinct from the warm practical lights.
    for name, (rough, specular, metal, glow) in {
        **parterre.FINISHES,
        "Joinery": (0.592, 0.27, 0.06, 0.0),
        "LeafGold": (0.34, 0.56, 0.672, 0.0),
        "Bindings": (0.465, 0.27, 0.0, 0.0),
        "Awning": (0.828, 0.16, 0.0, 0.034),
        "Card": (0.73, 0.14, 0.0, 0.0),
        "Windows": (0.286, 0.272, 0.08, 1.062 * p.shop),
        "Mirror": (0.181, 0.504, 0.143, 0.055 * p.shop),
        # Worn glaze scatters the raking sun across the dish below the cup.
        "Saucer": (0.407, 0.305, 0.0, 0.0),
        "Faience": (0.244, 0.37, 0.033, 0.0),
        "Coffee": (0.134, 0.357, 0.0, 0.0),
        "Marble": (0.409, 0.39, 0.09, 0.0),
    }.items():
        surface(stage, name, roughness=rough, specular=specular, metal=metal, glow=glow)

    def layer(name, offset=(0.0, 0.0, 0.0), frame=None):
        return SetPieces(Drawing(stage, "/World/Arcade/" + name, offset=offset, matrix=frame))

    a = layer("Paving", (0.0, -parterre.PAVING, 1.78))
    parterre._flagstones(a)
    a.flush()
    # Beyond the last chair, the rear courtyard closes the sightline
    # of the much longer lens. The adjoining stones share a joint.
    a = layer("Courtyard", (0.0, -parterre.PAVING - 0.00045, -5.58))
    parterre._flagstones(a)
    a.flush()
    a = layer("Pension", (-1.502, -parterre.PAVING, -5.78))
    parterre._maison(a)
    parterre._window_box(a, 0.871, p.bloom)
    a.flush()
    a = layer("Librairie", (WALL, 0.0, 0.0), FRONT)
    shop(a, p)
    alley(a, p)
    a.flush()
    a = layer("Tables")
    for x, z, angle in [
        (0.0, -2.97, 1.36),
        (-2.227, -1.81, 0.028),
        (-2.81, 6.31, -1.03),
        (*TABLE[::2], -0.81),
    ]:
        cafe(a, [x, 0.0, z])
        chaise(a, np.array([x + 0.62 * np.cos(angle), 0.0, z + 0.62 * np.sin(angle)]), angle - np.pi / 2.0)
    a.flush()
    a = layer("Espresso", TABLE, ESPRESSO.T)
    ficelle(a)
    tasse(a, np.array([0.144, 0.0, 0.023]))
    a.flush()
