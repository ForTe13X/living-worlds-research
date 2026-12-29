# SPDX-License-Identifier: MIT
"""A pair of burnished, wing-tip lace-ups. Positive local X is lateral.

The last is in millimetres relative to the ankle in X and Z. One surface
function locates the piping, punched work, eyelets and lacing on the leather.
The welt and the heel are separate pieces, with real flat contact patches.
"""

from __future__ import annotations

import numpy as np

from .forms import TAU, fade, mix, noise, profile, quad_grid, spot, tint, unit, v3

SOLE_DROP = 0.016


def cord(path, radius, normal, sides, closed=False):
    """One or several tubular seams, with their first sample on the given normal."""
    path = np.asarray(path)
    tangent = np.roll(path, -1, -2) - np.roll(path, 1, -2) if closed else np.gradient(path, axis=-2)
    y = unit(np.cross(tangent, normal))
    x = unit(np.cross(y, tangent))
    phi = np.arange(sides) * TAU / sides
    tube = path[..., None, :] + np.asarray(radius)[..., None, None] * (
        x[..., None, :] * np.cos(phi)[:, None] + y[..., None, :] * np.sin(phi)[:, None]
    )
    rows = path.shape[-2]
    indices = quad_grid((rows + int(closed), sides), True) % (rows * sides)
    offsets = np.arange(path.size // (rows * 3), dtype=np.int32) * rows * sides
    return tube.reshape(-1, 3), (indices + offsets[:, None, None]).reshape(-1, 4)


def _table(z, keys):
    keys = np.array(keys)
    return tuple(profile(z, keys[:, [0, i]]) for i in range(1, keys.shape[1]))


# Z, lateral offset, breadth multiplier on an ellipse, dorsal height.
_LAST = (
    (-76, 2, 59, 84),
    (-58, 2, 65, 89),
    (-30, 2, 58, 92),
    (-8, 3, 48, 95),
    (22, 5, 43, 105),
    (44, 7, 42, 101),
    (77, 8, 45, 82),
    (109, 7, 53, 60),
    (140, 6, 61, 48),
    (164, 4, 68, 44),
    (186, 2, 71, 42),
    (209, -1, 71, 39),
    (228, -4, 69, 35),
)


def _tread(z):
    """The toe springs upward and the shank rises away from the ground."""
    return -1000 * SOLE_DROP + 23 * fade(118, 2, z) + 10.5 * fade(174, 237, z)


def _outline(angle, radius=1.0, extra=0.0):
    z = 76 + radius * (152 + extra) * np.cos(angle)
    center, breadth, _ = _table(z, _LAST)
    x = center + radius * (breadth + extra) * np.sin(angle)
    return x, z


def _wing(a):
    a = abs(a)
    return 129 + 33 * spot((a - 0.655) / 0.34) - 41 * fade(0.78, 1.47, a)


def _quarter(a):
    return 112 - 57 * fade(0.12, 1.56, abs(a)) + 6 * np.sin(a * a * 2.1)


def _vamp(a, z):
    center, breadth, crown = _table(z, _LAST)
    x = center + breadth * np.sqrt(np.maximum(0.0, 1 - ((z - 76) / 152) ** 2)) * np.sin(a)
    floor = _tread(z) + 9
    h = (crown - floor) * np.maximum(0, np.cos(a)) ** 0.80
    # Roll the leather down at either end of the last.
    h *= np.sqrt(fade(-76, -57, z)) * np.sqrt(fade(228, 204, z))
    fold = z - 116 + 4 * np.cos(a * 4) - 2 * np.sin(a * 8)
    h += (0.72 * spot((fold - 5) / 3) - 1.0 * spot(fold / 2) + 0.48 * spot((fold + 4) / 2)) * np.cos(a)
    return v3(x, floor + h, z)


def _on(a, z, relief=0):
    """Surface point and outward normal, including at the wing seam."""
    p = _vamp(a, z)
    normal = unit(np.cross(_vamp(a, z + 0.05) - p, _vamp(a + 1.0e-4, z) - p))
    return p + np.asarray(relief)[..., None] * normal, normal


class _Last:
    def __init__(self, draw, bind, side, detail):
        self.draw = draw
        self.side = side
        self.detail = detail
        self.ankle = np.asarray(bind["P"]["foot." + side]) * [1, 0, 1]
        self.sign = 1 if side == "L" else -1

    def n(self, count, minimum=4):
        return max(minimum, round(count * self.detail))

    def emit(self, label, p, faces, material, rgb):
        p = p.reshape(-1, 3)
        toe = fade(126, 178, p[:, 2])
        p = p * np.array([self.sign, 1, 1]) * 0.001 + self.ankle
        if label == "Stocking":
            from .muse_fit import stocking

            leg = stocking(p[:, 1])
            weights = {"foot." + self.side: 1 - leg, "lowerleg02." + self.side: leg}
        else:
            weights = {"foot." + self.side: 1 - toe, "toe2-1." + self.side: toe}
        self.draw.mesh(
            label + self.side,
            p,
            faces if self.sign == 1 else faces[:, ::-1],
            material,
            rgb if np.ndim(rgb) == 1 else np.asarray(rgb).reshape(-1, 3),
            weights,
        )

    def grid(self, label, grid, material, rgb, reverse=False):
        f = quad_grid(grid.shape[:2], True)
        self.emit(label, grid, f[:, ::-1] if reverse else f, material, rgb)

    def braid(self, label, path, normal, radius, rgb, material="Thread", closed=False, sides=7):
        p, f = cord(path, radius, normal, self.n(sides, 4), closed)
        self.emit(label, p, f, material, rgb)

    def outsole(self):
        n = self.n(136, 52)
        a = TAU * np.arange(n)[None, :] / n
        # From the inside of the tread over the rolled welt to under the vamp.
        rows = [(r, 3.0, 0, "261a17") for r in np.linspace(0.023, 0.96, self.n(22, 8))]
        rows.extend(
            [
                (1.0, 1.5, 0, "281914"),
                (1.0, 3.0, 0.95, "311a14"),
                (1.0, 3.8, 2.1, "38201a"),
                (1.0, 4.2, 5.2, "4e2920"),
                (1.0, 4.2, 6.0, "985338"),
                (1.0, 4.1, 6.65, "492719"),
                (1.0, 3.65, 7.1, "281a16"),
                (1.0, 4.4, 7.85, "743c25"),
                (1.0, 4.7, 10.4, "68341f"),
                (1.0, 4.15, 11.5, "8a5134"),
                (1.0, 2.9, 12.3, "7c4326"),
                (1.0, 0.1, 12.6, "472418"),
                (1.0, -0.6, 12.6, "28110b"),
                (1.0, -4.0, 11.8, "361909"),
            ]
        )
        r, d, h = (np.array(x, dtype=float)[:, None] for x in zip(*(row[:3] for row in rows)))
        x, z = _outline(a, r, d)
        p = v3(x, _tread(z) + h, z)
        rgb = (
            np.stack([tint(row[-1]) for row in rows])[:, None] * (1 + 0.09 * noise(x / 5, z / 5))[..., None]
        )
        self.grid("Outsole", p, "Welt", rgb)
        # A closed fan under the shank avoids a hole when the foot swings up.
        self.emit("Shank", p[0], _fan(n), "Welt", tint("261a17"))
        if self.detail >= 0.60:
            t = TAU * (np.arange(174)[:, None] + np.array([0.08, 0.40, 0.77])) / 174
            x, z = _outline(t, 1, 2.25)
            p = v3(x, _tread(z) + 12.42, z)
            self.braid("WeltStitches", p, [0, 1, 0], 0.43, tint("b58158"), sides=5)
        self.heel(a)

    def heel(self, a):
        # Stacked leather, fine inked separator lines, dark rubber top lift.
        rows = [
            (33, -15.5, "241615"),
            (34.5, -16, "261715"),
            (36, -16, "261715"),
            (38, -15.6, "291817"),
            (39, -14.3, "341e1a"),
            (39, -11.1, "39221e"),
            (38.7, -10.45, "25110d"),
        ]
        for k in range(5):
            rows.extend(
                [
                    (39 + k * 0.34, -10 + k * 3.6, "52291c"),
                    (39.2 + k * 0.34, -8.2 + k * 3.6, "82462e"),
                    (39.3 + k * 0.34, -7 + k * 3.6, "613322"),
                ]
            )
        rows.append((40.9, 9.6, "301913"))
        radius, y = (np.array(x)[:, None] for x in zip(*(row[:2] for row in rows)))
        s, c = np.sin(a), np.cos(a)
        # Flatten the front of the heel stack while rounding its back.
        x = 2.2 + radius * s * (1 + 0.17 * np.maximum(c, 0.0) ** 2)
        z = -28 + radius * 1.03 * (c + 0.32 * np.maximum(c, 0.0) * (1 - c * c))
        rgb = np.stack([tint(row[-1]) for row in rows])[:, None] * (1 + 0.09 * noise(x / 6, y))[..., None]
        p = v3(x, y, z)
        self.grid("StackedHeel", p, "Sole", rgb)
        self.emit("HeelPlate", p[0], _fan(a.size), "Sole", tint("261715"))
        if self.detail >= 0.65:
            t = np.linspace(-2.32, 2.32, 11) + np.pi
            center = v3(2.2 + 30 * np.sin(t), -15.65, -28 + 30 * np.cos(t))
            self.studs("HeelTacks", center, v3(0, -np.ones(t.shape), 0), 1.35, metal=True)

    def leather(self):
        nw, nl = self.n(71, 30), self.n(123, 54)
        angle = np.linspace(-np.pi / 2, np.pi / 2, nw)[None, :]
        z = (76 + 152 * np.cos(np.linspace(0, np.pi, nl)))[:, None]
        p = _vamp(angle, z)
        # A darker toe, light saddle, and hand-burnished edges.
        v = 0.46 + 0.23 * np.cos(angle) + 0.09 * np.sin(z / 26) + 0.11 * noise(angle * 7, z / 7, 3)
        v += 0.06 * noise(angle * 43, z, 7) - 0.25 * fade(179, 225, z)
        v -= 0.20 * fade(-36, -70, z) + 0.15 * spot((z - _wing(angle)) / 3)
        v += 0.10 * fade(114, 96, z) * spot((abs(angle) - 0.36) / 0.32)
        v -= 0.23 * spot((z - _quarter(angle)) / 2.6)
        v -= 0.19 * fade(0.1, 0.03, abs(angle)) * fade(113, 98, z)
        v -= 0.15 * fade(-3, 3, z - _wing(angle))
        v -= 0.35 * fade(1.10, 0.92, ((p[..., 0] - 4) / 34) ** 2 + ((z + 5) / 47) ** 2)
        rgb = mix(tint("35120e"), tint("8c3821"), v)
        # Close both ends of the vamp without collapsed quads at the poles.
        grid = quad_grid((nl, nw))
        idx = (np.arange(nl * nw) - nw + 1).clip(0, (nl - 2) * nw + 1)[grid]
        faces = np.concatenate(
            (
                idx[: nw - 1][:, [0, 2, 3]],
                idx[nw - 1 : 1 - nw][:, [0, 1, 2]],
                idx[nw - 1 : 1 - nw][:, [0, 2, 3]],
                idx[1 - nw :, :3],
            )
        )
        self.emit("Balmoral", _poles(p), faces, "Oxblood", _poles(rgb))

        # A bound throat sits on the same last, with an inner turn darkened
        # against the stocking. Heel and quarter seams terminate under it.
        t = TAU * np.arange(self.n(96, 40)) / self.n(96, 40)
        for label, dr, depth, rad, color in (
            ("Throat", -2, 0.61, 2.2, "2b1010"),
            ("Binding", 0, 1.57, 1.46, "5d2819"),
            ("TopStitch", 2.3, 0.63, 0.38, "bb7951"),
        ):
            x, z = 4 + (34 + dr) * np.sin(t), -5 + (47 + dr) * np.cos(t)
            center, breadth, _ = _table(z, _LAST)
            a = np.arcsin((x - center) / (breadth * np.sqrt(1 - ((z - 76) / 152) ** 2)))
            edge, n = _on(a, z, depth)
            self.braid(label, edge, n, rad, tint(color), "Oxblood", True)
        # A knitted ankle between the quarters. The trouser break rides over it.
        a = TAU * np.arange(self.n(60))[None, :] / self.n(60)
        y = np.array([44, 81, 102, 124, 168, 224, 245])[:, None]
        sock = v3(4 + np.sin(a) * (31 - 0.026 * y), y, -6 + np.cos(a) * (38 - 0.029 * y))
        self.grid(
            "Stocking",
            sock,
            "Serge",
            tint("35201e") * (0.9 + 0.12 * np.cos(a * 24) + 0.0001 * y)[..., None],
        )

    def studs(self, label, centers, normal, radii, metal=False):
        """Punch marks with a rolled rim and recessed floor, or brass nail heads."""
        centers, normal = centers.reshape(-1, 3), normal.reshape(-1, 3)
        e = unit(np.cross(normal, [0.1, 0, 1]))
        f = np.cross(normal, e)
        sides = self.n(10, 6)
        t = TAU * np.arange(sides) / sides
        basis = e[:, None, :] * np.cos(t)[:, None] + f[:, None, :] * np.sin(t)[:, None]
        shape = [
            (1, 0.02, "653322"),
            (0.87, 0.29, "9b5736"),
            (0.68, 0.23, "471a10"),
            (0.56, 0.02, "1d0a07"),
        ]
        if metal:
            shape = [(1, 0, "67452c"), (0.82, 0.22, "a77940"), (0.55, 0.34, "d7a365")]
        r, h = np.array([row[:2] for row in shape]).T
        rr = np.broadcast_to(radii, (len(centers),))
        surface = (
            centers[:, None, None, :]
            + h[None, :, None, None] * normal[:, None, None, :]
            + r[None, :, None, None] * basis[:, None, :, :] * rr[:, None, None, None]
        )
        n = len(shape) * sides
        # Use the centre for both the material and depth of the punched hole.
        p = np.concatenate(
            (
                surface.reshape(-1, n, 3),
                centers[:, None, :] + normal[:, None, :] * (0.35 if metal else 0.01),
            ),
            axis=1,
        )
        q = quad_grid((len(shape), sides), True)
        edge = np.arange(n - sides, n)
        cap = np.column_stack((edge, np.roll(edge, -1), np.full_like(edge, n)))
        faces = np.vstack((q[:, :3], q[:, [0, 2, 3]], cap))
        faces = (faces + np.arange(len(centers))[:, None, None] * (n + 1)).reshape(-1, 3)
        palette = np.repeat(np.stack([tint(row[-1]) for row in shape]), sides, axis=0)
        rgb = np.tile(np.vstack((palette, tint("e3b377" if metal else "120705"))), (len(centers), 1))
        self.emit(label, p, faces, "Brass" if metal else "Oxblood", rgb)

    def brogue(self):
        count = self.n(120, 48)
        a = np.linspace(-1.55, 1.55, count)
        # Raised piping follows a wing-tip cap, quarters and heel counter.
        p, n = _on(a, _wing(a), 0.56)
        self.braid("WingCap", p, n, 0.91, tint("411b14"), "Oxblood")
        p, n = _on(a, _wing(a) + 1.58, 0.68)
        self.braid("WingEdge", p, n, 0.39, tint("b57950"))
        a = np.linspace(0.17, 1.55, count // 2) * np.array([[-1], [1]])
        p, n = _on(a, _quarter(a), 0.57)
        self.braid("Quarters", p, n, 0.78, tint("431711"), "Oxblood")
        p, n = _on(a, _quarter(a) - 1.6, 0.64)
        self.braid("QuartersEdge", p, n, 0.36, tint("ae7149"))
        a = np.linspace(0.08, 1.55, count // 2) * np.array([[-1], [1]])
        p, n = _on(a, -28 + 27 * (a - 1.46 * np.sign(a)) ** 2, 0.64)
        self.braid("Counter", p, n, 0.86, tint("4a1e15"), "Oxblood")

        # Resample by arc length to keep the pitch even on the swept wings.
        a = np.linspace(-1.424, 1.424, 300)
        p = _vamp(a, _wing(a) + 5)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        main = np.interp(np.linspace(0, s[-1], 31), s, a)
        z = _wing(main) + 5
        r = np.full_like(main, 1.50)
        if self.detail >= 0.67:
            pair = np.interp((np.arange(30) + 0.5) * s[-1] / 30, s, a)
            main, z, r = (
                np.r_[main, pair, pair],
                np.r_[z, _wing(pair) + 4, _wing(pair) + 6],
                np.r_[r, np.full(60, 0.70)],
            )
        # The toe medallion repeats the paired heart on the playing card.
        t = np.linspace(-np.pi, np.pi, 240)
        heart_a = 0.265 * np.sin(t) ** 3
        heart_z = 187 - 0.78 * (13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(_vamp(heart_a, heart_z), axis=0), axis=1))]
        d = np.linspace(0, s[-1], 24, endpoint=False)
        heart_a, heart_z = np.interp(d, s, heart_a), np.interp(d, s, heart_z)
        a = np.r_[main, heart_a, 0]
        z = np.r_[z, heart_z, 185]
        p, n = _on(a, z, 0.54 if self.detail >= 0.67 else 0.82)
        self.studs("BroguePunch", p, n, np.r_[r, np.full_like(d, 1.08), 1.8])

    def laces(self):
        rows = np.arange(5)
        z_eye = 54 + rows * 13
        a_eye = 0.176 + 0.022 * rows
        a = np.array([[-1], [1]]) * a_eye
        p, n = _on(a, z_eye, 0.74)
        t = TAU * np.arange(self.n(15, 8)) / self.n(15, 8)
        e = unit(np.cross(n, [0, 0, 1]))
        f = np.cross(n, e)
        rings = p[..., None, :] + 2.12 * (
            np.cos(t)[:, None] * e[..., None, :] + np.sin(t)[:, None] * f[..., None, :]
        )
        self.braid("Eyelets", rings, n[..., None, :], 0.57, tint("b07e51"), "Brass", True, 6)
        self.studs("EyeSinks", p - 0.16 * n, n, 1.95)
        t = np.linspace(0, 1, self.n(28, 12))
        a = (0.048 + 0.094 * t) * np.array([[-1], [1]])
        p, n = _on(a, 42 + 70 * t, 0.55)
        self.braid("Facing", p, n, 1.37, tint("44150e"), "Oxblood")
        p, n = _on(a + 0.23 * np.sign(a), 42 + 62 * t, 0.60)
        self.braid("FacingStitch", p, n, 0.36, tint("b8815a"))

        # Passes are lifted independently at the crossing, stitched into
        # the eyelets at the two ends. The last rung is a straight bar.
        t = np.linspace(0, 1, self.n(15, 7))
        sign = np.tile([-1.0, 1.0], 4)[:, None]
        idx = np.repeat(np.arange(4), 2)[:, None]
        a = sign * ((1 - t) * a_eye[idx] - t * a_eye[idx + 1])
        z = z_eye[idx] + 13 * t
        lift = 1.1 + (3.1 + 1.38 * sign) * np.sin(np.pi * t) ** 0.68
        lace = tint("311816")
        p, n = _on(
            np.vstack([a, a_eye[-1] * (1 - 2 * t)]),
            np.vstack([z, t * 0 + z_eye[-1]]),
            np.vstack([lift, 1.4 + 1.5 * np.sin(np.pi * t)]),
        )
        self.braid("CrossLacing", p, n, 1.25, lace, "Laces")
        t = np.linspace(0, 1, self.n(34, 12))
        s = np.array([[-1], [1]])
        a = s * (0.615 * np.sin(np.pi * t) + 0.024)
        z = 55 + 9 * np.sin(TAU * t) + s * 7 * np.sin(np.pi * t)
        p, n = _on(a, z, 4 + 4 * np.cos(np.pi * t) ** 2)
        self.braid("Bow", p, n, 1.29, lace, "Laces")
        a = s * (0.044 + 0.67 * t + 0.08 * np.sin(t * np.pi)) + 0.076 * np.sin(t * 5)
        z = 56 + (32 + 12 * s) * t
        p, n = _on(a, z, 2.7 + 4.6 * (1 - t) ** 2)
        self.braid("Ends", p, n, 1.22, lace, "Laces")
        self.braid(
            "Aglets",
            p[:, -max(2, self.n(4, 2)) :],
            n[:, -max(2, self.n(4, 2)) :],
            1.38,
            tint("966542"),
            "Brass",
        )
        p, n = _on(np.linspace(-0.19, 0.19, self.n(18, 8)), 54, 5.8)
        self.braid("BowKnot", p, n, 2.63, tint("391b18"), "Laces")


def _poles(p):
    return np.vstack((p[0, 0], p[1:-1].reshape(-1, 3), p[-1, 0]))


def _fan(n):
    k = np.arange(1, n - 1)
    return np.stack((k * 0, k + 1, k), axis=1)


def build(draw, bind, detail):
    for side in ("L", "R"):
        shoe = _Last(draw, bind, side, detail)
        shoe.outsole()
        shoe.leather()
        shoe.brogue()
        shoe.laces()
