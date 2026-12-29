"""Survey labels independent of the paint shaders.

Surface labels belong to the renderer. The second, much coarser set of
hair outlines is hand read from the supplied diptych. Exclude flyaway hairs,
pencil marks, the hat and its ribbon. Loose edges limit the accuracy of IoU.
"""

from __future__ import annotations

import numpy as np

from . import face, sitting
from .sensitivity import positions

NAMES = (
    "Ground",
    "Forehead",
    "Cheek",
    "Nose",
    "Orbit",
    "Jaw",
    "Lip",
    "Iris",
    "Sclera",
    "Lid",
    "Brows",
    "Nostril",
    "Mouth",
    "Enamel",
    "Ear",
    "Neck",
    "Hair",
    "Felt",
    "Ribbon",
    "Collar",
    "Shirt",
    "Tweed",
    "Tie",
    "Knot",
)
ID = {name: i for i, name in enumerate(NAMES)}


def part(path):
    if path == "Paper":
        return "Ground"
    group, name = path.split("/")[-2:]
    if group == "Fedora":
        return "Ribbon" if name.startswith(("Band", "Keeper")) else "Felt"
    if group == "Hair":
        return "Hair"
    if group == "Costume":
        if name in ("Neck", "Knot"):
            return name
        if name.startswith(("Piping", "Waistcoat")):
            return "Tweed"
        if name.startswith(("Blade", "Band")):
            return "Tie"
        if name.startswith(("Shirt", "Facing")):
            return "Shirt"
        return "Collar"
    if name in ("Brows", "Mouth"):
        return name
    if name.endswith("Ear"):
        return "Ear"
    if name.endswith("Naris"):
        return "Nostril"
    if name.endswith("Eye"):
        return "Sclera"
    if name.endswith(("Lashes", "Lid", "Waterline")):
        return "Lid"
    if name == "Tongue" or name.endswith(("Gingiva", "Buccal")):
        return "Mouth"
    if "Tooth" in name:
        return "Enamel"
    if name in ("Mask", "Glazes", "Freckles"):
        return "Cheek"
    raise ValueError(path)


def labels(data, p):
    """Assign one primary visible surface to each ray, ordered as NAMES."""
    obj = data["object_id"]
    out = np.array([ID[part(path)] for path in data["paths"]], np.uint8)[obj]
    # Only the skin and sclera have subregions on the moving head.
    needed = (out == ID["Cheek"]) | (out == ID["Sclera"])
    row, col, _, world = positions(data, p.lens, mask=needed)
    if not len(row):
        return out
    orient, shift = sitting.head(p)
    x, y, _ = ((world - shift) @ orient).T
    e = sitting.expression(p)
    visible = out[row, col]
    skin = visible == ID["Cheek"]

    def fill(mask, area):
        visible[skin & mask] = ID[area]

    # Survey the unmoved anatomy, undoing the lateral deformation of the jaw.
    xy = np.column_stack([x, y, y])
    q = xy.copy()
    for _ in range(10):
        q += xy - face.jaw_offset(q, e)
    x, y = q[:, :2].T
    fill(y > 14.0, "Forehead")
    fill(y < -54.0, "Jaw")
    fill(((abs(x) - 30.0) / 22.0) ** 2 + ((y - 2.0) / 15.0) ** 2 <= 1.0, "Orbit")
    fill((abs(x) < 11.0 + 7.0 * np.exp(-(((y + 34.0) / 11.0) ** 2))) & (y < 16.0) & (y > -45.0), "Nose")
    _, _, base, top, r = face.mouth(x, e)
    fill((y >= base) & (y <= top) & (r < 1.0), "Lip")
    u, v = face.iris_xy(np.sign(x), e)
    iris = face.limbus((x - u) / face.iris_scale(np.sign(x), e), y - v, np.sign(x), e) <= 6.16
    visible[iris & (visible == ID["Sclera"])] = ID["Iris"]
    out[row, col] = visible
    return out


FRONT = (
    (
        (397, 40),
        (421, 9),
        (443, 4),
        (472, 28),
        (513, 42),
        (552, 88),
        (579, 121),
        (607, 147),
        (630, 198),
        (648, 247),
        (663, 284),
        (684, 338),
        (701, 368),
        (697, 399),
        (676, 439),
        (689, 478),
        (682, 519),
        (652, 565),
        (623, 590),
        (656, 625),
        (624, 618),
        (595, 646),
        (557, 654),
        (532, 627),
        (516, 615),
        (517, 544),
        (536, 521),
        (546, 488),
        (547, 443),
        (562, 445),
        (579, 424),
        (572, 410),
        (552, 409),
        (553, 372),
        (540, 342),
        (523, 288),
        (505, 260),
        (470, 240),
        (447, 213),
        (437, 184),
        (432, 149),
        (408, 131),
        (393, 117),
        (368, 124),
        (346, 145),
        (354, 181),
        (348, 217),
        (338, 237),
        (313, 258),
        (282, 269),
        (262, 295),
        (245, 340),
        (236, 380),
        (240, 409),
        (222, 415),
        (214, 432),
        (225, 449),
        (250, 454),
        (258, 504),
        (266, 523),
        (286, 542),
        (291, 588),
        (287, 623),
        (263, 637),
        (236, 664),
        (194, 649),
        (163, 632),
        (146, 603),
        (125, 602),
        (104, 586),
        (91, 564),
        (82, 528),
        (102, 486),
        (79, 451),
        (68, 422),
        (81, 362),
        (111, 322),
        (143, 290),
        (91, 313),
        (133, 262),
        (112, 245),
        (131, 217),
        (170, 188),
        (191, 143),
        (220, 100),
        (257, 66),
        (280, 27),
        (315, 9),
        (357, 12),
    ),
)
# The turn is measured on the full diptych, including the few tips over the seam.
TURN = (
    (
        (1202, 149),
        (1162, 153),
        (1109, 176),
        (1050, 209),
        (988, 236),
        (932, 295),
        (916, 347),
        (873, 403),
        (836, 444),
        (833, 486),
        (819, 507),
        (851, 519),
        (825, 554),
        (814, 600),
        (831, 640),
        (866, 657),
        (893, 705),
        (934, 696),
        (968, 669),
        (1017, 659),
        (993, 684),
        (1035, 677),
        (1051, 655),
        (1084, 655),
        (1090, 623),
        (1064, 578),
        (1040, 512),
        (1024, 523),
        (1003, 518),
        (993, 504),
        (1007, 487),
        (1024, 485),
        (1026, 442),
        (1045, 399),
        (1060, 361),
        (1094, 311),
        (1126, 288),
        (1150, 252),
        (1140, 210),
        (1143, 185),
        (1168, 163),
    ),
    (
        (1181, 151),
        (1223, 142),
        (1270, 137),
        (1327, 161),
        (1382, 215),
        (1397, 279),
        (1405, 341),
        (1443, 380),
        (1463, 416),
        (1463, 449),
        (1440, 490),
        (1450, 527),
        (1449, 575),
        (1415, 590),
        (1412, 627),
        (1385, 646),
        (1359, 650),
        (1319, 643),
        (1294, 680),
        (1266, 681),
        (1277, 615),
        (1303, 601),
        (1317, 585),
        (1337, 536),
        (1344, 491),
        (1347, 453),
        (1343, 421),
        (1349, 398),
        (1342, 361),
        (1322, 333),
        (1309, 286),
        (1283, 254),
        (1250, 237),
        (1234, 205),
        (1221, 179),
    ),
)


def outline(turn):
    """Even-odd polygon fill on pixel centres, clipping at the diptych seam."""
    return polygon_mask(TURN if turn else FRONT, sitting.WIDTH * int(turn))


def polygon_mask(paths, x_offset=0.0):
    result = np.zeros((sitting.HEIGHT, sitting.WIDTH), bool)
    for path in paths:
        a = np.array(path, float) - [x_offset, 0.0]
        b = np.roll(a, -1, axis=0)
        x = np.arange(sitting.WIDTH) + 0.5
        for j in range(max(0, int(a[:, 1].min())), min(sitting.HEIGHT, int(np.ceil(a[:, 1].max())))):
            y = j + 0.5
            edge = (a[:, 1] > y) != (b[:, 1] > y)
            start = a[edge]
            dx, dy = (b[edge] - start).T
            intersections = start[:, 0] + (y - start[:, 1]) * dx / dy
            result[j] |= np.searchsorted(np.sort(intersections), x) % 2 == 1
    return result
