"""A common needlework cartoon for brocade and underglaze.

The drawing is a set of material weights, made from the same curves
at the local scale of each craft. No photographic or painted input.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen

# Channels carry lacquer red, gold and porcelain white. Alpha is total
# coverage. Uncoloured areas of the drawing are carbon black.
GOLD = (0, 255, 0)
BRONZE = (0, 82, 0)
LIGHT = (0, 117, 138)
FOAM = (0, 21, 234)
DOWN = (0, 9, 126)
SMOKE = (0, 32, 56)
BLACK = (0, 0, 0)
RED = (255, 0, 0)


class Cartoon:
    def __init__(self, w, h, physical_width):
        self.image = QImage(w, h, QImage.Format.Format_RGBA8888_Premultiplied)
        self.image.fill(0)
        self.q = QPainter(self.image)
        self.q.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.q.scale(w / physical_width, w / physical_width)

    def data(self):
        self.q.end()
        return (
            np.frombuffer(self.image.constBits(), dtype=np.uint8)
            .reshape(self.image.height(), self.image.width(), 4)
            .copy()
        )

    def paint(self, path, line, colour, width):
        if line is None:
            self.q.setPen(Qt.PenStyle.NoPen)
        else:
            pen = QPen(QColor(*line))
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            pen.setWidthF(width * 1.19)
            self.q.setPen(pen)
        self.q.setBrush(Qt.BrushStyle.NoBrush if colour is None else QColor(*colour))
        self.q.drawPath(path)

    def path(self, p, *commands, line=GOLD, fill=None, width=2.3):
        result = QPainterPath(QPointF(*p))
        for args in commands:
            if len(args) == 2:
                result.lineTo(*args)
            elif len(args) == 4:
                result.quadTo(*args)
            elif len(args) == 6:
                result.cubicTo(*args)
            else:
                raise ValueError("A stitch needs a line, quadratic or cubic")
        if fill is not None:
            result.closeSubpath()
        self.paint(result, line, fill, width)

    def dot(self, x, y, r, tint, ratio=1.0):
        path = QPainterPath()
        path.addEllipse(QPointF(x, y), r, r * ratio)
        self.paint(path, None, tint, 0.0)

    def pinion(self, root, tip, lift, w, col, shade):
        a, b = np.asarray(root), np.asarray(tip)
        d = b - a
        n = np.array([d[1], -d[0]]) / np.linalg.norm(d)
        # Curled inner vane and two finer shafts of couched thread.
        p = a + 0.42 * d + n * (lift + w)
        q = b - 0.28 * d + n * (lift + 0.76 * w)
        r = b - 0.24 * d + n * (lift - 1.18 * w)
        s = a + 0.38 * d + n * (lift - 0.97 * w)
        self.path(a, (*p, *q, *b), (*r, *s, *a), fill=col, line=shade, width=2.35)
        self.path(a, (*(p - 0.26 * w * n), *(q - 0.42 * w * n), *b), line=LIGHT, width=2.22)
        u = a + 0.071 * d
        self.path(
            u,
            (*(s + 0.7 * w * n), *(r + 0.96 * w * n), *(b - 0.085 * d + n * 0.24 * lift)),
            line=GOLD,
            width=1.87,
        )
        self.path(
            u,
            (*(s + 0.16 * w * n), *(r + 0.47 * w * n), *(b - 0.153 * d + n * 0.46 * lift)),
            line=shade,
            width=1.46,
        )

    def crane(self, x, y, span, angle):
        """Head to the left. One rising wing and one wing breaking towards us."""
        q = self.q
        q.save()
        q.translate(x, y)
        q.rotate(angle)
        q.scale(span / 1048.0, span / 1048.0)
        q.translate(-510.0, -385.0)
        # Two long legs with tarsi stretching beyond the tail.
        for j in range(2):
            b = 23 * j
            self.path(
                (604, 416 + b * 0.18),
                (758, 455 + b, 920, 540 + b, 977 - 18 * j, 556 + b),
                line=BRONZE,
                width=6.0,
            )
            self.path((634, 423 + b * 0.18), (767, 456 + b, 920, 537 + b, 982 - 18 * j, 555 + b), width=3.4)
            self.dot(848 - 17 * j, 497 + 18 * j, 5.4, GOLD)
            for t in [-1.0, 0.0, 1.0]:
                self.path(
                    (973 - 18 * j, 555 + b),
                    (990, 562 + b + 5 * t, 1034 - 27 * j - 18 * abs(t), 570 + b + 14 * t),
                    width=2.3,
                )
        for i in range(5):
            self.pinion((575, 413), (756 + 11 * (4 - i), 412 + 18 * i), -15 + i, 16, BLACK, BRONZE)
        # Far wing. Primary feathers get progressively shorter.
        self.path(
            (472, 385),
            (566, 361, 603, 242, 643, 185),
            (731, 173, 797, 108, 847, 69),
            (810, 253, 728, 410, 590, 442),
            fill=SMOKE,
            line=BRONZE,
            width=4.0,
        )
        for i in range(12, -1, -1):
            t = i / 12.0
            b = (917 - 128 * t - 58 * t * t, 18 + 386 * t**0.872)
            a = (631 - 55 * t, 202 + 184 * t)
            self.pinion(a, b, -27 + 45 * t, 21 - 2 * t, (DOWN, FOAM, DOWN)[i % 3], BRONZE)
        for j in range(3):
            for i in range(12, -1, -1):
                t = i / 12.0
                a = (553 + 76 * (1 - t) + j * 5, 208 + 151 * t + 9 * j)
                b = (739 - 77 * t + 34 * (2 - j), 144 + 267 * t + 18 * j)
                self.pinion(a, b, 12.0 - 25 * t, 12.0, (FOAM, DOWN, FOAM)[j], BRONZE)
        # Underside and outer sweep of the neck.
        self.path(
            (167, 214),
            (223, 198, 238, 238, 265, 284),
            (307, 352, 343, 396, 454, 375),
            (530, 359, 553, 335, 638, 390),
            (670, 403, 716, 420, 734, 431),
            (614, 431, 584, 474, 456, 454),
            (351, 438, 301, 404, 258, 334),
            (229, 282, 217, 250, 169, 245),
            fill=FOAM,
            line=GOLD,
            width=5.0,
        )
        self.path(
            (179, 225),
            (242, 212, 247, 310, 301, 351),
            (272, 348, 256, 304, 225, 268),
            (199, 244, 181, 248, 163, 238),
            fill=BLACK,
            line=BRONZE,
            width=3.2,
        )
        for j in range(4):
            self.path(
                (243, 265 + j * 6),
                (287, 336 + j * 7, 322, 403 + j * 5, 430, 400 + j * 7),
                line=(LIGHT, DOWN, BRONZE, DOWN)[j],
                width=3.0,
            )
        for i in range(10):
            self.pinion(
                (460 + i * 8, 386 + i * 4),
                (618 + i * 10, 426 + i * 0.8),
                10.0,
                11.0,
                DOWN if i % 2 else FOAM,
                BRONZE,
            )
        # Near wing. Broad fingered tips follow a second, lower arc.
        self.path(
            (560, 403),
            (446, 383, 369, 473, 315, 502),
            (234, 551, 179, 580, 90, 594),
            (250, 633, 457, 579, 555, 481),
            (583, 455, 586, 424, 560, 403),
            fill=DOWN,
            width=6.0,
        )
        for i in range(13, -1, -1):
            t = i / 13.0
            self.pinion(
                (367 + 175 * t, 479 - 39 * t),
                (38 + 523 * t, 566 + 80 * np.sin(np.pi * t) - 14 * t),
                42 - 7 * t,
                17.3 + 8 * t,
                DOWN if i % 4 == 2 else FOAM,
                BRONZE,
            )
        for j in range(3):
            for i in range(15, -1, -1):
                t = i / 15.0
                self.pinion(
                    (380 + 176 * t, 474 - 49 * t - 11 * j),
                    (225 + 130 * j * 0.43 + (376 - 43 * j) * t, 554 - 49 * j - 32 * t - 18 * t * t),
                    13.0 - 21 * t,
                    11.8 - j * 1.67,
                    FOAM if (i + j) % 4 else DOWN,
                    BRONZE,
                )
        self.path((341, 485), (437, 420, 500, 375, 586, 412), line=LIGHT, width=6.7)
        # Red crown and slim slightly lifted bill.
        self.path(
            (139, 222),
            (147, 198, 207, 195, 222, 231),
            (188, 221, 178, 259, 146, 240),
            fill=FOAM,
            line=GOLD,
            width=3.1,
        )
        self.path(
            (134, 226),
            (159, 218, 182, 221, 218, 234),
            (186, 228, 159, 256, 133, 233),
            fill=BLACK,
            line=BRONZE,
            width=2.0,
        )
        self.path(
            (141, 218),
            (150, 199, 192, 196, 205, 213),
            (182, 211, 156, 219, 141, 218),
            fill=RED,
            line=BRONZE,
            width=1.4,
        )
        self.dot(159, 229, 8.6, GOLD)
        self.dot(159, 229, 5.2, BLACK)
        self.dot(157, 227, 1.6, FOAM)
        self.path((139, 223), (4, 195), (140, 239), fill=GOLD, line=BRONZE, width=1.4)
        self.path((35, 204), (140, 232), line=BLACK, width=2.7)
        q.restore()

    def curl(self, x, y, length, angle, thickness=1.0):
        q = self.q
        q.save()
        q.translate(x, y)
        q.rotate(angle)
        q.scale(length / 1000.0, length / 1000.0)
        # Split the passing cloud around an open centre, then pick
        # up its trailing edge with a second, finer stroke.
        self.path(
            (0, 0),
            (182, -35, 232, 58, 372, 9),
            (490, -18, 578, -135, 670, -86),
            (741, -37, 578, 7, 604, -31),
            (615, -51, 653, -54, 653, -54),
            width=5.1 * thickness,
        )
        self.path(
            (62, 3),
            (184, -7, 226, 79, 400, 18),
            (557, -40, 576, -113, 654, -78),
            (670, -69, 671, -63, 671, -63),
            width=2.81 * thickness,
        )
        self.path(
            (496, -67),
            (561, -107, 662, -169, 704, -117),
            (772, -111, 748, -45, 711, -21),
            (675, 6, 662, 38, 722, 25),
            (824, 6, 882, -29, 1000, -19),
            width=4.96 * thickness,
        )
        self.path(
            (734, -103), (801, -64, 727, -34, 724, -3), (716, 23, 906, -60, 948, -28), width=2.7 * thickness
        )
        self.path(
            (816, 20), (719, 61, 663, 67, 641, 32), (607, -13, 729, -36, 682, -82), width=3.37 * thickness
        )
        self.dot(619, 22, 5.3 * thickness, GOLD)
        q.restore()

    def braid(self, y, period, sign=1):
        q = self.q
        q.save()
        q.translate(0, y)
        q.scale(period / 100.0, period * sign / 100.0)
        self.path((-10.0, -2.0), (5600.0, -2.0), width=1.94)
        self.path((-10.0, -5.0), (5600.0, -5.0), width=0.81)
        self.path((-10.0, 25.0), (5600.0, 25.0), width=1.11)
        for i in range(51):
            self.path(
                (0, 12),
                (14, 12, 19, 23, 31, 21),
                (42, 20, 49, 5, 42, 4),
                (37, 2, 35, 11, 36, 13),
                (22, 10, 18, -7, 9, 5),
                (6, 9, 13, 11, 15, 7),
                width=1.96,
            )
            self.path(
                (50, 16),
                (38, 22, 59, 23, 66, 15),
                (75, 3, 80, 3, 87, 7),
                (90, 12, 79, 13, 78, 8),
                width=2.41,
            )
            self.path((50, 3), (56, 7, 57, 14, 53, 16), (49, 19, 43, 12, 50, 3), fill=BRONZE, width=1.45)
            self.path((91, 9), (94, 11, 97, 12, 100, 12), width=1.79)
            self.dot(27, 8, 1.19, FOAM)
            self.dot(65, 6, 1.39, GOLD)
            self.dot(79, 18, 1.36, GOLD)
            q.translate(100, 0)
        q.restore()


def weights(silk, width, height):
    """Material coordinates in mm, origin at the top-left."""
    from . import enamel

    span = enamel.LENGTH if silk else enamel.WIDTH
    h = span * height / width
    art = Cartoon(width, height, span)
    if silk:
        art.braid(16.0, 72.0)
        art.braid(h - 16.0, 72.0, -1)
        x = span * enamel.WING
        art.crane(x, h * (1.0 - enamel.SELVEDGE), 307.0, 7.1)
        art.curl(x - 544.0, h * 0.664, 334.0, -3.6, 1.36)
        art.curl(x + 177.0, h * 0.52, 348.0, -5.2, 1.18)
        art.curl(x - 814.0, h * 0.362, 286.0, 8.0, 1.12)
        art.curl(x + 656.0, h * 0.204, 226.0, 7.7, 1.04)
        for x0 in [61.0, 681.0, 1056.0, 1413.0, 2596.0, 2944.0, 3288.0]:
            art.curl(x0, h * 0.794, 121.0, -3.57, 0.852)
        art.curl(371.0, h * 0.577, 421.0, 4.96, 0.932)
        art.curl(3012.0, h * 0.451, 316.0, 5.91, 1.01)
    else:
        art.crane(span * 0.5, h - enamel.SHOULDER, 186.0, 16.3)
        art.curl(114.0, h - 127.0, 174.0, 8.0, 1.414)
        art.curl(393.0, h - 184.0, 113.0, -11.0, 1.628)
        art.curl(451.0, h - 118.0, 182.0, -8.0, 0.92)
        art.curl(284.0, h - 95.0, 149.0, -7.0, 1.657)
        art.curl(47.0, h - 191.0, 106.0, -1.2, 1.1)
        art.curl(136.0, h - 209.0, 76.0, 3.0, 1.3)
    return art.data()
