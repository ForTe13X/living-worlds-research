# SPDX-License-Identifier: MIT
"""Dependency-free minimal OpenEXR (scanline, uncompressed, FLOAT32) writer + reader.

Enough for pixel-registered survey maps consumed by Houdini/Copernicus/Nuke.
Channels are written alphabetically, as required by the OpenEXR spec.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np


def _attr(name: str, typ: str, payload: bytes) -> bytes:
    return name.encode() + b"\0" + typ.encode() + b"\0" + struct.pack("<i", len(payload)) + payload


def write_exr(path: Path, channels: dict[str, np.ndarray]) -> None:
    names = sorted(channels)
    arrs = [np.ascontiguousarray(channels[n], dtype="<f4") for n in names]
    h, w = arrs[0].shape
    for a in arrs:
        if a.shape != (h, w):
            raise ValueError("all EXR channels must share one shape")
    chl = b"".join(n.encode() + b"\0" + struct.pack("<iB3xii", 2, 0, 1, 1) for n in names) + b"\0"
    box = struct.pack("<iiii", 0, 0, w - 1, h - 1)
    header = b"".join([
        struct.pack("<ii", 20000630, 2),
        _attr("channels", "chlist", chl),
        _attr("compression", "compression", b"\0"),
        _attr("dataWindow", "box2i", box),
        _attr("displayWindow", "box2i", box),
        _attr("lineOrder", "lineOrder", b"\0"),
        _attr("pixelAspectRatio", "float", struct.pack("<f", 1.0)),
        _attr("screenWindowCenter", "v2f", struct.pack("<ff", 0.0, 0.0)),
        _attr("screenWindowWidth", "float", struct.pack("<f", 1.0)),
        b"\0",
    ])
    line_bytes = 4 * w * len(names)
    block = 8 + line_bytes
    base = len(header) + 8 * h
    offsets = struct.pack(f"<{h}Q", *[base + y * block for y in range(h)])
    stacked = np.stack(arrs, 1)  # [h, C, w]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(header)
        f.write(offsets)
        for y in range(h):
            f.write(struct.pack("<ii", y, line_bytes))
            f.write(stacked[y].tobytes())


def read_exr(path: Path) -> dict[str, np.ndarray]:
    """Reader for files produced by :func:`write_exr` (self-test / verification)."""
    data = Path(path).read_bytes()
    assert struct.unpack_from("<i", data, 0)[0] == 20000630
    p = 8
    attrs = {}
    while data[p] != 0:
        e = data.index(b"\0", p)
        name = data[p:e].decode()
        p = e + 1
        e = data.index(b"\0", p)
        p = e + 1
        (size,) = struct.unpack_from("<i", data, p)
        p += 4
        attrs[name] = data[p:p + size]
        p += size
    p += 1
    names = []
    c = attrs["channels"]
    q = 0
    while c[q] != 0:
        e = c.index(b"\0", q)
        names.append(c[q:e].decode())
        q = e + 1 + 16
    x0, y0, x1, y1 = struct.unpack("<iiii", attrs["dataWindow"])
    w, h = x1 - x0 + 1, y1 - y0 + 1
    offs = struct.unpack_from(f"<{h}Q", data, p)
    out = np.zeros((len(names), h, w), np.float32)
    for y, o in enumerate(offs):
        line = np.frombuffer(data, "<f4", count=w * len(names), offset=o + 8).reshape(len(names), w)
        out[:, y] = line
    return {n: out[i] for i, n in enumerate(names)}
