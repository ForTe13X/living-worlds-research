# SPDX-License-Identifier: MIT
"""Reuse a sealed character's three skin maps after a costume or motion edit.

The inputs are the final unwrapped Hero chart, before rasterisation. No
per-role scratch directory or second copy of the PNGs is needed.
"""

from __future__ import annotations

import hashlib
import json
import struct
import zlib
from pathlib import Path

import numpy as np

from . import muse_skin, take


def signature(raw, columns, cuts, size, sites, gain):
    """Bind the chart to its bake code, colour gain, freckles and texel pitch."""
    h = hashlib.sha256()
    for module in ("forms", "muse_skin", "muse_swatches", "role_atlas"):
        code = Path(__file__).with_name(module + ".py").read_bytes().replace(b"\r\n", b"\n")
        h.update(hashlib.sha256(code).digest())
    controls = [
        np.__version__,
        zlib.ZLIB_RUNTIME_VERSION,
        int(columns),
        list(map(int, cuts)),
        int(size),
        len(raw),
        len(sites),
        None if gain is None else list(map(float, gain)),
    ]
    h.update(json.dumps(controls, allow_nan=False).encode("ascii"))
    h.update(raw)
    h.update(sites)
    return h.hexdigest()


def read_maps(path, size):
    """Seek only the three recorded images, even on a 700 MB fitted character."""
    from . import muse_ensemble

    with path.open("rb") as stream:
        doc, length = muse_ensemble.header(stream, path)
        base = stream.tell()

        def read(label):
            (image,) = [m for m in doc["images"] if m.get("name") == label]
            view = doc["bufferViews"][image["bufferView"]]
            start, count = view["byteOffset"], view["byteLength"]
            if (
                image.get("mimeType") != "image/png"
                or view["buffer"] != 0
                or start < 0
                or count < 32
                or count > size * size * 4 + 4096
                or start + count > length
            ):
                raise ValueError("Invalid skin map " + label)
            stream.seek(base + start)
            image = stream.read(count)
            if (
                len(image) != count
                or not image.startswith(b"\x89PNG\r\n\x1a\n")
                or image[16:24] != struct.pack(">II", size, size)
            ):
                raise ValueError("Unexpected skin map size for " + label)
            return image

        return muse_skin.Maps(*(read("Skin_Mask" + suffix) for suffix in ("", "_Film", "_Pores")))


class Baker:
    def __init__(self, source, folder, archive, key):
        self.source = source
        self.folder = folder
        self.archive = archive
        self.key = key
        self.stamp = None

    def __call__(self, raw, columns, cuts, size, sites, gain):
        self.stamp = signature(raw, columns, cuts, size, sites, gain)
        model = self.archive.get("players", {}).get(self.key, {}).get("glb", {})
        if self.stamp != model.get("skin_sha256"):
            return muse_skin.bake(raw, columns, cuts, size, sites, gain)

        name = f"Actor-{self.key}.glb"
        path = "Players/" + name
        if (
            name != model.get("file")
            or size != model.get("skin_size")
            or not take.local_entry(self.source, self.folder, path)
            or not take.match(self.source, {path: self.archive["files"].get(path)})
        ):
            raise ValueError("Unsealed skin donor for " + self.key)
        maps = read_maps(self.source / path, size)
        print("Reusing", self.key, size, "skin maps", flush=True)
        return maps
