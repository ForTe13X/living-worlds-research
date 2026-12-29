"""Read the transported skin axes and measure what survived painting.

Every printed or reference angle comes from the same 9 x 9 pooled
quadrature bank. A visible stroke has no directed tip. The material
axis is measured separately on the Karma projection, before brushes.
"""

from __future__ import annotations

import numpy as np

from . import correspondence, fibre, flow, grainline, maps, plates

CYCLES = (3.8, 6.3, 9.8)


def reserved(x, y):
    # These blocks contributed no sample weights to the angle fit. Nearby
    # filter windows overlap, so this split cannot establish independence.
    return (x // 9 + 3 * (y // 9)) % 5 == 2


def image_support(f):
    return (f[..., 2] >= 0.32) & (f[..., 4] >= 1.25)


def difference(target, measured, use):
    dot = np.sum(target[..., :2] * measured[..., :2], axis=-1)
    return np.where(use, 0.5 * np.degrees(np.arccos(np.clip(dot, -1.0, 1.0))), -1.0).astype("f4")


def stats(values, mask):
    use = mask & (values >= 0.0)
    sample = values[use]
    return {
        "support": int(sample.size),
        "median_degrees": float(np.median(sample)) if sample.size else None,
        "p90_degrees": float(np.percentile(sample, 90)) if sample.size else None,
    }


def compare(axis, anchor, before, paint, cycles=CYCLES):
    inside = axis[..., 3] > 0.75
    wanted = inside & image_support(anchor)
    confidence = axis[..., 2] > 0.32
    mask = wanted & confidence
    before_mask = wanted & image_support(before)
    paint_mask = wanted & image_support(paint)
    paired = before_mask & paint_mask
    y, x = np.ogrid[: inside.shape[0], : inside.shape[1]]
    fields = {
        "reserved": reserved(x, y) & inside,
        "axis_deg": difference(anchor, axis, mask),
        "raw_deg": difference(anchor, before, before_mask),
        "print_deg": difference(anchor, paint, paint_mask),
        "paired": paired,
    }
    for name, source in (("flow", axis), ("anchor", anchor), ("raw", before), ("print", paint)):
        fields[name] = np.where(inside[..., None], source, 0.0).astype("f4")

    def score(where):
        return {
            "visible": int((inside & where).sum()),
            "anchor": int((wanted & where).sum()),
            "axis": stats(fields["axis_deg"], where),
            "raw": stats(fields["raw_deg"], where),
            "print": stats(fields["print_deg"], where),
            "raw_common": stats(fields["raw_deg"], where & paired),
            "print_common": stats(fields["print_deg"], where & paired),
        }

    report = {"cycles_px": cycles, "all": score(inside), "reserved": score(fields["reserved"])}
    return fields, report


def record(folder, path, anchor, render, *, wardrobe=False):
    key, filename, cycles = ("weft", "Weft", grainline.CYCLES) if wardrobe else ("lay", "Brush", CYCLES)
    layer = plates.read(path, tuple(f"{key}.{channel}" for channel in "RGB"))
    axis = fibre.decode(correspondence.cell_means(layer))
    del layer
    if not np.any(axis[..., 3] > 0.75):
        raise ValueError(f"Empty {key} field")
    # A simple display transform on the Karma beauty for the comparison.
    # The raw picture includes the lighting and microgeometry.
    raw = plates.read(path, ("R", "G", "B", "A"))
    rgb = raw[..., :3] / np.maximum(raw[..., 3:], 0.001)
    flat = correspondence.cell_means(np.maximum(0.0, rgb) ** (1.0 / 2.2)) * 255.0
    del rgb, raw
    fields, report = compare(
        axis, *(flow.bandpass(im, cycles=cycles) for im in (anchor, flat, render)), cycles=cycles
    )
    np.savez_compressed(folder / (filename + ".npz"), **fields)
    layers = {key: a for key, a in fields.items() if a.ndim == 2}
    for key in ("anchor", "raw", "print", "flow"):
        suffix = ["cos2", "sin2", "coherence"] + (
            ["coverage"] if key == "flow" else ["wavelength_px", "strength"]
        )
        layers.update(maps.components(key + ".", fields[key], suffix))
    channels = maps.exr(folder / "maps" / (filename.lower() + ".exr"), layers)
    return report, channels
