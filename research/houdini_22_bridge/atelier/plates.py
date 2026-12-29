"""Read native multilayer Karma plates without treating data as display colour."""

from __future__ import annotations

import numpy as np


def read(path, channels, width=None, height=None):
    import OpenImageIO as oiio

    im = oiio.ImageInput.open(str(path))
    if im is None:
        raise ValueError(f"Cannot open {path}: {oiio.geterror()}")
    try:
        index = 0
        while im.seek_subimage(index, 0):
            spec = im.spec()
            names = spec.channelnames
            if all(name in names for name in channels):
                first = names.index(channels[0])
                count = len(channels)
                if list(names[first : first + count]) != list(channels):
                    raise ValueError(f"Discontiguous channels {names} in {path}")
                # Cropped test renders have a smaller data window.
                if width and (spec.full_width, spec.full_height) != (width, height):
                    raise ValueError(f"Unexpected display window in {path}")
                image = im.read_image(index, 0, first, first + count, oiio.FLOAT)
                if image is None or not np.isfinite(image).all():
                    raise ValueError(f"Bad layer {channels} in {path}")
                return image
            index += 1
        raise ValueError(f"Missing channels {channels} in {path}")
    finally:
        im.close()


def check(path, width, height, bristles=False):
    read(path, ("R", "G", "B", "A"), width, height)
    if bristles:
        matte = read(path, ("medium.R", "medium.G", "medium.B"), width, height)
        dye = weave(path)
        # XPU can silently save zeroes for an unsupported primvar format.
        occupied = coverage(path)
        # The fibre pass is normalised by the same camera samples as
        # the material ID. Straight lines preserve unit length.
        axis = read(path, ("lay.R", "lay.G", "lay.B"))
        if (
            np.max(axis[..., 2]) < 0.21
            or (axis[..., :2] > axis[..., 2:] + 0.0011).any()
            or np.max(axis[..., 2] - matte[..., 0]) > 0.0011
            or axis.min() < -0.001
        ):
            raise ValueError(f"Invalid facial planes in {path}")
        del axis
        grain = read(path, ("weft.R", "weft.G", "weft.B"))
        if (
            (grain.shape[:2] == (height, width) and grain[..., 2].max() < 0.25)
            or (grain[..., :2] > grain[..., 2:] + 0.0011).any()
            or np.max(grain[..., 2] - occupied[..., 0]) > 0.0011
            or grain.min() < -0.001
        ):
            raise ValueError(f"Invalid pattern grain in {path}")
        del grain
        edges = read(path, ("edges.R", "edges.G", "edges.B"))
        if (
            edges.min() < -0.001
            or edges[..., 0].max() < 0.25
            or edges[..., 2].max() < 0.25
            or np.max(edges.sum(2) - matte[..., 0]) > 0.0016
        ):
            raise ValueError(f"Invalid detail coverage in {path}")
        del edges
        fibers = tuft(path)
        if (
            np.max(abs(fibers[..., 2] - matte[..., 2])) > 0.0011
            or (fibers[..., :2] > fibers[..., 2:] + 0.0011).any()
            or fibers.min() < -0.001
        ):
            raise ValueError(f"Invalid fibre field in {path}")
        if (
            not np.any(matte > 0.0)
            or np.max(matte) > 1.001
            or np.min(matte) < -0.001
            or dye.min() < -0.001
            or (dye.sum(axis=2) + matte[:, :, 0] + matte[:, :, 2] - occupied[:, :, 0]).max() > 0.0015
            or occupied.min() < -0.001
            or occupied.max() > 1.001
            or (matte[:, :, 0] + matte[:, :, 2] - occupied[:, :, 0]).max() > 0.001
            or (matte[:, :, 1] - occupied[:, :, 0]).max() > 0.001
        ):
            raise ValueError(f"Invalid painting mask in {path}")


def tuft(path):
    return read(path, ("tuft.R", "tuft.G", "tuft.B"))


def weave(path):
    return read(path, ("weave.R", "weave.G", "weave.B"))


def coverage(path):
    return read(path, ("occupied.occupied",))


def survey_maps(folder, path):
    """Resample each *visibility average* to the plate, separately from
    the primary ray address and the final denoised alpha.
    """
    from . import correspondence, maps

    mask = read(path, ("medium.R", "medium.G", "medium.B"))
    dye = weave(path)
    native = coverage(path)
    alpha = read(path, ("A",))
    err = np.abs(native - alpha)
    sample = correspondence.cell_means(native)[:, :, 0]
    fields = {
        **maps.components("medium.", correspondence.cell_means(mask), ["face", "detail_or_hat", "hair"]),
        **maps.components("weave.", correspondence.cell_means(dye), ["tweed", "linen", "silk"]),
        "beauty_alpha": correspondence.cell_means(alpha)[:, :, 0],
        "coverage": sample,
    }
    names = maps.exr(folder / "maps" / "medium.exr", fields)
    audit = {
        "source": "occupied",
        "display_subpixels": int(native.size),
        "display_alpha_difference_max": float(err.max()),
        "display_alpha_difference_mean": float(err.mean()),
        "display_alpha_above_005": int((err > 0.05).sum()),
        "textile_coverage_px": dict(
            zip(
                ("tweed", "linen", "silk"),
                [float(c.sum()) for c in np.moveaxis(correspondence.cell_means(dye), -1, 0)],
                strict=True,
            )
        ),
        "class_excess_max": float((dye.sum(axis=2) + mask[..., 0] + mask[..., 2] - native[..., 0]).max()),
    }
    return sample, names, audit, fields["medium.hair"]
