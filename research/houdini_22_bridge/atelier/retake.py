"""Keep unchanged Karma exposures when a Muse performance is redirected."""

from __future__ import annotations

from math import ceil, floor

from . import take


def affected(times, changed, count):
    """Expand a changed knot through its interpolation span and the renderer's sample window.

    The four cameras expose at most half a frame in total. Hydra can still
    request motion samples one frame either side of centre. Include both
    neighbours, plus those outer samples, and extend end values to the cut.
    """
    frames = set()
    for i in changed:
        first = ceil(times[i - 1]) - 1 if i else 1
        last = floor(times[i + 1]) + 1 if i + 1 < len(times) else count
        frames.update(range(max(first, 1), min(count, last) + 1))
    return frames


def compare(source, destination, count):
    """Compare two flattened studio exports, including invisible render inputs.

    A structural change invalidates the entire roll. Only differences in
    values on identical time grids can have a local effect. No tolerances
    on poses, lights, camera settings or material parameters.
    """
    from pxr import Sdf, UsdUtils

    def layer(folder):
        return Sdf.Layer.FindOrOpen(str(folder / "Theatre.usdc"))

    left, right = layer(source), layer(destination)
    paths = []
    for stage in (left, right):
        layers, assets, missing = UsdUtils.ComputeAllDependencies(stage.identifier)
        if assets or missing or layers != [stage] or stage.GetExternalReferences():
            return set(), "Scene uses external dependencies"
        order = []
        stage.Traverse("/", order.append)
        paths.append(order)
    if paths[0] != paths[1]:
        return set(), "Scene paths or order changed"

    keep = set(range(1, count + 1))
    changes = {}
    for path in paths[0]:
        a, b = left.GetObjectAtPath(path), right.GetObjectAtPath(path)
        if a is None and b is None:  # Target paths are covered by their owning specs.
            continue
        if type(a) is not type(b) or set(a.ListInfoKeys()) != set(b.ListInfoKeys()):
            return set(), f"Specification changed at {path}"
        for key in a.ListInfoKeys():
            if key != "timeSamples":
                if a.GetInfo(key) != b.GetInfo(key):
                    return set(), f"{key} changed at {path}"
                continue
            times = a.ListTimeSamples()
            if times != b.ListTimeSamples():
                return set(), f"Timing grid changed at {path}"
            changed = [
                i
                for i, t in enumerate(times)
                if left.QueryTimeSample(path, t) != right.QueryTimeSample(path, t)
            ]
            if changed:
                keep.difference_update(affected(times, changed, count))
                changes[str(path)] = {
                    "samples": len(changed),
                    "first": times[changed[0]],
                    "last": times[changed[-1]],
                }
    return keep, changes


class Original:
    """Read the inputs needed for a new take without opening the old HIP."""

    def __init__(self, source, destination, study, version):
        self.source, self.destination = source.resolve(), destination.resolve()
        if self.destination.is_relative_to(self.source) or any(self.destination.iterdir()):
            raise ValueError("Select a fresh take outside the original film")
        self.fingerprint = take.digest(self.source / "manifest.json")
        self.shot, self.index, self.plates = take.original_roll(self.source, self.destination, version)
        if self.shot["study"] != study or study not in ("poste", *take.BOOKSHOP):
            raise ValueError("Expected the same Muse shot")

    def direct(self, changes):
        """Start from the previous performance. Revalidate the native control limits."""
        dials = [
            f"{k}={int(v) if isinstance(v, bool) else v}" for k, v in self.shot.get("direction", {}).items()
        ]
        return take.direct(self.shot["study"], dials) | (changes or {})

    def copy(self, names):
        files = {name: self.shot["inputs"][name] for name in names}
        take.copy_verified(self.source, self.destination, files)

    def actors(self):
        name = "Cast.json"
        if not take.match(self.source, {name: self.shot["inputs"][name]}):
            raise ValueError("Garden cast receipt changed")
        return self.source

    def track(self):
        names = ["Foley.wav"]
        if "Sound.json" in self.shot["inputs"]:
            names.append("Sound.json")
        self.copy(names)
        return self.shot["sound"]

    def reuse(self, info):
        """Import verified plates into the new shoot before exposure."""
        source, destination, original = self.source, self.destination, self.shot
        output = destination / "plates.json"
        if output.exists() or (destination / "light").exists():
            raise ValueError("Select a fresh take outside the original film")
        if take.digest(source / "manifest.json") != self.fingerprint:
            raise ValueError("Source changed during the retake")
        for key in ("study", "stem", "count", "width", "height", "camera", "shutter", "samples", "fields"):
            if original[key] != info[key]:
                raise ValueError(f"Cannot reuse a take with different {key}")
        name = "Theatre.usdc"
        for folder, shot in ((source, original), (destination, info)):
            if not take.match(folder, {name: shot["inputs"][name]}):
                raise ValueError(f"Modified USD in {folder}")
        keep, changes = compare(source, destination, info["count"])
        wanted = [f"light/shot.{frame:04d}.exr" for frame in sorted(keep)]
        selected = {k: self.plates[k] for k in wanted}
        take.copy_verified(source, destination, selected)
        take.write(
            destination / "Reuse.json",
            {
                "source_manifest_sha256": self.fingerprint,
                "source_shoot_sha256": self.index["shoot.json"],
                "source_plates_sha256": self.index["plates.json"],
                "source_scene_sha256": original["inputs"][name],
                "scene_sha256": info["inputs"][name],
                "changes": changes,
                "copied": sorted(keep),
            },
        )
        take.write(output, selected)
        print(
            f"Kept {len(keep)} of {info['count']} exposures. See {destination / 'Reuse.json'}", flush=True
        )
