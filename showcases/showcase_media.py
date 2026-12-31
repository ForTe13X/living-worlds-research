# SPDX-License-Identifier: MIT
"""Frame and stream checks shared by the Blender and Houdini cinema pipelines."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
import wave
from fractions import Fraction
from pathlib import Path

FPS = 24
FRAME_COUNT = 288
DURATION = FRAME_COUNT / FPS
FRAME_IDS = range(1, FRAME_COUNT + 1)


def parse_frames(spec: str, frame_count: int = FRAME_COUNT) -> set[int]:
    """Parse inclusive frame intervals without silently skipping bad input."""
    if spec.strip().lower() == "all":
        return set(range(1, frame_count + 1))
    frames = set()
    for part in spec.split(","):
        match = re.fullmatch(r"\s*(\d+)(?:\s*-\s*(\d+))?\s*", part)
        if match is None:
            raise ValueError(f"Invalid frame selection: {part!r}")
        start = int(match[1])
        end = int(match[2] or start)
        if not 1 <= start <= end <= frame_count:
            raise ValueError(f"Expected frames in ascending order within 1..{frame_count}: {part}")
        frames.update(range(start, end + 1))
    return frames


def write_report(path: Path, data: dict) -> None:
    """A partial JSON write must never be mistaken for a completed run."""
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        candidate = Path(temp) / path.name
        candidate.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
        candidate.replace(path)


def frame_path(directory: Path, frame: int) -> Path:
    return directory / f"frame_{frame:04d}.png"


def render_still(scene, path: Path) -> None:
    """Keep the previous PNG intact if Blender cancels or writes a partial frame."""
    import bpy

    size = scene.render.resolution_x, scene.render.resolution_y
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        candidate = Path(temp) / path.name
        scene.render.filepath = str(candidate.resolve())
        try:
            result = bpy.ops.render.render(write_still=True)
            if "FINISHED" not in result or not reusable_frame(candidate, size):
                raise RuntimeError(f"Blender did not finish {path}")
            candidate.replace(path)
        finally:
            scene.render.filepath = str(path)


def reusable_frame(path: Path, size: tuple[int, int]) -> bool:
    """Blender's embedded Python has no Pillow. Check dimensions and the PNG end marker."""
    try:
        with path.open("rb") as stream:
            header = stream.read(24)
            if header[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR":
                return False
            if (int.from_bytes(header[16:20], "big"), int.from_bytes(header[20:24], "big")) != size:
                return False
            stream.seek(-12, os.SEEK_END)
            return stream.read() == b"\x00\x00\x00\x00IEND\xaeB`\x82"
    except OSError:
        return False


def require_frames(directory: Path, size: tuple[int, int], frames=FRAME_IDS) -> None:
    invalid = [f for f in frames if not reusable_frame(frame_path(directory, f), size)]
    if invalid:
        raise ValueError(f"{directory}: {len(invalid)} missing, incomplete or wrong-size PNGs "
                         f"(expected {size[0]}x{size[1]}), first frames {invalid[:10]}")


def file_digest(path: Path) -> str:
    # Keep a single buffer across large EXRs, stages and editing masters.
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        chunk = memoryview(bytearray(1 << 20))
        while n := stream.readinto(chunk):
            digest.update(chunk[:n])
    return digest.hexdigest()


def render_inputs(script: Path, *assets: Path) -> dict:
    """Identify scene code and assets without leaking machine-specific paths."""
    # Labels, reports and audio post-processing do not affect scene geometry.
    # Keep the dependency lists explicit so a caption edit cannot invalidate
    # an expensive render or make an otherwise valid interrupted run unusable.
    modules = {
        "render_annie_hall_v12.py": (
            "biomech_solver", "character_builder", "framing", "park_builder", "park_patterns", "park_dental", "park_gaze",
            "../../research/houdini_22_bridge/atelier/bite",
            "../../research/houdini_22_bridge/atelier/dentition",
            "../../research/houdini_22_bridge/atelier/forms",
        ),
        "run_blakey_v18.py": ("groove_clock", "instruments_stage", "materials_lighting",
                              "musicians_rig_zeroclip", "stage_camera", "../cinematography"),
        "render_wuxia_cinema_v2.py": ("assets_cinema", "materials_cinema", "../cinematography"),
    }
    sources = [script, *(script.parent / f"{module}.py" for module in modules[script.name])]
    return {**{path.name: file_digest(path) for path in sources},
            **{f"asset_{i}": file_digest(path) for i, path in enumerate(assets)}}


class FrameCache:
    """Only resume completed frames from this exact render configuration."""

    def __init__(self, directory: Path, settings: dict, resume: bool):
        self.path = directory / "frame_cache.json"
        self.settings = settings
        self.files = {}
        if resume and self.path.exists():
            try:
                previous = json.loads(self.path.read_text(encoding="utf-8"))
                if (isinstance(previous, dict) and previous.get("settings") == settings
                        and isinstance(previous.get("files"), dict)):
                    self.files = previous["files"]
            except (OSError, ValueError):
                pass  # A broken checkpoint can be rebuilt from source.

    def reusable(self, path: Path, size: tuple[int, int]) -> bool:
        return (path.name in self.files and reusable_frame(path, size)
                and self.files[path.name] == file_digest(path))

    def record(self, path: Path, size: tuple[int, int]) -> None:
        if not reusable_frame(path, size):
            raise ValueError(f"Renderer did not produce a complete {size} frame: {path}")
        self.files[path.name] = file_digest(path)
        write_report(self.path, {"settings": self.settings, "files": self.files})

    def require_complete(self, size: tuple[int, int], frames=FRAME_IDS) -> None:
        invalid = [f for f in frames if not self.reusable(frame_path(self.path.parent, f), size)]
        if invalid:
            raise ValueError(f"Render changed or is incomplete. Check frames {invalid[:10]}")


def valid_mix(path: Path, report: dict) -> bool:
    """Check the actual PCM, before resampling or channel conversion can hide an error."""
    import numpy as np

    if (report["sample_rate_hz"] != 48000 or report["channels"] != 2
            or report["clipped_samples"] != 0 or report["duration_s"] != DURATION):
        return False
    expected_peak = report.get("wav_peak_dbfs", report.get("peak_dbfs"))
    with wave.open(str(path), "rb") as wav:
        count = FRAME_COUNT * 48000 // FPS
        if (wav.getnchannels(), wav.getframerate(), wav.getsampwidth(), wav.getnframes()) != (2, 48000, 2, count):
            return False
        pcm = np.frombuffer(wav.readframes(count), dtype="<i2")
    if pcm.size != count * 2:
        return False
    peaks = np.abs(pcm.astype(np.int32).reshape(-1, 2)).max(axis=0)
    if min(peaks) == 0:
        return False
    peak = 20 * math.log10(max(peaks) / 32767)
    return expected_peak is not None and abs(peak + 9) < 0.25 and abs(peak - expected_peak) < 0.01


def inspect_master(path: Path, size: tuple[int, int], min_mbps: float, ffprobe: str | Path,
                   *, frame_count: int = FRAME_COUNT) -> dict:
    """Check the actual video and audio streams, without inferring missing values."""
    probe = json.loads(subprocess.check_output([
        str(ffprobe), "-v", "error", "-show_streams", "-of", "json", str(path)
    ]))
    streams = probe["streams"]
    video, = [s for s in streams if s["codec_type"] == "video"]
    audio, = [s for s in streams if s["codec_type"] == "audio"]
    bitrate = int(video["bit_rate"])
    checks = {
        "dimensions": (video["width"], video["height"]) == size,
        "video format": video["codec_name"] == "h264" and video["pix_fmt"] == "yuv420p",
        "frame rate": Fraction(video["avg_frame_rate"]) == Fraction(video["r_frame_rate"]) == FPS,
        "frame count": int(video["nb_frames"]) == frame_count,
        "video duration": abs(float(video["duration"]) - frame_count / FPS) < 0.001,
        "video bitrate": bitrate >= min_mbps * 1_000_000,
        "audio format": audio["codec_name"] == "aac" and int(audio["channels"]) == 2,
        "audio sample rate": int(audio["sample_rate"]) == 48000,
        "audio duration": abs(float(audio["duration"]) - frame_count / FPS) < 1 / FPS,
    }
    failed = [key for key, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"{path}: failed master checks for {', '.join(failed)}")
    return {
        "mp4_path": str(path),
        "file_size_bytes": path.stat().st_size,
        "width": video["width"],
        "height": video["height"],
        "fps": video["r_frame_rate"],
        "nb_frames": int(video["nb_frames"]),
        "duration_s": float(video["duration"]),
        "video_codec": video["codec_name"],
        "pix_fmt": video["pix_fmt"],
        "video_bitrate_mbps": round(bitrate / 1_000_000, 3),
        "audio_codec": audio["codec_name"],
        "audio_sample_rate_hz": int(audio["sample_rate"]),
        "audio_channels": int(audio["channels"]),
    }


def encode_master(cmd: list[str], path: Path, size: tuple[int, int], min_mbps: float,
                  ffprobe: str | Path, *, frame_count: int = FRAME_COUNT) -> dict:
    """An interrupted or rejected encode must leave the last master intact."""
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        candidate = Path(temp) / path.name
        subprocess.run([*cmd, str(candidate)], check=True)
        stats = inspect_master(candidate, size, min_mbps, ffprobe, frame_count=frame_count)
        candidate.replace(path)
        stats["mp4_path"] = str(path)
        return stats


def encode_plates(folder: Path, path: Path, size: tuple[int, int], count: int,
                  *, partner: Path | None = None, ffprobe: str | Path = "ffprobe") -> dict:
    """Encode display-referred stills, optionally matching two rolls before chroma subsampling."""
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error"]
    sources = (folder,) if partner is None else (folder, partner)
    for source in sources:
        sequence = str(source / "frames").replace("%", "%%")
        cmd += ["-framerate", str(FPS), "-start_number", "1", "-i", str(Path(sequence) / "shot.%04d.png")]
    cmd += ["-i", str(folder / "Foley.wav")]
    grade = "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"
    if partner is None:
        cmd += ["-map", "0:v:0", "-map", "1:a:0", "-vf", grade]
    else:
        cmd += [
            "-filter_complex_threads", "4", "-filter_complex",
            "[0:v:0][1:v:0]hstack=inputs=2:shortest=1," + grade + "[v]",
            "-map", "[v]", "-map", "2:a:0", "-threads:v", "8",
        ]
    cmd += [
        "-t", str(count / FPS),
        "-c:v", "libx264", "-crf", "14", "-preset", "slow", "-tune", "grain",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
        "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-movflags", "+faststart",
    ]
    return encode_master(cmd, path, size, 0.0, ffprobe, frame_count=count)


def webp_durations(count: int) -> list[int]:
    """Round cumulative timestamps, keeping the 15 fps clock within 0.5 ms."""
    ticks = [round(i * 1000 / 15) for i in range(count + 1)]
    return [b - a for a, b in zip(ticks, ticks[1:])]


def export_webp(directory: Path, size: tuple[int, int], destination: Path, count: int,
                *, source=FRAME_IDS, max_bytes: int = 1_400_000) -> dict:
    """Resample the original PNGs once and publish only a verified, looping preview."""
    # Pillow is needed by the postprocessors, never by embedded Blender Python.
    from PIL import Image, ImageOps

    source = list(source)
    if count < 2 or count > len(source) or len(set(source)) != len(source) or any(f not in FRAME_IDS for f in source):
        raise ValueError("Expected at least two distinct source frames within the film")
    require_frames(directory, size)
    output_size = (640, 360)
    frames = []
    for i in range(count):
        number = source[round(i * (len(source) - 1) / (count - 1))]
        with Image.open(frame_path(directory, number)) as image:
            frames.append(ImageOps.pad(image.convert("RGB"), output_size,
                                       method=Image.Resampling.LANCZOS, color="#0d1117"))
    durations = webp_durations(count)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        candidate = Path(tmp) / destination.name
        for quality in (76, 68, 62, 56, 50, 44, 38, 32):
            frames[0].save(candidate, format="WEBP", save_all=True, append_images=frames[1:],
                           duration=durations, loop=0, quality=quality, method=6, minimize_size=True)
            length = candidate.stat().st_size
            if length <= max_bytes:
                break
        else:
            raise ValueError(f"{destination.name} exceeds {max_bytes} bytes at every quality")

        with Image.open(candidate) as image:
            if (image.format != "WEBP" or image.size != output_size
                    or image.n_frames != count or image.info.get("loop") != 0):
                raise ValueError(f"Unexpected preview format, frame count or loop: {destination.name}")
            for i, expected in enumerate(durations):
                image.seek(i)
                image.load()
                if image.info.get("duration") != expected:
                    raise ValueError(f"Incorrect preview timing at frame {i + 1}")
        candidate.replace(destination)
    return {
        "path": str(destination), "width": output_size[0], "height": output_size[1],
        "frames": count, "fps": 15, "duration_s": sum(durations) / 1000, "quality": quality,
        "size_bytes": length, "size_mb": round(length / 1048576, 3),
        "under_1_4mb_pass": length <= 1_400_000,
    }
