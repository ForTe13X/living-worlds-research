# SPDX-License-Identifier: MIT
"""Export a completed Houdini print for editing, directly from RGB and PCM.

No spatial resizing, browser encode or frame-rate conversion. The YUV
matrix is Rec.709, with the original display-referred sRGB transfer tag.
The 4444 XQ master preserves fine colour detail but is still compressed.
Keep the original PNGs and EXRs for exact reproduction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import tempfile
import wave
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image

if __package__:
    from . import muse_cut
    from .showcase_media import FPS, file_digest
else:
    import muse_cut
    from showcase_media import FPS, file_digest

PRINTS = {
    "crosswind": ("Crosswind", 144),
    "courtyard": ("Basalt-Steps", 144),
    "poste": ("Poste-Restante", 216),
    "passante": ("La-Passante", 144),
    "signet": ("Le-Signet", 72),
    "miroir": ("Le-Miroir", 120),
    "doublure": ("La-Doublure", 360),
    "smile": ("Le-Sourire", 96),
    "bleue": ("Heure-Bleue", 144),
    "relais": ("Le-Relais", 144),
    "verriere": ("La-Verriere", 144),
    "papillon": ("Le-Papillon", 144),
    "secret": ("Le-Secret", 144),
}
CUTS = {
    "dame": ("La-Dame-de-Coeur", 432),
    "reprise": ("La-Dame-de-Coeur", 552),
    **{film.study: (film.stem, film.count) for film in (muse_cut.TOUR, muse_cut.FIL)},
}
AUDIO = "Foley.wav"
RATE = 48000


def frame_paths(frame_count):
    return tuple(f"frames/shot.{i:04d}.png" for i in range(1, frame_count + 1))


def load_take(take):
    manifest = take / "manifest.json"
    data = json.loads(manifest.read_text(encoding="utf8"))
    stem = data["stem"]
    count = data["count"]
    if (PRINTS | CUTS).get(data["study"]) != (stem, count):
        raise ValueError("Expected a complete studio film at its original length")
    pcm_frames = count * RATE // FPS
    for name in (AUDIO, *frame_paths(count)):
        source = take / name
        if not source.resolve().is_relative_to(take.resolve()):
            raise ValueError(f"Outside take: {name}")
        if not source.is_file() or file_digest(source) != data["files"].get(name):
            raise ValueError(f"Missing or changed print input: {name}")
    with wave.open(str(take / AUDIO), "rb") as wav:
        if (wav.getnframes(), wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (
            pcm_frames,
            2,
            2,
            RATE,
        ):
            raise ValueError("Expected a full-length stereo track of 48 kHz signed 16-bit PCM")
        pcm = wav.readframes(pcm_frames)
    if len(pcm) != 4 * pcm_frames:
        raise ValueError("Truncated Foley")
    return data, pcm


def encode(take, product, ffmpeg):
    # Ask the encoder to consume the complete sequence. Any extra frame
    # fails the explicit duration check instead of being silently trimmed.
    source = str(take / "frames").replace("%", "%%") + "/shot.%04d.png"
    subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-n",
            "-framerate",
            str(FPS),
            "-start_number",
            "1",
            "-i",
            source,
            "-i",
            str(take / AUDIO),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-vf",
            (
                "scale=out_color_matrix=bt709:out_range=tv,format=yuv444p10le,"
                "setparams=range=limited:colorspace=bt709:color_primaries=bt709:color_trc=iec61966-2-1"
            ),
            "-c:v",
            "prores_ks",
            "-profile:v",
            "5",
            "-alpha_bits",
            "0",
            "-threads:v",
            "6",
            "-colorspace",
            "bt709",
            "-color_range",
            "tv",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "iec61966-2-1",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart+write_colr",
            str(product),
        ],
        check=True,
    )


def streams(product, size, ffprobe, frame_count=144):
    raw = subprocess.check_output(
        [ffprobe, "-v", "error", "-print_format", "json", "-show_streams", str(product)]
    )
    tracks = json.loads(raw)["streams"]
    if [s["codec_type"] for s in tracks] != ["video", "audio"]:
        raise ValueError(f"Unexpected QuickTime tracks in {product}")
    video, audio = tracks
    expected = {
        "codec_name": "prores",
        "codec_tag_string": "ap4x",
        "width": size[0],
        "height": size[1],
        "color_range": "tv",
        "color_primaries": "bt709",
        "color_space": "bt709",
        "color_transfer": "iec61966-2-1",
    }
    if any(video.get(k) != x for k, x in expected.items()) or video["pix_fmt"] not in (
        "yuv444p12le",
        "yuv444p10le",
    ):
        raise ValueError("Expected a 4:4:4 XQ print at the original resolution and colour settings")
    if (
        Fraction(video["avg_frame_rate"]) != FPS
        or int(video["nb_frames"]) != frame_count
        or (audio["codec_name"], int(audio["sample_rate"]), audio["channels"]) != ("pcm_s16le", RATE, 2)
    ):
        raise ValueError("Master timing or audio format differs from the print")
    for track in tracks:
        if int(track["start_pts"]) != 0 or int(track["duration_ts"]) * Fraction(
            track["time_base"]
        ) != Fraction(frame_count, FPS):
            raise ValueError("The two tracks must start at zero and cover all frames")
    return expected


def readout(take, product, pcm, size, ffmpeg, frame_count):
    args = [ffmpeg, "-nostdin", "-xerror", "-v", "error", "-threads:v", "6", "-i", str(product)]
    samples = subprocess.check_output([*args, "-map", "0:a:0", "-f", "s16le", "-"])
    if samples != pcm:
        raise ValueError("The original PCM sample sequence changed")

    # Verify the decoded movie against every corresponding RGB frame.
    converter = "scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=spline+accurate_rnd+full_chroma_int,format=rgb24"
    cmd = [*args, "-map", "0:v:0", "-vf", converter, "-fps_mode", "passthrough", "-f", "rawvideo", "-"]
    w, h = size
    errors = []
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as reader:
        try:
            for name in frame_paths(frame_count):
                with Image.open(take / name) as image:
                    if image.size != size:
                        raise ValueError(f"Frame dimensions changed in {name}")
                    rgb = np.asarray(image.convert("RGB"))
                decoded = np.frombuffer(reader.stdout.read(w * h * 3), np.uint8)
                if decoded.size != rgb.size:
                    raise ValueError(f"Short video at {name}")
                delta = decoded.astype(np.float32).reshape(rgb.shape) - rgb
                errors.append(float(np.sqrt(np.mean(delta * delta, dtype=np.float64))))
            if reader.stdout.read(1) or reader.wait():
                raise ValueError("Extra frames or error decoding the editing master")
        finally:
            if reader.poll() is None:
                reader.kill()
    # A shifted frame or an incorrect video range would otherwise be easy
    # to miss in a short clip. Report each pair for further inspection.
    if not math.isfinite(sum(errors)) or max(errors) > 3.0:
        raise ValueError(f"Decoded RGB error above 3/255 RMS in {product}")
    return {
        "pcm_sha256": hashlib.sha256(samples).hexdigest(),
        "pcm_frames": len(samples) // 4,
        "frame_rgb_rmse_255": errors,
        "rgb_rmse_255": float(np.sqrt(np.mean(np.square(errors)))),
    }


def master(take, destination, ffmpeg="ffmpeg", ffprobe="ffprobe"):
    take = take.resolve(strict=True)
    destination = destination.resolve()
    if destination.is_relative_to(take) or destination.exists():
        raise ValueError("Choose a new folder outside the sealed take")
    digest = file_digest(take / "manifest.json")
    data, pcm = load_take(take)
    destination.parent.mkdir(parents=True, exist_ok=True)
    size = data["width"], data["height"]
    name = data["stem"] + ".mov"
    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        work = Path(folder) / "Edit"
        work.mkdir()
        movie = work / name
        encode(take, movie, ffmpeg)
        fields = streams(movie, size, ffprobe, frame_count=data["count"])
        report = readout(take, movie, pcm, size, ffmpeg, data["count"])
        # The take may be shared with a rendering process. Revalidate its
        # source bytes before associating the MOV with a specific manifest.
        load_take(take)
        if digest != file_digest(take / "manifest.json"):
            raise ValueError("Take changed during export")
        record = dict(
            source_manifest_sha256=digest,
            source_stem=data["stem"],
            files={name: file_digest(movie)},
            fps=FPS,
            count=data["count"],
            video=fields,
            **report,
        )
        (work / "Delivery.json").write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
        work.rename(destination)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("take", type=Path, help="Sealed Houdini take with manifest and finished PNGs")
    parser.add_argument("output", type=Path, help="New delivery directory beside the take")
    args = parser.parse_args()
    report = master(args.take, args.output)
    print(f"{report['source_stem']}  {report['count']} frames   RGB RMS {report['rgb_rmse_255']:.3f}/255")


if __name__ == "__main__":
    main()
