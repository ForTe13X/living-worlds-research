# SPDX-License-Identifier: MIT
"""Build one offline WebGL fitting room from the composed USD export.

Install the three and esbuild packages in a scratch folder. The generated
document contains its interpreter, notices and a compressed GLB. No server,
cookies or remote fonts are needed when opening it from disk.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import os
import struct
import subprocess
import tempfile
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUNDLE = """
const folder=process.argv[1];
const pkg=require('node:path');
const esbuild=require(pkg.join(folder,'esbuild'));
const out=esbuild.buildSync({entryPoints:[process.argv[2]],nodePaths:[folder],bundle:true,
 format:'iife',platform:'browser',target:'es2022',write:false,minify:true,legalComments:'inline'});
process.stdout.write(out.outputFiles[0].contents);
"""


def bundle_script(modules, name):
    """Embed the renderer, including the Three.js license, for file URLs."""
    bundle = subprocess.run(
        ["node", "-e", BUNDLE, str(modules), str(HERE / name)],
        check=True,
        stdout=subprocess.PIPE,
    ).stdout.decode("utf8")
    notice = (modules / "three" / "LICENSE").read_text(encoding="utf8")
    return ("/*! Three.js\n" + notice + "*/\n" + bundle).replace("</script", "<\\/script")


def _deflate(block, history):
    # Align the next block to a byte boundary without ending the stream.
    encoder = zlib.compressobj(4, wbits=-15, zdict=history)
    return encoder.compress(block) + encoder.flush(zlib.Z_SYNC_FLUSH)


def _gzip(raw, signature):
    """One gzip member, bounded look-ahead, original order even on uneven meshes."""
    # Browsers expect a single member. Keep its header, final empty deflate
    # block and CRC outside the workers. Each worker gets the same 32 KiB
    # sliding window a sequential deflater would see at its starting offset.
    yield gzip.compress(b"", mtime=0)[:10]
    history, crc = b"", 0
    pending = deque()
    workers = min(os.cpu_count() or 1, 6)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while block := raw.read(1 << 19):
            pending.append(pool.submit(_deflate, block, history))
            signature.update(block)
            crc = zlib.crc32(block, crc)
            history = block[-32768:]
            if len(pending) >= workers + 1:
                yield pending.popleft().result()
        for job in pending:
            yield job.result()
    yield zlib.compressobj(wbits=-15).flush() + struct.pack("<II", crc, raw.tell() & 0xFFFFFFFF)


def write_model(output, key, source):
    """Encode a GLB incrementally and seal the bytes used to build the page."""
    signature = hashlib.sha256()
    with source.open("rb") as raw:
        length = source.stat().st_size
        output.write(f'<template id="{key}" data-size="{length}">')
        for compressed in _gzip(raw, signature):
            output.write('<script type="application/octet-stream">')
            output.write(base64.b64encode(compressed).decode("ascii"))
            output.write("</script>")
        if raw.tell() != length:
            raise ValueError(f"Model size changed during export: {source}")
        output.write("</template>")
    return signature.hexdigest()


def walk_file(files, style):
    """Older editions use Stage for the principal GLBs too."""
    name = style + ".glb"
    return "Stage/" + name if "Stage/" + name in files else name


def embed(page, output, models):
    """Finish the HTML in a sibling temporary file before making it visible."""
    head, tail = page.split("@@MODELS@@")
    if any(output.resolve() == model.resolve() for model in models.values()):
        raise ValueError("Write the page outside the model files")
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        temporary = Path(scratch) / "viewer.html"
        with temporary.open("w", encoding="utf8", newline="\n") as stream:
            stream.write(head)
            digests = {key: write_model(stream, key, path) for key, path in models.items()}
            stream.write(tail)
        temporary.replace(output)
    return digests


def build(source, output, modules, study=None, *, lenses=None):
    modules = modules.resolve()
    if not source.is_file() or source.stat().st_size < 24:
        raise ValueError("Expected the viewer GLB with both hair sets")
    with source.open("rb") as stream:
        header = stream.read(20)
        if header[:4] != b"glTF" or header[16:] != b"JSON":
            raise ValueError("Invalid GLB header")
        meta = json.loads(stream.read(int.from_bytes(header[12:16], "little")))
        if not any(n.get("extras", {}).get("alternative") for n in meta["nodes"]):
            raise ValueError("Missing the loose hair variant")
    script = bundle_script(modules, "muse_viewer.mjs")
    shell = (HERE / "muse_viewer.html.in").read_text(encoding="utf8")
    if lenses is not None:
        encoded = json.dumps(lenses, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
        shell = shell.replace(
            "<!-- TURNS -->", f'<script type="application/json" id="turns">{encoded}</script>'
        )
        shell = shell.replace("Atelier &nbsp;/&nbsp; 01", "Sculpture &nbsp;/&nbsp; 8K")
        shell = shell.replace("Rebel Muse · Fitting room", "Rebel Muse · Sculpture")
        shell = shell.replace("Fitting the costume…", "Loading the full sculpt and 8K skin…")
    if study is not None:
        png = study.read_bytes()
        if png[:24] != bytes.fromhex("89504e470d0a1a0a0000000d494844520000040000000600"):
            raise ValueError("The comparison needs the 1024 by 1536 second figure study")
        data = base64.b64encode(png).decode("ascii")
        # Kept separate from the GLB. The study is never sampled by a shader.
        image = f'<img id="study" alt="The painted figure study" src="data:image/png;base64,{data}">'
        shell = shell.replace("<!-- STUDY -->", image)
    sliders = []
    for key, label in [
        ("smile", "Smile"),
        ("blink", "Blink"),
        ("gaze", "Gaze"),
        ("tilt", "Eye line"),
        ("brow", "Brows"),
        ("air", "Breeze"),
    ]:
        low = -100 if key in ("gaze", "tilt", "air") else 0
        sliders.append(
            f'<div><div class="value"><label for="{key}">{label}</label>'
            f'<output id="{key}-v" for="{key}">0</output></div>'
            f'<input type="range" min="{low}" max="100" step="1" value="0" id="{key}"></div>'
        )
    page = shell.replace("<!-- SLIDERS -->", "".join(sliders)).replace("@@SCRIPT@@", script)
    embed(page, output, {"model": source})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--modules", type=Path, required=True)
    parser.add_argument("--study", type=Path, help="View the second painted study beside the character")
    args = parser.parse_args()
    path = build(args.model, args.output, args.modules, args.study)
    print(f"{path}  {path.stat().st_size / 1.0e6:.1f} MB")


if __name__ == "__main__":
    main()
