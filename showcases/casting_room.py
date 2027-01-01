# SPDX-License-Identifier: MIT
"""A local, demand-loaded WebGL audition for a company of arbitrary size."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from pathlib import Path

if __package__:
    from . import muse_viewer
else:
    import muse_viewer

HERE = Path(__file__).resolve().parent


# One model may contain an 8K atlas and several hundred megabytes of
# geometry. A local script has to fit in the browser's source-text limit.
# Keep only a small part of the member in JS strings at any one time.
PAGE_BYTES = 20 << 20


def card(target, model):
    """One gzip stream across several sidecar pages, usable on file URLs."""
    signature = hashlib.sha256()
    pages = 0
    target.mkdir()
    with model.open("rb") as source:
        size = model.stat().st_size
        blocks = iter(muse_viewer._gzip(source, signature))
        block = next(blocks, None)
        while block is not None:
            pages += 1
            with (target / f"{pages}.js").open("x", encoding="ascii", newline="\n") as out:
                out.write("document.currentScript.blocks=[\n")
                written = 0
                while block is not None and written < PAGE_BYTES:
                    data = base64.b64encode(block).decode("ascii")
                    out.write('"' + data + '",\n')
                    written += len(data) + 4
                    block = next(blocks, None)
                out.write("];\n")
        if source.tell() != size:
            raise ValueError(f"Model changed while writing {model.name}")
    return size, signature.hexdigest(), pages


def build(folder, players, modules):
    desk = folder / "Cards"
    desk.mkdir()
    items = []
    for index, r in enumerate(players, 1):
        path = folder / "Players" / f"Actor-{r.key}.glb"
        size, digest, pages = card(desk / str(index), path)
        items.append(
            {
                "key": r.key,
                "name": r.name,
                "age": r.age,
                "height": r.height_cm,
                "vest": r.vest or (0.057, 0.033, 0.021),
                "shirt": r.shirt or (0.818, 0.616, 0.404),
                "hair": r.hair,
                "glasses": r.glasses,
                "hat": r.hat,
                "size": size,
                "pages": pages,
                "sha256": digest,
            }
        )
    return write_page(folder, items, modules)


def links(company, slot, player):
    prefix = company["url"].removesuffix("Casting.html")
    return {
        **player,
        "index": f"{prefix}Cards/{slot}/",
        "download": f"{prefix}Players/Actor-{player['key']}.glb",
    }


def combine(companies):
    """Share sealed model pages across rosters. Keep the lead's shot links stable."""
    items = []
    keys = set()
    for company in companies:
        high = company.get("hero")
        heroes = {row["key"]: links(high, i, row) for i, row in enumerate(high["cards"], 1)} if high else {}
        for slot, player in enumerate(company["cards"], 1):
            stem = key = player["key"]
            n = 1
            while key in keys:
                n += 1
                key = f"{stem}-{n}"
            keys.add(key)
            item = links(company, slot, player)
            item["key"] = key
            if stem in heroes:
                item["hero"] = heroes[stem]
            items.append(item)
    return items


def write_page(folder, items, modules, *, theatre=None, garden=None, passage=None):
    template = (HERE / "casting_room.html.in").read_text(encoding="utf8")
    script = muse_viewer.bundle_script(Path(modules).resolve(), "casting_room.mjs")

    def payload(data):
        return json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")

    fields = {
        "SCRIPT": script,
        "PLAYERS": payload(items),
        "THEATRE": payload(theatre),
        "GARDEN": payload(garden),
        "PASSAGE": payload(passage),
    }
    page = re.sub(r"@@([A-Z]+)@@", lambda match: fields[match[1]], template)
    path = folder / "Casting.html"
    path.write_text(page, encoding="utf8")
    return path.name
