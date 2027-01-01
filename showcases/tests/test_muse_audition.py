# SPDX-License-Identifier: MIT
"""Check the edition and partial refit without starting Houdini or WebGL."""

import json
import tempfile
import unittest
from pathlib import Path

import showcases.tests  # noqa: F401

# isort: split
from atelier import role_sheet


class Audition(unittest.TestCase):
    def test_cards_decode_to_the_selected_models_with_local_names_only(self):
        import base64
        import gzip
        import hashlib
        import re
        from unittest.mock import patch

        from showcases import casting_room

        name = "Alix </script> @@SCRIPT@@"
        actors = [role_sheet.role({"role_id": key, "identity": {"full_name": name}}) for key in ("B", "A")]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "Players").mkdir()
            models = [b"glTF" + bytes(range(256)) * 3072, b"glTF" + b"\x00" * 31]
            for r, raw in zip(actors, models, strict=True):
                (folder / "Players" / f"Actor-{r.key}.glb").write_bytes(raw)
            with (
                patch.object(casting_room.muse_viewer, "bundle_script", return_value="/* Three.js */"),
                patch.object(casting_room, "PAGE_BYTES", 40),
            ):
                page = folder / casting_room.build(folder, actors, folder)
            text = page.read_text(encoding="utf8")
            data = json.loads(text.split('id="players">', 1)[1].split("</script>", 1)[0])
            self.assertEqual([r["key"] for r in data], ["B", "A"])
            for i, (row, raw) in enumerate(zip(data, models, strict=True), 1):
                self.assertEqual(row["name"], name)
                self.assertEqual(row["size"], len(raw))
                self.assertEqual(row["sha256"], hashlib.sha256(raw).hexdigest())
                self.assertGreater(row["pages"], 1)
                card = "".join(
                    (folder / "Cards" / str(i) / f"{j}.js").read_text(encoding="ascii")
                    for j in range(1, row["pages"] + 1)
                )
                parts = [base64.b64decode(s, validate=True) for s in re.findall(r'"([^"]+)"', card)]
                self.assertEqual(gzip.decompress(b"".join(parts)), raw)

    def test_refitting_boundary_keeps_the_sculpt_independent_of_camera_and_enamel(self):
        from atelier import role_reuse

        with tempfile.TemporaryDirectory() as tmp:
            here = Path(tmp)
            (here / "role_form.py").write_bytes(b"jaw")
            layer, model = role_reuse.recipes(here)
            (here / "relais_motion.py").write_bytes(b"camera")
            self.assertEqual(role_reuse.recipes(here), (layer, model))
            (here / "role_mouth.py").write_bytes(b"enamel")
            updated, tinted = role_reuse.recipes(here)
            self.assertEqual(updated, layer)
            self.assertNotEqual(tinted, model)
            (here / "survey.csv").write_bytes(b"cheek")
            recut, exported = role_reuse.recipes(here)
            self.assertNotEqual(recut, layer)
            self.assertNotEqual(exported, tinted)

    def test_refit_reuses_only_matching_models_and_checks_the_copy(self):
        from unittest.mock import patch

        from atelier import role_reuse, take

        actor = role_sheet.role({"role_id": "King"})
        with tempfile.TemporaryDirectory() as tmp, patch("builtins.print"):
            root = Path(tmp).resolve()
            src = root / "Company"
            out = root / "Second"
            folder = src / "Players"
            folder.mkdir(parents=True)
            (folder / "Actor-King.usdc").write_bytes(b"Layer")
            (folder / "Actor-King.glb").write_bytes(b"Model")
            stamp = role_reuse.fitting(actor)
            glb = {"file": "Actor-King.glb", "joints": 104, "detail": "Stage", "skin_size": 2048}
            record = {
                "study": "cast",
                "recipe_sha256": "recipe",
                "exchange_sha256": "paint",
                "component_sha256": "body",
                "houdini": "22.0",
                "players": {"King": {"fit_sha256": stamp, "glb": glb}},
                "files": take.sealed(src),
            }
            take.write(src / "manifest.json", record)
            self.assertFalse(role_reuse.previous(src, out, "body", "changed", "22.0"))
            prev = role_reuse.previous(src, out, "body", "recipe", "22.0")

            def attempt(name, key=stamp, level="Stage", exchange="paint"):
                info = {"fit_sha256": key}
                role_reuse.restore(prev, src, out / name, actor, level, 2048, info, exchange=exchange)
                return info

            self.assertNotIn("reused", attempt("New", "other"))
            self.assertEqual(attempt("Higher", level="Hero")["reused"], ["layer"])
            self.assertFalse((out / "Higher" / "Players" / "Actor-King.glb").exists())
            self.assertEqual(attempt("Retint", exchange="new enamel")["reused"], ["layer"])
            self.assertEqual(attempt("Same")["glb"], glb)
            (folder / "Actor-King.glb").write_bytes(b"Different")
            self.assertEqual((out / "Same" / "Players" / "Actor-King.glb").read_bytes(), b"Model")
            with self.assertRaisesRegex(ValueError, "changed"):
                attempt("Broken")
