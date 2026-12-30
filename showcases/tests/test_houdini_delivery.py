# SPDX-License-Identifier: MIT
"""The public package must be complete, portable and independent of the shoot."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from showcases.tests import BRIDGE

# isort: split
import render_atelier
from atelier import delivery, take


class Delivery(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.source = self.root / "take"
        self.source.mkdir()
        self.out = self.root / "Le signet"
        for name in ("Le-Signet.mp4", "Stage.hiplc", "Theatre.usdc"):
            (self.source / name).write_bytes(name.encode())
        self.info = {
            "study": "signet",
            "stem": "Le-Signet",
            "width": 888,
            "height": 480,
            "count": 72,
            "scene": "Stage.hiplc",
            "movie": {"mp4_path": "Le-Signet.mp4"},
            "files": take.sealed(self.source),
        }
        self.receipt = self.source / "manifest.json"
        take.write(self.receipt, self.info)

    def test_editorial_failure_publishes_nothing_and_success_never_shares_source_bytes(self):
        # Focus on the handoff. The master tests already encode and decode a film.
        args = render_atelier.arguments(["--out-dir", str(self.out), "deliver", "--take", str(self.source)])
        self.assertEqual(Path(render_atelier.__file__).parent, BRIDGE)
        (self.source / "private.log").write_bytes(b"not part of the film")

        def rehearsal(folder, archive):
            self.assertEqual(folder.parent, archive.parent)
            self.assertEqual((archive / "manifest.json").read_bytes(), self.receipt.read_bytes())
            self.assertFalse(self.out.exists())
            (folder / "On-Set.html").write_bytes(b"proof")

        with (
            patch("showcases.showcase_media.inspect_master"),
            patch("showcases.houdini_master.master") as master,
            patch("atelier.delivery.print"),
        ):
            master.side_effect = ValueError("interrupted")
            with self.assertRaisesRegex(ValueError, "interrupted"):
                delivery.release(args.take, args.out_dir, rehearsal)
            self.assertEqual(list(self.root.iterdir()), [self.source])
            master.side_effect = lambda src, out: out.mkdir()
            delivery.release(args.take, args.out_dir, rehearsal)
            with self.assertRaisesRegex(ValueError, "new film"):
                delivery.release(args.take, args.out_dir)
        self.assertTrue((self.out / "Rehearsal/On-Set.html").is_file())
        self.assertTrue((self.out / "Edit").is_dir())
        package = self.out / "Houdini"
        self.assertFalse((package / "private.log").exists())
        movie = self.out / "Le-Signet.mp4"
        original = movie.read_bytes()
        movie.write_bytes(b"changed")
        self.assertEqual((package / movie.name).read_bytes(), original)
        (package / movie.name).write_bytes(b"changed")
        self.assertEqual((self.source / movie.name).read_bytes(), original)

    def test_conform_resolves_from_the_final_directory_and_checks_the_stage(self):
        cut = self.root / "cut"
        cut.mkdir()
        stage = self.source / "Theatre.usdc"
        for name in ("La-Dame-de-Coeur.mp4", "Conform.hiplc"):
            (cut / name).write_bytes(name.encode())
        shot = {
            "directory": "../../take",
            "study": "signet",
            "manifest_sha256": take.digest(self.receipt),
        }
        take.write(cut / "Cuts.json", {"shots": [shot]})
        take.write(
            cut / "manifest.json",
            {
                "study": "dame",
                "stem": "La-Dame-de-Coeur",
                "count": 432,
                "scene": "Conform.hiplc",
                "movie": {"mp4_path": "La-Dame-de-Coeur.mp4"},
                "files": take.sealed(cut),
            },
        )
        delivery.archive(cut, self.root / "staging/film/Houdini", self.out)
        stage.write_bytes(b"replacement")
        with self.assertRaisesRegex(ValueError, "Changed stage"):
            delivery.archive(cut, self.root / "staging/retry/Houdini", self.out)

    def test_changed_or_outside_files_fail_before_a_worker_runs(self):
        (self.source / "Theatre.usdc").write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "Theatre.usdc"):
            delivery.release(self.source, self.out)
        self.info["files"]["../loose.usdc"] = "0" * 64
        take.write(self.receipt, self.info)
        with self.assertRaisesRegex(ValueError, "Invalid film entry"):
            delivery.release(self.source, self.out)
        self.assertFalse(self.out.exists())
