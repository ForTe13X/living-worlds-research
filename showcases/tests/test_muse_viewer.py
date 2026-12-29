# SPDX-License-Identifier: MIT
"""The downloadable GLBs and embedded models must agree byte for byte."""

import base64
import gzip
import hashlib
import random
import re
import tempfile
import unittest
from pathlib import Path

from showcases import muse_viewer


class OfflineModels(unittest.TestCase):
    def test_streamed_models_recover_the_original_bytes_and_publish_together(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            page = root / "On-Set.html"
            shell = "<body>@@MODELS@@</body>"
            models = {"Reader": root / "a.glb", "Billet": root / "b.glb"}
            models["Reader"].write_bytes(random.Random(42).randbytes(600_003))
            models["Billet"].write_bytes(b"small")
            receipts = muse_viewer.embed(shell, page, models)
            saved = page.read_text(encoding="utf8")
            for name, file in models.items():
                payload = file.read_bytes()
                self.assertEqual(receipts[name], hashlib.sha256(payload).hexdigest())
                tag = f'<template id="{name}" data-size="{len(payload)}">'
                body = saved.split(tag)[1].split("</template>")[0]
                chunks = re.findall('<script type="application/octet-stream">([^<]+)</script>', body)
                compressed = b"".join(base64.b64decode(data, validate=True) for data in chunks)
                self.assertEqual(gzip.decompress(compressed), payload)
            with self.assertRaises(FileNotFoundError):
                muse_viewer.embed(shell, page, {"First": models["Billet"], "Missing": root / "missing"})
            self.assertEqual(page.read_text(encoding="utf8"), saved)
