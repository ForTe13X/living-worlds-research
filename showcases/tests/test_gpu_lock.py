# SPDX-License-Identifier: MIT
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from showcases.showcase_gpu_lock import acquire_rtx4090_lock
from showcases.tests import review


class RenderLockTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.lock = Path(temp.name) / "gpu.lock"

    def test_exception_releases_and_configuration_is_live(self):
        with (
            patch.dict(os.environ, RTX4090_GPU_LOCK=str(self.lock)),
            self.assertRaisesRegex(RuntimeError, "cancelled"),
            acquire_rtx4090_lock() as path,
        ):
            self.assertEqual(path, self.lock)
            self.assertTrue(path.is_dir())
            raise RuntimeError("cancelled")
        self.assertFalse(self.lock.exists())

    @review
    def test_heartbeat_keeps_long_job_exclusive(self):
        with acquire_rtx4090_lock(self.lock, stale_seconds=0.4):
            first = self.lock.stat().st_mtime_ns
            time.sleep(0.6)
            self.assertGreater(self.lock.stat().st_mtime_ns, first)
            with (
                self.assertRaises(TimeoutError),
                acquire_rtx4090_lock(self.lock, stale_seconds=0.4, timeout=0.02),
            ):
                self.fail("Overlapping GPU leases")
        self.assertFalse(self.lock.exists())

    def test_pending_job_keeps_its_turn_and_timeout_drops_the_new_ticket(self):
        # An old waiter may still be asleep just after another job released.
        older = self.lock.with_name(f".{self.lock.name}-render-00000000000000000000-first.wait")
        older.touch()
        with self.assertRaises(TimeoutError), acquire_rtx4090_lock(self.lock, timeout=0):
            self.fail("Skipped a waiting job")
        self.assertEqual(list(older.parent.iterdir()), [older])
        os.utime(older, (1, 1))
        with acquire_rtx4090_lock(self.lock, timeout=0):
            self.assertTrue(older.is_file())

    def test_an_old_job_cannot_release_its_replacement(self):
        with acquire_rtx4090_lock(self.lock):
            self.lock.rename(self.lock.with_name("previous"))
            self.lock.mkdir()
            new = self.lock / "replacement"
            new.touch()
        self.assertTrue(new.is_file())

    def test_stale_marker_recovery_never_deletes_foreign_files(self):
        self.lock.mkdir()
        old = self.lock / ("render-" + "0" * 32 + ".lock")
        old.touch()
        for path in (old, self.lock):
            os.utime(path, (1, 1))
        with acquire_rtx4090_lock(self.lock, timeout=0.1):
            self.assertFalse(old.exists())
        self.lock.mkdir()
        other = self.lock / "owner.txt"
        other.write_text("other job")
        for path in (other, self.lock):
            os.utime(path, (1, 1))
        with self.assertRaises(TimeoutError), acquire_rtx4090_lock(self.lock, timeout=0):
            self.fail("Stole a foreign lock")
        self.assertEqual(other.read_text(), "other job")
