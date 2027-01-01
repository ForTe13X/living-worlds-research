# SPDX-License-Identifier: MIT
import importlib.util
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from showcases.showcase_gpu_lock import (
    DEFAULT_LOCK_PATH,
    acquire_rtx4090_lock,
    resolve_lock_path,
)
from showcases.tests import review

REPO_ROOT = Path(__file__).resolve().parents[2]
BRIDGE_ENV_PATH = REPO_ROOT / "research" / "houdini_22_bridge" / "env_and_lock.py"
KINEFX_ENV_PATH = REPO_ROOT / "research" / "locomotion_v5_lab" / "houdini_kinefx" / "env_and_lock.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _exited_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-B", "-c", "pass"])
    proc.wait(timeout=10)
    return proc.pid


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

    def test_killed_waiter_leaves_no_gap_and_only_its_empty_ticket_is_retired(self):
        prefix = f".{self.lock.name}-render-00000000000000000000-"
        dead = self.lock.with_name(prefix + f"{_exited_pid()}-g9c0d18j.wait")
        dead.touch()
        with self.assertRaises(TimeoutError), acquire_rtx4090_lock(self.lock, timeout=0):
            self.fail("Skipped the waiter's startup grace period")
        old = time.time() - 15
        os.utime(dead, (old, old))
        with acquire_rtx4090_lock(self.lock, timeout=0):
            self.assertFalse(dead.exists())
        live = self.lock.with_name(prefix + f"{os.getpid()}-ve19bnwo.wait")
        for path, body in ((live, b""), (dead, b"foreign")):
            path.write_bytes(body)
            os.utime(path, (old, old))
            with self.assertRaises(TimeoutError), acquire_rtx4090_lock(self.lock, timeout=0):
                self.fail("Skipped a live or unrelated waiter")
            self.assertEqual(path.read_bytes(), body)
            path.unlink()

    def test_a_pid_reader_cannot_block_the_next_render_batch(self):
        unlink = Path.unlink
        tries = []

        def busy(path, *args, **kwargs):
            if path.parent == self.lock:
                tries.append(path)
                if len(tries) < 3:
                    error = PermissionError("An observer is reading the PID")
                    error.winerror = 32
                    raise error
            return unlink(path, *args, **kwargs)

        with patch.object(Path, "unlink", busy), acquire_rtx4090_lock(self.lock, timeout=0):
            (marker,) = self.lock.iterdir()
        self.assertEqual(tries, [marker] * 3)
        with acquire_rtx4090_lock(self.lock, timeout=0):
            self.assertFalse(marker.exists())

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

    def test_dead_pid_marker_recovers_immediately_after_grace_period(self):
        dead_pid = _exited_pid()
        self.lock.mkdir()
        marker = self.lock / ("render-" + "a" * 32 + ".lock")
        marker.write_text(f"crashed-job\npid={dead_pid}\n", encoding="utf-8")

        # Brand-new lock (<3s) is not broken prematurely.
        with self.assertRaises(TimeoutError), acquire_rtx4090_lock(self.lock, stale_seconds=600, timeout=0):
            self.fail("Broke brand-new lock before grace window")
        self.assertTrue(marker.is_file())

        # Once past the 3s grace period, a dead PID recovers immediately without waiting 600s.
        past = time.time() - 5.0
        for path in (marker, self.lock):
            os.utime(path, (past, past))
        with acquire_rtx4090_lock(self.lock, stale_seconds=600, timeout=0.1) as acquired:
            self.assertEqual(acquired, self.lock)
            self.assertFalse(marker.exists())
        self.assertFalse(self.lock.exists())

    def test_live_pid_marker_is_not_broken_before_stale_expiry(self):
        self.lock.mkdir()
        marker = self.lock / ("render-" + "b" * 32 + ".lock")
        marker.write_text(f"active-job\npid={os.getpid()}\n", encoding="utf-8")
        past = time.time() - 10.0
        for path in (marker, self.lock):
            os.utime(path, (past, past))
        with self.assertRaises(TimeoutError), acquire_rtx4090_lock(self.lock, stale_seconds=600, timeout=0):
            self.fail("Stole a live-PID lock before stale expiry")
        self.assertTrue(marker.is_file())

    def test_default_lock_path_resists_post_import_temp_mutation(self):
        mutated_tmp = self.lock.parent / "mutated_tmp"
        mutated_tmp.mkdir()
        saved_tempdir = tempfile.tempdir
        try:
            with patch.dict(os.environ, {"TEMP": str(mutated_tmp), "TMP": str(mutated_tmp)}, clear=False):
                os.environ.pop("RTX4090_GPU_LOCK", None)
                tempfile.tempdir = None
                self.assertEqual(resolve_lock_path(), DEFAULT_LOCK_PATH)
                self.assertNotEqual(resolve_lock_path().parent, mutated_tmp)
            explicit = self.lock.parent / "explicit.lock"
            with patch.dict(os.environ, {"RTX4090_GPU_LOCK": str(explicit)}, clear=False):
                self.assertEqual(resolve_lock_path(), explicit)
            self.assertEqual(resolve_lock_path(self.lock), self.lock)
        finally:
            tempfile.tempdir = saved_tempdir

    def test_build_off_c_env_preserves_gpu_lock_and_forwards_timeout(self):
        isolated = self.lock.parent / "isolated_root"
        explicit_lock = self.lock.parent / "shared_rtx.lock"
        for tag, path in (("bridge", BRIDGE_ENV_PATH), ("kinefx", KINEFX_ENV_PATH)):
            with self.subTest(module=tag):
                mod = _load_module(f"_test_env_and_lock_{tag}", path)

                # Unset RTX4090_GPU_LOCK: anchored before TEMP/TMP override (never under isolated/tmp).
                env_default = mod.build_off_c_env(temp_root=isolated, base_env={})
                self.assertEqual(Path(env_default["TEMP"]), isolated / "tmp")
                self.assertEqual(Path(env_default["TMP"]), isolated / "tmp")
                self.assertEqual(Path(env_default["RTX4090_GPU_LOCK"]), DEFAULT_LOCK_PATH)
                self.assertNotEqual(Path(env_default["RTX4090_GPU_LOCK"]).parent, isolated / "tmp")
                self.assertEqual(env_default["PYTHONDONTWRITEBYTECODE"], "1")

                # Explicit RTX4090_GPU_LOCK in base_env is preserved intact across TEMP/TMP override.
                env_explicit = mod.build_off_c_env(
                    temp_root=isolated,
                    base_env={"RTX4090_GPU_LOCK": str(explicit_lock)},
                )
                self.assertEqual(Path(env_explicit["RTX4090_GPU_LOCK"]), explicit_lock)
                self.assertEqual(env_explicit["PYTHONDONTWRITEBYTECODE"], "1")

                # timeout parameter forwards cleanly to acquire_rtx4090_lock.
                busy_lock = self.lock.parent / f"busy_{tag}.lock"
                with (
                    acquire_rtx4090_lock(busy_lock),
                    self.assertRaises(TimeoutError),
                    mod.acquire_rtx4090_lock(busy_lock, timeout=0),
                ):
                    self.fail("Wrapper failed to forward timeout")
