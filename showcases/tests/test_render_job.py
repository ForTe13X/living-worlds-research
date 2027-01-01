# SPDX-License-Identifier: MIT
"""Exercise a throwaway process tree, without opening Houdini or the GPU."""

import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

BRIDGE = Path(__file__).resolve().parents[2] / "research" / "houdini_22_bridge"

# The intermediate child waits on the grandchild, just like the renderer.
CHILD = """
import subprocess, sys, os
from pathlib import Path
child=subprocess.Popen([sys.executable, '-c', 'import time;time.sleep(24)'])
ready=Path(sys.argv[1])
staging=ready.with_suffix('.tmp')
staging.write_text(f'{os.getpid()} {child.pid}',encoding='ascii')
staging.rename(ready)
child.wait()
"""
OWNER = """
from render_job import own_render_tree
import subprocess,sys
own_render_tree()
own_render_tree()
worker=subprocess.Popen([sys.executable,'-c',sys.argv[2],sys.argv[1]])
worker.wait()
"""


class ShortProof(unittest.TestCase):
    def test_covered_set_rejects_holes_inside_the_image_but_allows_filtered_edges(self):
        from atelier import solaris
        from PIL import Image

        frame = Image.new("RGBA", (16, 8), (24, 56, 80, 255))
        frame.putpixel((15, 4), (0, 0, 0, 12))
        solaris.check_gate(frame, "exposure")
        frame.putpixel((10, 6), (255, 255, 255, 0))
        with self.assertRaisesRegex(ValueError, r"background in exposure at \(10, 6, 11, 7\)"):
            solaris.check_gate(frame, "exposure")

    def test_device_loss_reaps_husk_before_retry_and_rejects_stale_frames(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch

        from atelier import solaris
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            frame = folder / "take.0001.png"
            Image.new("RGB", (4, 3)).save(frame)
            msg = "KarmaXPU: device Type:Optix has registered a critical error cudaErrorLaunchFailure"
            popen = subprocess.Popen
            attempts = []

            prior = os.environ.get("KARMA_XPU_DISABLE_EMBREE_DEVICE")

            def child(cmd, **options):
                self.assertEqual(options["env"]["KARMA_XPU_DISABLE_EMBREE_DEVICE"], "1")
                self.assertEqual(os.environ.get("KARMA_XPU_DISABLE_EMBREE_DEVICE"), prior)
                # A wedged device can keep writing after a valid frame.
                if not attempts:
                    code = f"import time;print({msg!r},flush=True);time.sleep(8)"
                else:
                    self.assertIsNotNone(attempts[0].returncode)
                    self.assertNotEqual(attempts[0].returncode, 0)
                    code = "print('finished without overwriting the failed frame')"
                attempts.append(popen([sys.executable, "-c", code], **options))
                return attempts[-1]

            with (
                patch.object(subprocess, "Popen", side_effect=child),
                redirect_stdout(StringIO()),
                self.assertRaisesRegex(RuntimeError, "fresh frame"),
            ):
                solaris.render(
                    "husk", folder / "room.usd", "/Cam", folder / "take.$F4.png", 4, 3, 1, optix_only=True
                )
            self.assertEqual(len(attempts), 2)
            self.assertEqual(attempts[1].returncode, 0)
            self.assertIn(msg, next(folder.glob("*.failed")).read_text())

    def test_xpu_heartbeat_without_progress_retries_only_the_wedged_child(self):
        from unittest.mock import patch

        from atelier import solaris

        # A slow setup and two frames reaching the same sample are fine.
        # The third observation on the SAME frame spent four minutes stuck.
        samples = [(0, 1), (0, 1), (98.3, 1), (98.3, 2), (98.3, 2), (98.3, 2)]
        rows = [f"[12:19:52]  {value:.1f}% ({frame}/6, 49.7%) Lap= 0:02:02.63" for value, frame in samples]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "husk.log"
            cmd = [sys.executable, "-u", "-c", f"print(chr(10).join({rows!r}))", "xpu"]
            with patch.object(solaris.time, "monotonic", side_effect=[0, 360, 361, 650, 770, 889]):
                _, faults, retry = solaris._run_husk(cmd, path)
            self.assertTrue(retry)
            self.assertIn("stalled at 98.3% (2/6, 49.7%) for 239s", faults[0])
            self.assertIn(faults[0], path.read_text())

    def test_one_wait_for_a_pair_and_separate_turns_for_long_jobs(self):
        from unittest.mock import patch

        import render_atelier as render

        with tempfile.TemporaryDirectory() as tmp:
            command = ["--out-dir", tmp, "portrait"]
            args = render.arguments(command)
            with (
                patch.object(render, "acquire_rtx4090_lock") as queue,
                patch.object(render, "prepare_panel", return_value=(None, None, 0)) as build,
                patch.object(render, "print_panel") as paint,
            ):
                render.portrait(args)
            queue.assert_called_once()
            self.assertEqual([c.args[1:] for c in build.call_args_list], [("turn", True), ("front", False)])
            self.assertEqual([c.args[1] for c in paint.call_args_list], ["front", "turn"])
            self.assertEqual(paint.call_args.args[-1], 0)
            single = render.arguments([*command, "--view", "turn"])
            self.assertEqual(render.portfolio(single), [("turn",)])
            for extra in [["--cast"], ["--clay"], ["--width", "2304", "--samples", "320"]]:
                long = render.arguments([*command, *extra])
                self.assertEqual(render.portfolio(long), [("front",), ("turn",)])


@unittest.skipUnless(sys.platform == "win32", "Windows job object")
class RenderJobTests(unittest.TestCase):
    def test_launcher_keeps_its_exit_code(self):
        command = "from render_job import own_render_tree;own_render_tree();raise SystemExit(23)"
        result = subprocess.run([sys.executable, "-B", "-c", command], cwd=BRIDGE, check=False, timeout=15)
        self.assertEqual(result.returncode, 23)

    def test_forced_stop_reaps_both_generations(self):
        import _winapi as api

        # Acquire handles while the two disposable helpers are alive. Keep
        # them until the test completes so a recycled PID cannot be signalled.
        with tempfile.TemporaryDirectory() as d:
            signal = Path(d) / "started"
            handles = []
            command = [sys.executable, "-B", "-c", OWNER, str(signal), CHILD]
            with subprocess.Popen(command, cwd=BRIDGE) as launcher:
                try:
                    deadline = time.monotonic() + 15
                    while not signal.is_file() and time.monotonic() < deadline:
                        self.assertIsNone(launcher.poll())
                        time.sleep(0.025)
                    pids = signal.read_text(encoding="ascii").split()
                    self.assertEqual(len(set(pids)), 2)
                    for pid in pids:
                        handle = api.OpenProcess(0x00100001, False, int(pid))
                        handles.append(handle)
                        self.assertEqual(api.WaitForSingleObject(handle, 0), api.WAIT_TIMEOUT)
                    launcher.terminate()
                    launcher.wait(timeout=6)
                    for handle in handles:
                        self.assertEqual(api.WaitForSingleObject(handle, 5000), api.WAIT_OBJECT_0)
                finally:
                    if launcher.poll() is None:
                        launcher.kill()
                        launcher.wait(timeout=5)
                    for handle in handles:
                        try:
                            if api.WaitForSingleObject(handle, 1000) == api.WAIT_TIMEOUT:
                                api.TerminateProcess(handle, 1)
                                api.WaitForSingleObject(handle, 2000)
                        finally:
                            api.CloseHandle(handle)
