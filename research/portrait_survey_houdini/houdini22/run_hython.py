# SPDX-License-Identifier: MIT
"""Run a script under hython with the strict off-C: env (used by the closed-loop driver and by hand).

  python run_hython.py <script.py> [args...]
"""
from __future__ import annotations

import subprocess
import sys
sys.dont_write_bytecode = True

from portrait_env import apply_env, build_env, discover_hfs, houdini_bin


def run_hython(script: str, args: list[str], hfs=None, check: bool = True) -> subprocess.CompletedProcess:
    hfs = discover_hfs(hfs)
    env = build_env(hfs)
    cmd = [str(houdini_bin(hfs, "hython")), script, *args]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if check and res.returncode != 0:
        sys.stdout.write(res.stdout[-4000:])
        sys.stderr.write(res.stderr[-4000:])
        raise RuntimeError(f"hython failed ({res.returncode}): {script}")
    return res


if __name__ == "__main__":
    apply_env()
    r = run_hython(sys.argv[1], sys.argv[2:], check=False)
    sys.stdout.write(r.stdout)
    sys.stderr.write(r.stderr)
    sys.exit(r.returncode)
