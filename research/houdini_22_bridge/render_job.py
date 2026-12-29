# SPDX-License-Identifier: MIT
"""Own one standalone render command and its descendants on Windows."""

from __future__ import annotations

import sys

_job = None


def own_render_tree():
    """Enroll the launcher before starting hython, which in turn starts husk.

    Use only in the dedicated command-line process. The handle is private
    and non-inheritable. Windows closes it when that process exits, even
    on a forced stop. A child cannot keep the job alive. No snapshots of
    names or PIDs are needed and other Houdini sessions are unaffected.
    """
    global _job
    if sys.platform != "win32" or _job is not None:
        return

    import ctypes as ct
    from ctypes import wintypes as wt

    size = ct.c_size_t

    class BasicLimit(ct.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ct.c_int64),
            ("PerJobUserTimeLimit", ct.c_int64),
            ("LimitFlags", wt.DWORD),
            ("MinimumWorkingSetSize", size),
            ("MaximumWorkingSetSize", size),
            ("ActiveProcessLimit", wt.DWORD),
            ("Affinity", size),
            ("PriorityClass", wt.DWORD),
            ("SchedulingClass", wt.DWORD),
        ]

    class ExtendedLimit(ct.Structure):
        _fields_ = [
            ("BasicLimitInformation", BasicLimit),
            ("IoInfo", ct.c_uint64 * 6),
            ("ProcessMemoryLimit", size),
            ("JobMemoryLimit", size),
            ("PeakProcessMemoryUsed", size),
            ("PeakJobMemoryUsed", size),
        ]

    kernel = ct.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateJobObjectW
    create.argtypes = [wt.LPVOID, wt.LPCWSTR]
    create.restype = wt.HANDLE
    configure = kernel.SetInformationJobObject
    configure.argtypes = [wt.HANDLE, ct.c_int, wt.LPVOID, wt.DWORD]
    configure.restype = wt.BOOL
    current = kernel.GetCurrentProcess
    current.argtypes = []
    current.restype = wt.HANDLE
    assign = kernel.AssignProcessToJobObject
    assign.argtypes = [wt.HANDLE, wt.HANDLE]
    assign.restype = wt.BOOL
    close = kernel.CloseHandle
    close.argtypes = [wt.HANDLE]
    close.restype = wt.BOOL

    job = create(None, None)
    if not job:
        raise ct.WinError(ct.get_last_error())
    limit = ExtendedLimit()
    limit.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not configure(job, 9, ct.byref(limit), ct.sizeof(limit)) or not assign(job, current()):
        error = ct.get_last_error()
        close(job)
        raise ct.WinError(error)
    # Closing this handle while running would also terminate the launcher.
    # Leave it to the kernel as part of process teardown.
    _job = job
