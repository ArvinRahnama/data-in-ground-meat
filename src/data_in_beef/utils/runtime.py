"""Process settings for long runs: native threads, Windows power throttling and sleep.

Long experiments are slowed down by three things that have nothing to do with the
method ([known issues 10–11](../../../documentation/known-issues.md)):

- every native library starts one thread per core, so parallel workers oversubscribe
  the CPU and spin;
- Windows applies "efficiency mode" (EcoQoS) to background processes, moving them to
  slow cores;
- the laptop may go to sleep in the middle of a run.

``torch`` is imported lazily, so importing this module stays cheap.
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys
from collections.abc import Iterator

__all__ = [
    "THREAD_VARIABLES",
    "keep_awake",
    "limit_native_threads",
    "opt_out_of_power_throttling",
    "prepare_process",
]

logger = logging.getLogger(__name__)

# Native thread pools read these when they start, so they must be set before the
# libraries load (i.e. in the parent before workers are spawned).
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
_PROCESS_POWER_THROTTLING = 4
_THROTTLE_EXECUTION_SPEED = 0x1
_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001


def limit_native_threads(threads: int) -> None:
    """Limit torch, OpenMP and BLAS to ``threads`` threads in this process.

    Environment variables are also set, so that processes started later inherit the
    limit before their libraries load.
    """
    if threads < 1:
        raise ValueError("threads must be positive")
    for name in THREAD_VARIABLES:
        os.environ[name] = str(threads)
    with contextlib.suppress(ImportError):
        from threadpoolctl import threadpool_limits  # noqa: PLC0415 - optional, via sklearn

        threadpool_limits(threads)
    if "torch" in sys.modules:
        import torch  # noqa: PLC0415 - only when already loaded

        torch.set_num_threads(threads)


def opt_out_of_power_throttling() -> bool:
    """Ask Windows to run this process at full speed even in the background.

    Returns whether the request succeeded; on other systems it does nothing.
    """
    if sys.platform != "win32":
        return False
    import ctypes  # noqa: PLC0415 - Windows only
    from ctypes import wintypes  # noqa: PLC0415

    class _State(ctypes.Structure):
        _fields_ = (
            ("Version", wintypes.ULONG),
            ("ControlMask", wintypes.ULONG),
            ("StateMask", wintypes.ULONG),
        )

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetProcessInformation.argtypes = (
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    )
    state = _State(1, _THROTTLE_EXECUTION_SPEED, 0)  # control speed, and do not throttle it
    ok = bool(
        kernel32.SetProcessInformation(
            kernel32.GetCurrentProcess(),
            _PROCESS_POWER_THROTTLING,
            ctypes.byref(state),
            ctypes.sizeof(state),
        )
    )
    if not ok:
        logger.debug("power throttling opt-out failed: %s", ctypes.get_last_error())
    return ok


@contextlib.contextmanager
def keep_awake() -> Iterator[None]:
    """Keep the computer from sleeping while the block runs (Windows only)."""
    if sys.platform != "win32":
        yield
        return
    import ctypes  # noqa: PLC0415 - Windows only

    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.SetThreadExecutionState(_ES_CONTINUOUS | _ES_SYSTEM_REQUIRED)
    try:
        yield
    finally:
        kernel32.SetThreadExecutionState(_ES_CONTINUOUS)


def prepare_process(threads: int) -> None:
    """Apply the thread limit and the power-throttling opt-out to this process."""
    limit_native_threads(threads)
    opt_out_of_power_throttling()
