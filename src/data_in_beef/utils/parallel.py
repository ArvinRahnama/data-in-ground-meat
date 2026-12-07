"""A process pool for independent folds, with log forwarding and per-worker limits.

Workers are started with ``spawn`` (the only method on Windows, and the safe one with
CUDA). Each worker limits its native threads, opts out of Windows power throttling and
forwards its log records to the parent, which writes them to the run's handlers.
"""

from __future__ import annotations

import contextlib
import logging
import logging.handlers
import multiprocessing
import os
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from typing import Any

from data_in_beef.utils.logging_setup import PACKAGE_LOGGER
from data_in_beef.utils.runtime import THREAD_VARIABLES, prepare_process

__all__ = ["resolve_workers", "threads_per_worker", "worker_pool"]

# Measured on an RTX 5070 Laptop GPU (8 GB): PSNet throughput rises 1.18x with 4 workers and
# 1.27x with 6, then flattens; the GPU, not the CPU, is the limit (known issue 10).
_GPU_WORKERS = 6


def threads_per_worker(workers: int) -> int:
    """Split the logical CPUs between workers, leaving one for the parent and the system."""
    return max(1, ((os.cpu_count() or 2) - 1) // max(workers, 1))


def resolve_workers(requested: int | str, jobs: int, *, gpu: bool) -> int:
    """Turn ``--workers`` (a number or ``auto``) into a worker count for ``jobs`` folds."""
    if requested == "auto":
        cpus = os.cpu_count() or 2
        wanted = _GPU_WORKERS if gpu else max(1, cpus // 4)
    else:
        wanted = int(requested)
        if wanted < 1:
            raise ValueError("workers must be at least 1")
    return max(1, min(wanted, jobs))


def _initialise_worker(queue: Any, level: int, threads: int) -> None:
    package = logging.getLogger(PACKAGE_LOGGER)
    for handler in list(package.handlers):
        package.removeHandler(handler)
    package.addHandler(logging.handlers.QueueHandler(queue))
    package.setLevel(level)
    package.propagate = False
    prepare_process(threads)


@contextlib.contextmanager
def worker_pool(workers: int) -> Iterator[ProcessPoolExecutor]:
    """Yield a spawn-based pool whose workers log through the parent's package handlers."""
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    package = logging.getLogger(PACKAGE_LOGGER)
    listener = logging.handlers.QueueListener(queue, *package.handlers, respect_handler_level=True)
    threads = threads_per_worker(workers)
    saved = {name: os.environ.get(name) for name in THREAD_VARIABLES}
    for name in THREAD_VARIABLES:  # inherited by the workers before their libraries load
        os.environ[name] = str(threads)
    listener.start()
    try:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=context,
            initializer=_initialise_worker,
            initargs=(queue, package.getEffectiveLevel(), threads),
        ) as pool:
            try:
                yield pool
            except BaseException:
                pool.shutdown(wait=True, cancel_futures=True)
                raise
    finally:
        listener.stop()
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
