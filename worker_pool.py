"""Recognition workers that exist only while cards arrive"""

from __future__ import annotations

import asyncio
import multiprocessing
import os
import stat
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import Any

# Fork shares the templates the server already loaded, so it is named here rather than left to Python's default
CAN_FORK = sys.platform == "linux"


def detach_inherited_sockets() -> None:
    """Drop a forked worker's copies of the server's sockets

    A connection ends only when every process holding it lets go, so a worker would keep closed ones half open
    """
    devnull = os.open(os.devnull, os.O_RDWR)
    for name in os.listdir("/proc/self/fd"):
        fd = int(name)
        try:
            # Pointed at /dev/null rather than closed, since a freed number could be reused under the old socket object
            if stat.S_ISSOCK(os.fstat(fd).st_mode):
                os.dup2(devnull, fd, inheritable=False)
        except OSError:
            pass  # listing's own descriptor is gone by now
    os.close(devnull)


def _init_worker(initializer: Callable[[], None]) -> None:
    if CAN_FORK:
        detach_inherited_sockets()
    initializer()


class WorkerPool:
    """Process pool started by the first card and dropped `idle_seconds` after the last one

    Idle workers hold most of the service's memory, and forking them again takes tens of milliseconds
    """

    def __init__(self, max_workers: int, idle_seconds: float, initializer: Callable[[], None]):
        self._max_workers = max_workers
        self._idle_seconds = idle_seconds
        self._initializer = initializer
        self._executor: ProcessPoolExecutor | None = None
        self._idle_timer: asyncio.TimerHandle | None = None

    def submit_card(self, fn: Callable[[Any], Any], tasks: Sequence[Any]) -> list[asyncio.Future]:
        """Submit one card's regions, starting the workers if none are up, and restart the idle countdown

        Call before the card's R2 upload starts, since a fork copies any lock another thread holds
        """
        try:
            return self._submit(fn, tasks)
        except BrokenProcessPool:
            # Worker died since the last card, so this one gets fresh workers
            self.close()
            return self._submit(fn, tasks)

    def close(self) -> None:
        """Let the workers exit once their submitted regions finish"""
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None
        executor, self._executor = self._executor, None
        if executor is not None:
            executor.shutdown(wait=False)

    def _submit(self, fn: Callable[[Any], Any], tasks: Sequence[Any]) -> list[asyncio.Future]:
        loop = asyncio.get_running_loop()
        if self._idle_timer is not None:
            self._idle_timer.cancel()
        self._idle_timer = loop.call_later(self._idle_seconds, self.close)
        if self._executor is None:
            self._executor = self._start()
        return [loop.run_in_executor(self._executor, fn, task) for task in tasks]

    def _start(self) -> ProcessPoolExecutor:
        started = time.perf_counter()
        executor = ProcessPoolExecutor(
            max_workers=self._max_workers,
            mp_context=multiprocessing.get_context("fork") if CAN_FORK else None,
            initializer=_init_worker,
            initargs=(self._initializer,),
        )
        # First submit is what forks, and it forks every worker at once
        executor.submit(os.getpid)
        print(f"import: started {self._max_workers} workers in {(time.perf_counter() - started) * 1000:.0f}ms", flush=True)
        return executor
