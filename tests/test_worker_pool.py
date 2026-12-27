from __future__ import annotations

import asyncio
import io
import os
import socket
import sys
import time
import unittest
from concurrent.futures.process import BrokenProcessPool
from contextlib import redirect_stdout

from worker_pool import WorkerPool


def no_setup() -> None:
    pass


def slow_pid(seconds: float) -> int:
    time.sleep(seconds)
    return os.getpid()


class WorkerPoolTests(unittest.IsolatedAsyncioTestCase):
    def make_pool(self, idle_seconds: float) -> WorkerPool:
        pool = WorkerPool(1, idle_seconds, no_setup)
        self.addCleanup(pool.close)
        return pool

    def submit(self, pool: WorkerPool, fn, *tasks) -> list[asyncio.Future]:
        with redirect_stdout(io.StringIO()):
            return pool.submit_card(fn, tasks)

    async def test_cards_inside_the_idle_window_share_workers(self):
        pool = self.make_pool(idle_seconds=30)

        pids = [await self.submit(pool, slow_pid, 0)[0] for _ in range(3)]

        self.assertEqual(len(set(pids)), 1)
        self.assertNotEqual(pids[0], os.getpid())

    async def test_idle_workers_exit_and_the_next_card_gets_new_ones(self):
        pool = self.make_pool(idle_seconds=0.05)

        first = await self.submit(pool, slow_pid, 0)[0]
        await asyncio.sleep(0.3)
        second = await self.submit(pool, slow_pid, 0)[0]

        self.assertNotEqual(first, second)

    async def test_every_region_finishes_when_the_pool_goes_idle_under_it(self):
        pool = self.make_pool(idle_seconds=0)

        pids = await asyncio.gather(*self.submit(pool, slow_pid, 0.1, 0.1, 0.1))

        self.assertEqual(len(pids), 3)

    async def test_a_dead_worker_does_not_fail_the_next_card(self):
        pool = self.make_pool(idle_seconds=30)
        with self.assertRaises(BrokenProcessPool):
            await self.submit(pool, os._exit, 1)[0]

        self.assertNotEqual(await self.submit(pool, slow_pid, 0)[0], os.getpid())

    @unittest.skipUnless(sys.platform == "linux", "only forked workers inherit sockets")
    async def test_connection_closed_by_the_server_ends_while_workers_live(self):
        server_side, client = socket.socketpair()
        self.addCleanup(client.close)
        pool = self.make_pool(idle_seconds=30)
        await self.submit(pool, slow_pid, 0)[0]

        server_side.close()
        client.settimeout(2)

        self.assertEqual(client.recv(1), b"")


if __name__ == "__main__":
    unittest.main()
