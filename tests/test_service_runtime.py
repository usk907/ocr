import asyncio
import threading
import time
import unittest

from fastapi import HTTPException

from analysis.service_runtime import BoundedWorker


class RuntimeDeadlineTests(unittest.IsolatedAsyncioTestCase):
    async def test_timed_out_work_retains_capacity_until_native_call_finishes(self):
        worker = BoundedWorker(1, serialized=True)
        started, release, finished = threading.Event(), threading.Event(), threading.Event()

        def blocked():
            started.set()
            try:
                release.wait(2)
            finally:
                finished.set()

        running = asyncio.create_task(worker.run(blocked, time.monotonic() + .15))
        try:
            self.assertTrue(await asyncio.to_thread(started.wait, 1))
            with self.assertRaises(HTTPException) as timed_out:
                await running
            self.assertEqual(timed_out.exception.status_code, 504)
            with self.assertRaises(HTTPException) as overloaded:
                await worker.run(lambda: 'unexpected', time.monotonic() + 1)
            self.assertEqual(overloaded.exception.status_code, 503)
        finally:
            release.set()
            self.assertTrue(await asyncio.to_thread(finished.wait, 1))
        for _ in range(20):
            try:
                self.assertEqual(await worker.run(lambda: 'recovered', time.monotonic() + 1), 'recovered')
                break
            except HTTPException as exc:
                if exc.status_code != 503:
                    raise
                await asyncio.sleep(.01)
        else:
            self.fail('Worker capacity did not recover')
