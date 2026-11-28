"""Hang at interpreter exit on free-threaded Python (3.13t+).

Daemon threads keep computing Delaunay triangulations. Each one creates and
closes a MessageStream, which takes MessageStream's internal `_spare_lock`
(a `cython.pymutex`, i.e. a `PyMutex`). When a waiter has waited > 1 ms,
`PyMutex` hands it the lock directly; it then owns the lock and must
re-attach its thread state before returning. If interpreter shutdown stops
the world at that moment, the thread is never resumed, so the lock is never
released. Shutdown's final GC then frees an incremental Delaunay on the main
thread, whose `close()` waits for the lock forever.

The timing is rare on its own. Set HOLD_US > 0 (e.g. 100) to make the lock
holder sleep inside the lock, which makes it likely.

Expected with HOLD_US > 0: prints "closing...", then never exits (Ctrl-C
doesn't help; kill the process). Run from the repo root with:

    spin python -- repro_shutdown_hang_simple.py
"""
import gc
import sys
import threading
import time

import numpy as np
from scipy._lib import messagestream
from scipy.spatial import Delaunay

HOLD_US = 100   # how long a lock holder sleeps inside `_spare_lock`
N_THREADS = 8


class Holder:
    """Closes its triangulation when freed, reporting whether that hangs."""

    def __del__(self):
        print("closing an incremental Delaunay during shutdown...", flush=True)
        self.tri.close()   # closes its MessageStream
        print("closed (no hang this time)", flush=True)


def leave_triangulation_for_shutdown():
    """Leave an open incremental Delaunay that only shutdown's final GC frees.

    An incremental Delaunay keeps its MessageStream open until `close()`.
    Shutdown's final GC runs on the main thread after the daemon threads are
    frozen. A reference cycle is used because objects reachable from globals
    aren't freed at exit while daemon threads are alive; disabling gc keeps
    the cycle alive until then.
    """
    gc.disable()
    holder = Holder()
    holder.tri = Delaunay(np.random.default_rng(0).random((10, 2)),
                          incremental=True)
    holder.cycle = holder


def worker(seed):
    rng = np.random.default_rng(seed)
    while True:
        Delaunay(rng.random((10, 2)))   # opens and closes a MessageStream


def start_daemon_workers(n):
    for seed in range(n):
        threading.Thread(target=worker, args=(seed,), daemon=True).start()


def main():
    if sys._is_gil_enabled():
        sys.exit("needs a free-threaded build")

    messagestream._debug_set_hold_us(HOLD_US)
    leave_triangulation_for_shutdown()
    start_daemon_workers(N_THREADS)

    time.sleep(0.3)
    print("exiting", flush=True)


if __name__ == "__main__":
    main()
