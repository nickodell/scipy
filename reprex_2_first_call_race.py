"""
Issue 2: concurrent first calls to a CloughTocher2DInterpolator use a freed
``transform`` array.

On the first call, each thread computes the lazily cached
``Delaunay.transform`` (the computation releases the GIL). Each thread stores
its own array in ``tri._transform``, and the evaluation loop keeps only a
borrowed raw pointer to it. When a slower thread replaces the cached array,
the faster thread's array is freed while that thread is still reading it in
its ``nogil`` evaluation loop. The result is a segfault or results that differ
from single-threaded evaluation.

Tested on a regular (GIL) CPython 3.14 build on macOS arm64.

Run with: spin python reprex_2_first_call_race.py
"""
import faulthandler
import threading

import numpy as np
from scipy.interpolate import CloughTocher2DInterpolator
from scipy.spatial import Delaunay

faulthandler.enable()
rng = np.random.default_rng(0)

N_THREADS = 8
N_ATTEMPTS = 5

pts = rng.random((20_000, 2))
vals = np.sin(6 * pts[:, 0]) * np.cos(6 * pts[:, 1])

# `transform` takes 48 bytes per triangle. Make each thread's output array
# (8 bytes per query point) exactly that size, so a thread's freshly allocated
# `out` buffer can reuse a `transform` that another thread just freed.
nsimplex = Delaunay(pts).nsimplex
xi = rng.random((6 * nsimplex, 2))

# Reference: a separate interpolator, evaluated from a single thread.
ref = CloughTocher2DInterpolator(Delaunay(pts), vals)(xi)

total_bad = 0
for attempt in range(N_ATTEMPTS):
    # Fresh triangulation, so `transform` has not been computed yet.
    interp = CloughTocher2DInterpolator(Delaunay(pts), vals)
    barrier = threading.Barrier(N_THREADS)
    results = [None] * N_THREADS

    def worker(j):
        barrier.wait()
        results[j] = interp(xi)

    threads = [threading.Thread(target=worker, args=(j,))
               for j in range(N_THREADS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    errs = [np.nanmax(np.abs(r - ref)) for r in results]
    bad = sum(e > 1e-12 for e in errs)
    total_bad += bad
    print(f"attempt {attempt}: {bad}/{N_THREADS} threads got wrong results; "
          f"max abs error per thread: {np.round(errs, 3)}")

print(f"total threads with wrong results: {total_bad} (expected 0)")
print("(values are in [-1, 1], so an error of ~1 means a completely wrong answer)")
