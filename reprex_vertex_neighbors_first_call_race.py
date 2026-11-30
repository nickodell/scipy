"""
Concurrent first calls to ``estimate_gradients_2d_global`` read a
freed ``vertex_neighbor_vertices`` array.

``Delaunay.vertex_neighbor_vertices`` is computed lazily and cached on the
triangulation (the computation releases the GIL). If several threads access
it for the first time at once, each computes its own (indptr, indices) tuple
and stores it in ``tri._vertex_neighbor_vertices``. ``_get_delaunay_info``
keeps only borrowed raw pointers into the arrays, so when a slower thread
replaces the cached tuple, the faster thread's arrays are freed while that
thread is still reading them in its ``nogil`` gradient loop.

A "scribbler" thread repeatedly allocates arrays of the same sizes, filled
with zeros, so that freed memory is reused with different contents. The
result is a segfault, or gradients that differ from single-threaded
evaluation.

Run with: spin python reprex_vertex_neighbors_first_call_race.py
"""
import faulthandler
import threading

import numpy as np
from scipy.interpolate._interpnd import estimate_gradients_2d_global
from scipy.spatial import Delaunay

faulthandler.enable()
rng = np.random.default_rng(0)

N_THREADS = 8
N_ATTEMPTS = 5

pts = rng.random((20_000, 2))
vals = np.sin(6 * pts[:, 0]) * np.cos(6 * pts[:, 1])

# Reference: a separate triangulation, evaluated from a single thread.
ref_tri = Delaunay(pts)
ref = estimate_gradients_2d_global(ref_tri, vals, tol=1e-12)
indptr, indices = ref_tri.vertex_neighbor_vertices


def scribble(stop):
    junk = []
    while not stop.is_set():
        junk.append(np.full(indptr.shape, 0, dtype=indptr.dtype))
        junk.append(np.full(indices.shape, 0, dtype=indices.dtype))
        del junk[:-8]


total_bad = 0
for attempt in range(N_ATTEMPTS):
    # Fresh triangulation, so `vertex_neighbor_vertices` is not computed yet.
    tri = Delaunay(pts)
    barrier = threading.Barrier(N_THREADS)
    results = [None] * N_THREADS

    def worker(j):
        barrier.wait()
        results[j] = estimate_gradients_2d_global(tri, vals, tol=1e-12)

    stop = threading.Event()
    scribbler = threading.Thread(target=scribble, args=(stop,))
    scribbler.start()
    threads = [threading.Thread(target=worker, args=(j,))
               for j in range(N_THREADS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    stop.set()
    scribbler.join()

    # NaN errors count as wrong: the reference has no NaNs.
    errs = [np.max(np.abs(r - ref)) for r in results]
    bad = sum(not (e <= 1e-12) for e in errs)
    total_bad += bad
    print(f"attempt {attempt}: {bad}/{N_THREADS} threads got wrong results; "
          f"max abs error per thread: {np.round(errs, 3)}")

print(f"total threads with wrong results: {total_bad} (expected 0)")
