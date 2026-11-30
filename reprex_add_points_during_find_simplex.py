"""
``find_simplex`` fails to keep ``neighbors`` alive, so a concurrent
``add_points`` frees it while ``find_simplex`` is still reading it. This gives
wrong results or a segfault.

The query points are inside the hull, which never changes, so ``find_simplex``
should never return -1.

Run with: spin python reprex_add_points_during_find_simplex.py
"""
import faulthandler
import threading
import time

import numpy as np
from scipy.spatial import Delaunay

faulthandler.enable()
rng = np.random.default_rng(0)

N_READERS = 4
DURATION = 10.0  # seconds

corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
base = np.concatenate([corners, 0.1 + 0.8 * rng.random((20_000, 2))])
tri = Delaunay(base, incremental=True)

xi = 0.05 + 0.9 * rng.random((200_000, 2))
print("-1 results before any add_points:", np.sum(tri.find_simplex(xi) == -1))

stop = threading.Event()
bad_counts = []
n_calls = [0] * N_READERS


def reader(j):
    while not stop.is_set():
        s = tri.find_simplex(xi)
        n_calls[j] += 1
        nbad = int(np.sum(s == -1))
        if nbad:
            bad_counts.append(nbad)


def mutator():
    junk = []
    while not stop.is_set():
        neighbors_shape = tri.neighbors.shape
        equations_shape = tri.equations.shape
        tri.add_points(0.1 + 0.8 * rng.random((100, 2)))
        junk.append(np.full(neighbors_shape, -1, dtype=np.intc))
        junk.append(np.full(equations_shape, 0.0))
        del junk[:-8]


threads = [threading.Thread(target=reader, args=(j,)) for j in range(N_READERS)]
threads.append(threading.Thread(target=mutator))
for t in threads:
    t.start()
time.sleep(DURATION)
stop.set()
for t in threads:
    t.join()

print(f"find_simplex calls: {sum(n_calls)}; points in triangulation at end: "
      f"{tri.npoints}")
print(f"calls with -1 results: {len(bad_counts)} (expected 0)")
if bad_counts:
    print("-1 results per bad call (first 10):", bad_counts[:10])
