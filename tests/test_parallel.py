"""When the host loops run in an OpenMP team.

Each case runs in a fresh interpreter: the size threshold is read from the
environment once per process, and a hang must fail the test, not stall the
suite.
"""

import io
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

# Builds an fcc lattice of 4 * rep**3 atoms and calls the extension directly.
_PRELUDE = textwrap.dedent("""
    import numpy as np
    try:  # a build tree on the path (ctest, pytest after a build)
        import _matscipy_neighbours as nl
    except ImportError:  # an installed wheel
        import matscipy_neighbours._matscipy_neighbours as nl

    def lattice(rep, a=3.6, seed=0):
        basis = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
        grid = np.stack(np.meshgrid(*[np.arange(rep)] * 3, indexing="ij"), -1)
        frac = (grid.reshape(-1, 1, 3) + basis).reshape(-1, 3)
        rng = np.random.default_rng(seed)
        return a * rep * np.eye(3), a * (frac + rng.normal(0, 0.03, frac.shape))

    def search(rep, quantities="ijS", cutoff=5.0):
        cell, pos = lattice(rep)
        return nl.neighbour_list(
            quantities, np.zeros(3), cell, np.ascontiguousarray(np.linalg.inv(cell.T)),
            np.ones(3, dtype=bool), pos, cutoff)
""")


def _run(code, timeout=120, **env):
    environ = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path), **env)
    return subprocess.run(
        [sys.executable, "-c", _PRELUDE + textwrap.dedent(code)],
        env=environ, capture_output=True, text=True, timeout=timeout, check=True,
    ).stdout


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork()")
def test_fork_after_a_parallel_region_does_not_hang():
    # 864 atoms is above the threshold, so the parent runs parallel regions and
    # starts the OpenMP thread pool before it forks. With GNU libgomp the
    # children used to wait forever for the pool's threads.
    out = _run("""
        import multiprocessing as mp
        def count(_):
            return len(search(6)[0])
        expected = count(0)
        with mp.get_context("fork").Pool(2) as pool:
            assert set(pool.map(count, range(4))) == {expected}
        print("ok")
    """, OMP_NUM_THREADS="2")
    assert out.strip() == "ok"


@pytest.mark.parametrize("rep", [1, 3, 6])
def test_parallel_and_serial_searches_agree(rep):
    # The same search, edge for edge in the same order, with every loop forced
    # serial and with every loop allowed to run in a team.
    code = """
        import sys
        i, j, S = search(%d)
        np.save(sys.stdout.buffer, np.column_stack([i, j, S]))
    """ % rep

    def results(min_parallel):
        environ = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path),
                       OMP_NUM_THREADS="4",
                       MATSCIPY_NEIGHBOURS_MIN_PARALLEL=str(min_parallel))
        raw = subprocess.run([sys.executable, "-c", _PRELUDE + textwrap.dedent(code)],
                             env=environ, capture_output=True, timeout=120,
                             check=True).stdout
        return np.load(io.BytesIO(raw))

    serial = results(10**9)
    parallel = results(0)
    assert len(serial) > 0
    np.testing.assert_array_equal(serial, parallel)


@pytest.mark.parametrize("user_setting", [None, ("GOMP_SPINCOUNT", "123"),
                                          ("OMP_WAIT_POLICY", "active")])
def test_import_leaves_the_environment_as_it_was(user_setting):
    # The short spin count is set only while the extension (and its OpenMP
    # runtime) loads, and never over a setting of the user's own.
    environ = {k: v for k, v in os.environ.items()
               if k not in ("GOMP_SPINCOUNT", "OMP_WAIT_POLICY")}
    environ["PYTHONPATH"] = os.pathsep.join(sys.path)
    if user_setting:
        environ[user_setting[0]] = user_setting[1]
    code = ("import os, matscipy_neighbours; "
            "print(os.environ.get('GOMP_SPINCOUNT'), os.environ.get('OMP_WAIT_POLICY'))")
    out = subprocess.run([sys.executable, "-c", code], env=environ,
                         capture_output=True, text=True, timeout=120,
                         check=True).stdout.split()
    expected = [None, None]
    if user_setting:
        expected[0 if user_setting[0] == "GOMP_SPINCOUNT" else 1] = user_setting[1]
    assert out == [str(e) for e in expected]
