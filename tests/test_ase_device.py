"""The adapter for ASE's experimental device neighbour-list protocol.

Runs on a GPU through CuPy where there is one. Elsewhere, NumPy and the CPU
stand in for CuPy and the native GPU functions, to test the adapter's logic.
"""

from types import SimpleNamespace

import numpy as np
import pytest

import _matscipy_neighbours as _ext
from matscipy_neighbours import _device, neighbour_list
from matscipy_neighbours._ase_plugin import device_neighbor_list
from matscipy_neighbours.neighbours import DLPackTensor

try:
    import cupy
    _gpu = bool(_ext._has_gpu) and cupy.cuda.runtime.getDeviceCount() > 0
except Exception:
    _gpu = False

CUTOFF = 1.3


class _HostExt:
    """What _device.py uses of the extension, for host arrays."""
    _has_gpu, _device_type = 1, 1
    clone_device = staticmethod(np.array)

    @staticmethod
    def needs_rebuild(positions, ref, skin):
        moved = ((positions - ref)**2).sum(axis=1)
        return np.asarray([not np.all(moved <= skin**2)], np.uint8).__dlpack__()


@pytest.fixture(params=["host", pytest.param("gpu", marks=pytest.mark.skipif(
    not _gpu, reason="no CuPy, no device, or built without a GPU backend"))])
def device(request, monkeypatch):
    """The array library and a conversion to NumPy."""
    if request.param == "gpu":
        return SimpleNamespace(xp=cupy, host=cupy.asnumpy)
    monkeypatch.setattr(_device, "_ext", _HostExt)
    monkeypatch.setattr(_device, "_cupy", lambda: np)
    return SimpleNamespace(xp=np, host=np.asarray)


@pytest.fixture
def system():
    positions = np.random.default_rng(0).uniform(-1.0, 5.0, (150, 3))
    cell = np.array([[4.0, 0.0, 0.0], [1.0, 4.2, 0.0], [0.0, 0.5, 5.0]])
    return positions, cell, (True, True, False)


def _rows(i, j, S, D):
    order = np.lexsort((*np.asarray(S).T, j, i))
    return [np.asarray(a)[order] for a in (i, j, S, D)]


def _check(result, system, host):
    positions, cell, pbc = system
    keep = slice(None) if result.mask() is None else host(result.mask())
    got = [host(result.get(q))[keep] for q in "ijSD"]
    ref = neighbour_list("ijSD", positions=positions, cell=cell, pbc=pbc,
                         cutoff=CUTOFF)
    assert len(ref[0]) == len(got[0]) == result.n_edges > 0
    assert np.all(np.diff(got[0]) >= 0)
    for a, b in zip(_rows(*got), _rows(*ref)):
        np.testing.assert_allclose(a, b, atol=1e-12)
    assert not result.did_overflow and not result.invalid_input


@pytest.mark.parametrize("quantities", ["ijSD", "DSji"])
@pytest.mark.parametrize("max_capacity", [None, 20000])
def test_edges_match_host(device, system, max_capacity, quantities):
    positions, cell, pbc = system
    xp = device.xp
    result = device_neighbor_list().build_device(
        xp.asarray(positions), xp.asarray(cell), pbc, CUTOFF, quantities,
        max_capacity=max_capacity)
    _check(result, system, device.host)
    assert result.padded is (max_capacity is not None)
    if max_capacity:
        assert [result.get(q).shape for q in "ijSD"] == \
            [(max_capacity,)] * 2 + [(max_capacity, 3)] * 2
        assert result.mask().shape == (max_capacity,)
        padding = ~device.host(result.mask())
        assert not any(device.host(result.get(q))[padding].any() for q in "ijSD")
    with pytest.raises(KeyError, match="not among the requested"):
        result.get("d")


def test_capacity_is_the_number_of_edges(device, system):
    """A list that just fits, and one edge less."""
    positions, cell, pbc = system
    xp = device.xp
    backend = device_neighbor_list()
    r = xp.asarray(positions)
    n = backend.build_device(r, cell, pbc, CUTOFF).n_edges
    exact = backend.build_device(r, cell, pbc, CUTOFF, "ijSD", max_capacity=n)
    _check(exact, system, device.host)
    assert not backend.needs_rebuild(r, skin=0.3)

    short = backend.build_device(r, cell, pbc, CUTOFF, max_capacity=n - 1)
    assert short.did_overflow and short.n_edges == n - 1
    assert short.get("S").shape == (n - 1, 3)
    # The list is incomplete, so it must not be reused.
    with pytest.raises(RuntimeError, match="successful build_device"):
        backend.needs_rebuild(r, skin=0.3)


PAIR_CUTOFF = {(29, 29): 0.9, (29, 47): 1.3, (47, 47): 1.6}


def _pair_reference(system, numbers, cutoff):
    """Pairs within the cutoff of their elements, from a list for all pairs."""
    positions, cell, pbc = system
    i, j, S, d = neighbour_list("ijSd", positions=positions, cell=cell, pbc=pbc,
                                cutoff=max(cutoff.values()))
    limit = {**cutoff, **{(b, a): c for (a, b), c in cutoff.items()}}
    keep = d < [limit[pair] for pair in zip(numbers[i], numbers[j])]
    return _rows(i[keep], j[keep], S[keep], d[keep])


def _pairs(result, host):
    i, j, S, d = (host(result.get(q)) for q in "ijSd")
    return _rows(i, j, S, d)


def test_cutoff_per_pair_of_elements(device, system):
    positions, cell, pbc = system
    numbers = np.where(np.arange(len(positions)) % 3, 29, 47)
    result = device_neighbor_list().build_device(
        device.xp.asarray(positions), cell, pbc, PAIR_CUTOFF, "ijSd",
        numbers=numbers)
    for a, b in zip(_pairs(result, device.host),
                    _pair_reference(system, numbers, PAIR_CUTOFF)):
        np.testing.assert_allclose(a, b, atol=1e-12)


def test_needs_rebuild(device, system):
    positions, cell, pbc = system
    xp = device.xp
    backend = device_neighbor_list()
    with pytest.raises(RuntimeError, match="successful build_device"):
        backend.needs_rebuild(xp.asarray(positions), skin=0.3)
    r = xp.asarray(positions.copy())
    backend.build_device(r, cell, pbc, CUTOFF)

    flag = backend.needs_rebuild(r, skin=0.3)
    assert isinstance(flag, DLPackTensor)
    assert flag.__dlpack_device__() == backend.device
    assert flag.item() == 0 and not flag
    r[17, 1] += 0.29          # in place: the reference must be a copy
    assert not backend.needs_rebuild(r, skin=0.3)
    r[17, 1] += 0.02
    assert backend.needs_rebuild(r, skin=0.3)
    for bad in (np.nan, np.inf):
        r[17, 1] = bad
        assert backend.needs_rebuild(r, skin=0.3)


def test_invalid_input_raises(device, system):
    positions, cell, pbc = system
    xp = device.xp
    backend = device_neighbor_list()
    r = xp.asarray(positions)
    backend.build_device(r, cell, pbc, CUTOFF)
    bad = positions.copy()
    bad[3, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        backend.build_device(xp.asarray(bad), cell, pbc, CUTOFF)
    with pytest.raises(RuntimeError, match="successful build_device"):
        backend.needs_rebuild(r, skin=0.3)
    for cutoff in ({(14, 14): 2.0}, np.ones((2, 2))):
        with pytest.raises(ValueError, match="needs the atomic numbers"):
            backend.build_device(r, cell, pbc, cutoff)
    with pytest.raises(ValueError, match="subset"):
        backend.build_device(r, cell, pbc, CUTOFF, "ijq")
    with pytest.raises(NotImplementedError, match="self_interaction"):
        backend.build_device(r, cell, pbc, CUTOFF, self_interaction=True)


def test_other_device_is_an_error(device, system):
    positions, cell, pbc = system
    backend = device_neighbor_list(device_id=7)
    assert backend.device[1] == 7
    with pytest.raises(ValueError, match="DLPack device"):
        backend.build_device(device.xp.asarray(positions), cell, pbc, CUTOFF)


def test_builder_of_ase(device, system):
    """Through ASE's NeighborListBuilder, if this ASE has the protocol."""
    protocol = pytest.importorskip("ase._4.plugins.neighborlist_device")
    if not hasattr(protocol.DeviceNeighborResult, "invalid_input"):
        pytest.skip("this ASE has an older version of the protocol")
    from ase.neighborlist import NeighborListBuilder
    positions, cell, pbc = system
    xp = device.xp
    backend = device_neighbor_list()
    assert isinstance(backend, protocol.DeviceNeighborList)
    skin = 0.2
    builder = NeighborListBuilder(CUTOFF - 2 * skin, skin=skin,
                                  neighbor_list=backend, quantities="ijSD")
    r = xp.asarray(positions.copy())
    with pytest.raises(RuntimeError, match="larger max_capacity"):
        builder.update_device(r, xp.asarray(cell), pbc, max_capacity=10)
    args = (xp.asarray(cell), pbc)
    assert builder.update_device(r, *args, max_capacity=20000)
    assert isinstance(builder.device_result(), protocol.DeviceNeighborResult)
    _check(builder.device_result(), system, device.host)
    assert not builder.update_device(r, *args, max_capacity=20000)
    r[0] += 0.3
    assert builder.update_device(r, *args, max_capacity=20000)
    r[0] = np.nan
    with pytest.raises(ValueError):
        builder.update_device(r, *args, max_capacity=20000)


def test_builder_of_ase_with_pair_cutoff(device, system):
    neighborlist = pytest.importorskip("ase.neighborlist")
    pytest.importorskip("ase._4.plugins.neighborlist_device")
    import inspect
    builder = neighborlist.NeighborListBuilder
    if "numbers" not in inspect.signature(builder.update_device).parameters:
        pytest.skip("this ASE has an older version of the protocol")
    positions, cell, pbc = system
    numbers = np.where(np.arange(len(positions)) % 3, 29, 47)
    skin = 0.1
    builder = builder(PAIR_CUTOFF, skin=skin, neighbor_list=device_neighbor_list(),
                      quantities="ijSd")
    padded = {pair: c + 2 * skin for pair, c in PAIR_CUTOFF.items()}
    r = device.xp.asarray(positions)
    for _ in range(2):
        assert builder.update_device(r, cell, pbc, numbers=numbers)
        for a, b in zip(_pairs(builder.device_result(), device.host),
                        _pair_reference(system, numbers, padded)):
            np.testing.assert_allclose(a, b, atol=1e-12)
        assert not builder.update_device(r, cell, pbc, numbers=numbers)
        numbers = numbers[::-1].copy()


@pytest.mark.parametrize("dtype", ["f4", "f8", "i1", "i2", "i4", "i8", "u1",
                                   "u2", "u4", "u8", "?"])
def test_scalar_of_a_dlpack_tensor(dtype):
    values = np.array([1 if dtype == "?" else 3], dtype)
    x = DLPackTensor(values.__dlpack__(), (1, 0))
    assert x.item() == values[0]
    assert x                                  # reading does not consume it
    assert np.from_dlpack(x)[0] == values[0]
    assert not DLPackTensor((values * 0).astype(dtype).__dlpack__(), (1, 0))


@pytest.mark.parametrize("values, error", [
    (np.arange(3), ValueError), (np.empty(0), ValueError),
    (np.ones(1, "f2"), TypeError), (np.ones(1, "c8"), TypeError)])
def test_scalar_of_an_unsuitable_tensor(values, error):
    x = DLPackTensor(values.__dlpack__(), (1, 0))
    with pytest.raises(error):
        x.item()
    with pytest.raises(error):
        bool(x)


def test_without_gpu_backend():
    if _ext._has_gpu:
        pytest.skip("built with a GPU backend")
    with pytest.raises(RuntimeError, match="without a GPU backend"):
        device_neighbor_list()
    with pytest.raises(RuntimeError, match="without a GPU backend"):
        _ext.clone_device(np.zeros((1, 3)))


# ------------------------------------------- JAX arrays that stay on the GPU

@pytest.fixture
def jax_gpu():
    """JAX with 64-bit types, computing on a GPU."""
    if not _gpu:
        pytest.skip("no CuPy, no device, or built without a GPU backend")
    jax = pytest.importorskip("jax")
    try:
        gpu = jax.devices("gpu")[0]
    except RuntimeError:
        pytest.skip("JAX has no GPU backend")
    x64 = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    with jax.default_device(gpu):
        yield jax
    jax.config.update("jax_enable_x64", x64)


def _on_gpu(x):
    return all(d.platform == "gpu" for d in x.devices())


def test_jax_in_and_out(jax_gpu, system):
    jnp = jax_gpu.numpy
    positions, cell, pbc = system
    r, c = jnp.asarray(positions), jnp.asarray(cell)
    result = device_neighbor_list().build_device(r, c, pbc, CUTOFF,
                                                 max_capacity=20000)
    i, j, S = (jnp.from_dlpack(result.get(q)) for q in "ijS")
    mask = jnp.from_dlpack(result.mask())
    assert all(map(_on_gpu, (r, i, j, S, mask)))

    @jax_gpu.jit
    def energy(r):
        d2 = ((r[j] - r[i] + S @ c)**2).sum(1)
        return jnp.where(mask, jnp.exp(-jnp.where(mask, d2, 0.0)), 0.0).sum()

    d = neighbour_list("d", positions=positions, cell=cell, pbc=pbc,
                       cutoff=CUTOFF)
    assert int(mask.sum()) == result.n_edges == len(d) > 0
    np.testing.assert_allclose(energy(r), np.exp(-d**2).sum(), rtol=1e-12)


def test_flag_inside_jit(jax_gpu, system):
    jnp = jax_gpu.numpy
    positions, cell, pbc = system
    r = jnp.asarray(positions)
    backend = device_neighbor_list()
    backend.build_device(r, cell, pbc, CUTOFF)
    branch = jax_gpu.jit(
        lambda flag: jax_gpu.lax.cond(flag[0] != 0, lambda: 1, lambda: 0))
    for shift, expected in ((0.0, 0), (0.29, 0), (0.31, 1), (np.nan, 1)):
        flag = jnp.from_dlpack(
            backend.needs_rebuild(r.at[-1, 2].add(shift), skin=0.3))
        assert _on_gpu(flag) and int(branch(flag)) == expected


def test_reference_survives_reuse_of_memory(jax_gpu, system):
    """JAX may reuse the memory of the positions after the build."""
    jnp = jax_gpu.numpy
    positions, cell, pbc = system
    move = jax_gpu.jit(lambda r: r + 0.1, donate_argnums=0)
    backend = device_neighbor_list()
    for k in range(50):
        r = jnp.asarray(positions) + k
        backend.build_device(r, cell, pbc, CUTOFF)
        r = move(r)
        assert not backend.needs_rebuild(r, skin=0.3)
        r = move(r)
        assert backend.needs_rebuild(r, skin=0.3)
