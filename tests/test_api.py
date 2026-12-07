"""Target API for the single-level index (see README.md, "Target API").

These tests describe what yt needs. Most fail against the prototype, which
takes normalized positions, integer ptypes and returns raw dicts. Run with
    maturin develop --release && pytest tests
"""
import numpy as np
import pytest

from conftest import LEFT, RIGHT, Dataset, as_set, contains, new_index

ORDER_KEYS = 2 ** 30  # Morton keys at order 10


# ---------------------------------------------------------------- construction
def test_constructor_takes_domain(ysi):
    ix = ysi.Index(LEFT, RIGHT, (True, True, True), order=10, kernel_order=10, kernel_extra=2)
    assert ix.order == 10
    assert ix.kernel_order == 10
    np.testing.assert_array_equal(ix.left_edge, LEFT)
    np.testing.assert_array_equal(ix.right_edge, RIGHT)
    assert tuple(ix.periodic) == (True, True, True)


def test_order_above_10_is_rejected(ysi):
    with pytest.raises(ValueError):
        ysi.Index(LEFT, RIGHT, (True,) * 3, order=11)


def test_kernel_order_is_capped_at_order(ysi):
    ix = ysi.Index(LEFT, RIGHT, (True,) * 3, order=8, kernel_order=10)
    assert ix.kernel_order == 8


# ---------------------------------------------------------------- building
def test_add_accepts_string_ptypes_and_code_units(ysi, ds):
    ix = ds.build(new_index(ysi, ds))
    ix.finalize()
    assert set(ix.ptypes) == {"dm", "gas"}
    assert ix.nchunks == len(ds.chunks)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_add_accepts_float32_and_float64(ysi, ds, dtype):
    ix = ds.build(new_index(ysi, ds), dtype=dtype)
    ix.finalize()
    c = ds.centres[0]
    sel = ix.select_sphere(c, 1.0)
    assert 0 in as_set(sel.primary["dm"])


def test_add_rejects_bad_shapes(ysi):
    ix = new_index(ysi)
    with pytest.raises(ValueError):
        ix.add(0, "dm", np.zeros((10, 2)))
    with pytest.raises(ValueError):
        ix.add(0, "gas", np.zeros((10, 3)), np.ones(9))


def test_add_after_finalize_raises(ysi, ds):
    ix = ds.build(new_index(ysi, ds), chunks=[0])
    ix.finalize()
    with pytest.raises(RuntimeError):
        ds.build(ix, chunks=[1])


def test_select_before_finalize_raises(ysi, ds):
    ix = ds.build(new_index(ysi, ds), chunks=[0])
    with pytest.raises(RuntimeError):
        ix.select_sphere(ds.centres[0], 1.0)


def test_adding_a_chunk_twice_is_a_union(ysi, ds):
    d = ds.chunks[0]
    a = new_index(ysi, ds)
    a.add(0, "dm", d["dm"][:2000]); a.add(0, "dm", d["dm"][2000:])
    b = new_index(ysi, ds)
    b.add(0, "dm", d["dm"])
    a.finalize(coarsen_level=None); b.finalize(coarsen_level=None)
    np.testing.assert_array_equal(a.keys(0, "dm"), b.keys(0, "dm"))


def test_empty_arrays_are_fine(ysi):
    ix = new_index(ysi)
    ix.add(0, "dm", np.zeros((0, 3)))
    ix.add(0, "gas", np.zeros((0, 3)), np.zeros(0))
    ix.finalize()
    sel = ix.select_box(LEFT, RIGHT)
    assert as_set(sel.primary.get("dm", [])) == set()


# ---------------------------------------------------------------- selection: correctness
def _check(sel, prim, kern):
    for pt in ("dm", "gas"):
        got = as_set(sel.primary.get(pt, []))
        assert prim[pt] <= got, f"{pt}: missed chunks {sorted(prim[pt] - got)}"
    got = as_set(sel.kernel.get("gas", []))
    assert kern <= got, f"gas kernels: missed chunks {sorted(kern - got)}"


@pytest.fixture(scope="module", params=[None, 6], ids=["uncoarsened", "coarsened"])
def built(request, ysi, ds):
    ix = ds.build(new_index(ysi, ds))
    ix.finalize(coarsen_level=request.param)
    return ix


@pytest.mark.parametrize("radius", [0.3, 2.0, 10.0, 40.0])
def test_sphere_no_false_negatives(built, ds, radius):
    rng = np.random.default_rng(1)
    for centre in list(ds.centres) + list(LEFT + (RIGHT - LEFT) * rng.random((10, 3))):
        _check(built.select_sphere(centre, radius), *ds.truth_sphere(centre, radius))


def test_box_no_false_negatives(built, ds):
    rng = np.random.default_rng(2)
    for _ in range(20):
        a, b = LEFT + (RIGHT - LEFT) * rng.random((2, 3))
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        _check(built.select_box(lo, hi), *ds.truth_box(lo, hi))


def test_slab_no_false_negatives(built, ds):
    lo, hi = LEFT.copy(), RIGHT.copy()
    lo[0], hi[0] = -1.0, 1.0
    _check(built.select_box(lo, hi), *ds.truth_box(lo, hi))


def test_whole_domain_selects_everything(built, ds):
    sel = built.select_box(LEFT, RIGHT)
    for pt in ("dm", "gas"):
        assert as_set(sel.primary[pt]) == set(ds.chunks)


# ---------------------------------------------------------------- selection: precision
def test_small_sphere_selects_only_its_blob(ysi):
    """Well-separated blobs: a small sphere at a blob centre must not pull in
    chunks whose particles are far away (the index must not be trivially
    conservative)."""
    sep = Dataset(nchunks=8, spread=1.0, hsml=(0.05, 0.2), seed=3)
    ix = sep.build(new_index(ysi, sep))
    ix.finalize()
    for c, centre in enumerate(sep.centres):
        prim, _ = sep.truth_sphere(centre, 0.5)
        sel = ix.select_sphere(centre, 0.5)
        assert as_set(sel.primary["dm"]) == prim["dm"] == {c}


def test_ptypes_filter(built, ds):
    sel = built.select_sphere(ds.centres[0], 2.0, ptypes=["dm"])
    assert set(sel.primary) == {"dm"}
    assert not sel.kernel.get("gas")


# ---------------------------------------------------------------- periodicity
def test_periodic_sphere_wraps(ysi):
    ix = new_index(ysi, periodic=True)
    ix.add(0, "dm", np.array([[49.5, 0.0, 0.0]]))      # near the +x face
    ix.add(1, "dm", np.array([[0.0, 0.0, 0.0]]))
    ix.finalize()
    sel = ix.select_sphere([-49.5, 0.0, 0.0], 2.0)      # near the -x face
    assert as_set(sel.primary["dm"]) == {0}


def test_nonperiodic_sphere_does_not_wrap(ysi):
    ix = new_index(ysi, periodic=False)
    ix.add(0, "dm", np.array([[49.5, 0.0, 0.0]]))
    ix.finalize()
    sel = ix.select_sphere([-49.5, 0.0, 0.0], 2.0)
    assert as_set(sel.primary.get("dm", [])) == set()


def test_nonperiodic_kernels_do_not_wrap(ysi):
    ix = new_index(ysi, periodic=False)
    ix.add(0, "gas", np.array([[49.0, 0.0, 0.0]]), np.array([3.0]))
    ix.finalize()
    sel = ix.select_sphere([-49.5, 0.0, 0.0], 1.0)
    assert as_set(sel.kernel.get("gas", [])) == set()


def test_periodic_kernels_wrap(ysi):
    ix = new_index(ysi, periodic=True)
    ix.add(0, "gas", np.array([[49.0, 0.0, 0.0]]), np.array([3.0]))
    ix.finalize()
    sel = ix.select_sphere([-49.5, 0.0, 0.0], 1.0)
    assert as_set(sel.kernel["gas"]) == {0}


# ---------------------------------------------------------------- kernel sets
def test_kernel_reaching_in_is_not_primary(ysi):
    ix = new_index(ysi)
    ix.add(0, "gas", np.array([[10.0, 0.0, 0.0]]), np.array([4.0]))
    ix.finalize()
    sel = ix.select_sphere([5.0, 0.0, 0.0], 2.0)        # particle outside, kernel reaches in
    assert as_set(sel.primary.get("gas", [])) == set()
    assert as_set(sel.kernel["gas"]) == {0}


def test_chunk_types_combines_primary_and_kernel(ysi):
    ix = new_index(ysi)
    ix.add(0, "dm", np.array([[0.0, 0.0, 0.0]]))
    ix.add(1, "gas", np.array([[3.0, 0.0, 0.0]]), np.array([2.5]))
    ix.add(2, "dm", np.array([[30.0, 30.0, 30.0]]))
    ix.finalize()
    ct = ix.select_sphere([0.0, 0.0, 0.0], 1.0).chunk_types()
    assert ct == {0: frozenset({"dm"}), 1: frozenset({"gas"})}


# ---------------------------------------------------------------- select_ranges (generic selectors)
def test_select_ranges_full_range(built, ds):
    sel = built.select_ranges(np.array([[0, ORDER_KEYS]], dtype=np.uint64))
    assert as_set(sel.primary["dm"]) == set(ds.chunks)


def test_select_ranges_single_key(ysi, ds):
    ix = ds.build(new_index(ysi, ds))
    ix.finalize(coarsen_level=None)
    for c in ds.chunks:
        k = int(ix.keys(c, "dm")[0])
        sel = ix.select_ranges(np.array([[k, k + 1]], dtype=np.uint64))
        assert c in as_set(sel.primary["dm"])


def test_select_ranges_rejects_bad_input(built):
    with pytest.raises(ValueError):
        built.select_ranges(np.array([[5, 3]], dtype=np.uint64))         # end < start
    with pytest.raises(ValueError):
        built.select_ranges(np.array([[0, ORDER_KEYS + 1]], dtype=np.uint64))


def test_select_ranges_matches_select_box_for_aligned_cell(ysi, ds):
    """An aligned level-3 cell is one contiguous key range; both entry points
    must agree on it."""
    ix = ds.build(new_index(ysi, ds))
    ix.finalize()
    w = (RIGHT - LEFT) / 8
    for m in range(0, 512, 37):
        x, y, z = _demorton3(m)
        lo = LEFT + w * np.array([x, y, z]); hi = lo + w
        shift = 3 * (10 - 3)
        a = ix.select_ranges(np.array([[m << shift, (m + 1) << shift]], dtype=np.uint64))
        b = ix.select_box(lo, hi)
        # the key range is exact; a box may also touch neighbours on its faces
        assert as_set(a.primary.get("dm", [])) <= as_set(b.primary.get("dm", []))


def _demorton3(m):
    x = y = z = 0
    for i in range(3):
        x |= ((m >> (3 * i + 2)) & 1) << i
        y |= ((m >> (3 * i + 1)) & 1) << i
        z |= ((m >> (3 * i)) & 1) << i
    return x, y, z


def test_morton_order_matches_yt(ysi):
    geom = pytest.importorskip("yt.utilities.lib.geometry_utils")
    ix = new_index(ysi)
    rng = np.random.default_rng(4)
    p = LEFT + (RIGHT - LEFT) * rng.random((1000, 3))
    ix.add(0, "dm", p)
    ix.finalize(coarsen_level=None)
    ind = ((p - LEFT) / (RIGHT - LEFT) * 2 ** 10).astype(np.uint64)
    expect = np.unique(geom.get_morton_indices(ind))
    np.testing.assert_array_equal(np.asarray(ix.keys(0, "dm"), dtype=np.uint64), expect)


# ---------------------------------------------------------------- coarsening
def test_coarsening_shrinks_and_stays_conservative(ysi, ds):
    a = ds.build(new_index(ysi, ds)); a.finalize(coarsen_level=None)
    b = ds.build(new_index(ysi, ds)); b.finalize(coarsen_level=6)
    assert len(b.to_bytes("h")) < len(a.to_bytes("h"))
    for c in ds.chunks:  # every original key is still covered
        assert contains(b.keys(c, "dm"), a.keys(c, "dm")).all()


def test_coarsening_keeps_chunks_of_a_type_disjoint_where_they_were(ysi):
    """Coarsened blocks must be exclusive: a block that one chunk claims holds
    no key of another chunk of the same type."""
    sep = Dataset(nchunks=6, spread=2.0, seed=5)
    a = sep.build(new_index(ysi, sep)); a.finalize(coarsen_level=None)
    b = sep.build(new_index(ysi, sep)); b.finalize(coarsen_level=6)
    fine = {c: a.keys(c, "dm") for c in sep.chunks}  # a few thousand keys each
    for c in sep.chunks:
        coarse = b.keys(c, "dm")  # millions of keys: whole level-6 blocks
        for o in sep.chunks:
            if o != c:
                # a key of chunk o inside c's coarsened set must already have
                # been one of c's own keys
                assert not (contains(coarse, fine[o]) & ~contains(fine[c], fine[o])).any()


# ---------------------------------------------------------------- merge (MPI builds)
def test_merge_equals_single_build(ysi, ds):
    whole = ds.build(new_index(ysi, ds)); whole.finalize()
    a = ds.build(new_index(ysi, ds), chunks=[0, 1, 2, 3])
    b = ds.build(new_index(ysi, ds), chunks=[4, 5, 6, 7])
    a.merge(b); a.finalize()
    assert a.to_bytes("h") == whole.to_bytes("h")


def test_merge_rejects_mismatched_parameters(ysi, ds):
    a = new_index(ysi, ds, order=10)
    b = new_index(ysi, ds, order=9)
    with pytest.raises(ValueError):
        a.merge(b)


# ---------------------------------------------------------------- persistence
def test_round_trip(ysi, built, ds):
    blob = built.to_bytes("abc123")
    back = ysi.Index.from_bytes(blob, "abc123", len(ds.chunks))
    assert back is not None
    assert set(back.ptypes) == {"dm", "gas"}
    for centre in ds.centres:
        x, y = built.select_sphere(centre, 2.0), back.select_sphere(centre, 2.0)
        assert x.chunk_types() == y.chunk_types()


def test_round_trip_keeps_domain_and_parameters(ysi, ds):
    ix = ds.build(new_index(ysi, ds, periodic=False, order=9, kernel_order=8, kernel_extra=1))
    ix.finalize()
    back = ysi.Index.from_bytes(ix.to_bytes("h"), "h", len(ds.chunks))
    assert (back.order, back.kernel_order, back.kernel_extra) == (9, 8, 1)
    np.testing.assert_array_equal(back.left_edge, ds.left)
    assert tuple(back.periodic) == (False,) * 3


@pytest.mark.parametrize("hash_, nchunks", [("other", 8), ("abc123", 7)])
def test_stale_cache_returns_none(ysi, built, hash_, nchunks):
    assert ysi.Index.from_bytes(built.to_bytes("abc123"), hash_, nchunks) is None


@pytest.mark.parametrize("mangle", [
    lambda b: b[:len(b) // 2],                 # truncated
    lambda b: b"YTSI0001" + b[8:],             # prototype's format version
    lambda b: b"\x00" * len(b),                # garbage
])
def test_corrupt_cache_returns_none(ysi, built, mangle):
    assert ysi.Index.from_bytes(mangle(built.to_bytes("abc123")), "abc123", 8) is None


def test_unfinalized_index_cannot_be_saved(ysi, ds):
    ix = ds.build(new_index(ysi, ds), chunks=[0])
    with pytest.raises(RuntimeError):
        ix.to_bytes("h")


# ---------------------------------------------------------------- introspection
def test_stats(built):
    s = built.stats()
    for k in ("units_primary", "units_kernel", "serialized_bytes", "containers"):
        assert k in s


def test_selection_arrays_are_sorted_uint32(built, ds):
    sel = built.select_box(LEFT, RIGHT)
    for arr in list(sel.primary.values()) + list(sel.kernel.values()):
        arr = np.asarray(arr)
        assert arr.dtype == np.uint32
        assert (np.diff(arr.astype(np.int64)) > 0).all()
