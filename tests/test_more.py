"""More checks of the target API, beyond test_api.py: correctness on
non-cubic and non-periodic domains, input handling, and the exact meaning of
keys / merge / persistence / stats (TODO items 5-9).

Some of these fail until the matching TODO item lands; the docstring or
comment of each says which item it needs.
"""
import numpy as np
import pytest

from conftest import LEFT, RIGHT, Dataset, as_set, new_index

SLAB_LEFT = np.array([-150.0, 10.0, -60.0])      # 4:1:1, off-centre
SLAB_RIGHT = np.array([250.0, 110.0, 40.0])


def _check(sel, prim, kern, what=""):
    for pt in ("dm", "gas"):
        got = as_set(sel.primary.get(pt, []))
        assert prim[pt] <= got, f"{what} {pt}: missed {sorted(prim[pt] - got)}"
    got = as_set(sel.kernel.get("gas", []))
    assert kern <= got, f"{what} gas kernels: missed {sorted(kern - got)}"


# ================================================================ correctness
@pytest.fixture(scope="module")
def slab():
    return Dataset(nchunks=8, n=2000, spread=4.0, hsml=(0.2, 2.0), seed=11,
                   left=SLAB_LEFT, right=SLAB_RIGHT)


@pytest.fixture(scope="module", params=[(True, None), (True, 6), (False, None), (False, 6)],
                ids=["periodic", "periodic-coarsened", "nonperiodic", "nonperiodic-coarsened"])
def slab_built(request, ysi, slab):
    periodic, coarsen = request.param
    ix = slab.build(new_index(ysi, slab, periodic=periodic))
    ix.finalize(coarsen_level=coarsen)
    return ix, periodic


@pytest.mark.parametrize("radius", [0.5, 3.0, 15.0, 60.0])
def test_noncubic_spheres_never_miss(slab_built, slab, radius):
    ix, periodic = slab_built
    rng = np.random.default_rng(12)
    w = slab.right - slab.left
    centres = list(slab.centres) + list(slab.left + w * rng.random((8, 3)))
    # and some just outside the low x face, which wrap only if periodic
    centres += [np.array([slab.left[0] - 1.0, c[1], c[2]]) for c in slab.centres[:3]]
    for c in centres:
        _check(ix.select_sphere(c, radius),
               *slab.truth_sphere(c, radius, periodic=periodic), f"c={c} r={radius}")


def test_noncubic_boxes_never_miss(slab_built, slab):
    ix, _ = slab_built
    rng = np.random.default_rng(13)
    w = slab.right - slab.left
    for _ in range(25):
        a, b = slab.left + w * rng.random((2, 3))
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        _check(ix.select_box(lo, hi), *slab.truth_box(lo, hi), f"lo={lo} hi={hi}")


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_noncubic_thin_slabs_never_miss(slab_built, slab, axis):
    ix, _ = slab_built
    for x in np.linspace(0.1, 0.9, 5):
        lo, hi = slab.left.copy(), slab.right.copy()
        mid = slab.left[axis] + x * (slab.right[axis] - slab.left[axis])
        lo[axis], hi[axis] = mid - 0.5, mid + 0.5
        _check(ix.select_box(lo, hi), *slab.truth_box(lo, hi), f"axis {axis} at {mid}")


def test_noncubic_whole_domain_selects_everything(slab_built, slab):
    ix, _ = slab_built
    sel = ix.select_box(slab.left, slab.right)
    for pt in ("dm", "gas"):
        assert as_set(sel.primary[pt]) == set(slab.chunks)
    assert as_set(sel.kernel["gas"]) == set(slab.chunks)


def test_noncubic_small_sphere_selects_only_its_blob(ysi):
    """Precision on a 4:1:1 domain: per-axis normalization must not blur the
    short axes."""
    sep = Dataset(nchunks=8, spread=1.0, hsml=(0.05, 0.2), seed=14,
                  left=SLAB_LEFT, right=SLAB_RIGHT)
    ix = sep.build(new_index(ysi, sep))
    ix.finalize()
    for c, centre in enumerate(sep.centres):
        prim, _ = sep.truth_sphere(centre, 0.5)
        assert prim["dm"] == {c}
        assert as_set(ix.select_sphere(centre, 0.5).primary["dm"]) == {c}


def test_sphere_radius_is_isotropic_in_code_units(ysi):
    """One particle on a 4:1:1 domain; a sphere of the same radius must reach
    it the same way along x (long axis) and y (short axis)."""
    ix = ysi.Index(SLAB_LEFT, SLAB_RIGHT, (False,) * 3)
    p = (SLAB_LEFT + SLAB_RIGHT) / 2
    ix.add(0, "dm", p[None, :])
    ix.finalize(coarsen_level=None)
    for axis in (0, 1, 2):
        for dist, r, want in [(20.0, 25.0, True), (20.0, 2.0, False)]:
            c = p.copy()
            c[axis] += dist
            got = as_set(ix.select_sphere(c, r).primary.get("dm", []))
            assert (got == {0}) is want, f"axis {axis} dist {dist} r {r}"


def test_tiny_budget_never_misses(built, ds):
    for budget in (1, 8, 64):
        for c in ds.centres:
            _check(built.select_sphere(c, 5.0, budget=budget),
                   *ds.truth_sphere(c, 5.0), f"budget {budget}")


def _same(a, b):
    """Two Selections pick the same chunks for every ptype."""
    for x, y in ((a.primary, b.primary), (a.kernel, b.kernel)):
        assert set(x) == set(y)
        for pt in x:
            assert as_set(x[pt]) == as_set(y[pt]), pt


def test_default_budget_is_4096(ysi, built, ds):
    """4096 nodes: on the real datasets 3-6x faster than 65536 for at most a
    few more chunks (yt-chunking-notes/roaring/YT_MOCK.md, "Budget")."""
    for name in ("select_sphere", "select_box"):
        sig = getattr(ysi.Index, name).__text_signature__
        assert "budget=4096" in sig, f"{name}{sig}"
    for c in ds.centres:
        _same(built.select_sphere(c, 5.0), built.select_sphere(c, 5.0, budget=4096))
        lo, hi = np.asarray(c) - 4.0, np.asarray(c) + 4.0
        _same(built.select_box(list(lo), list(hi)), built.select_box(list(lo), list(hi), budget=4096))


def test_default_budget_never_misses(built, ds):
    for c in ds.centres:
        for r in (0.5, 5.0, 20.0):
            _check(built.select_sphere(c, r), *ds.truth_sphere(c, r), f"r {r}")


def test_morton_helper_is_private(ysi):
    """`morton_keys` became `_morton_keys` before the first release: a test
    helper, not public API."""
    assert hasattr(ysi, "_morton_keys")
    assert not hasattr(ysi, "morton_keys")


def test_select_ranges_never_misses_particle_keys(ysi, slab):
    """Each particle's own key (computed independently here, in yt bit
    order) finds its chunk."""
    ix = slab.build(new_index(ysi, slab))
    ix.finalize()
    for c, d in slab.chunks.items():
        k = _morton(slab, d["dm"][:20])
        ranges = np.stack([k, k + 1], axis=1).astype(np.uint64)
        assert c in as_set(ix.select_ranges(ranges).primary["dm"])


def _morton(ds, p, order=10):
    u = (p - ds.left) / (ds.right - ds.left)
    i = np.clip((u * 2**order).astype(np.int64), 0, 2**order - 1).astype(np.uint64)
    out = np.zeros(len(p), dtype=np.uint64)
    for b in range(order):
        for ax, shift in ((0, 2), (1, 1), (2, 0)):
            out |= ((i[:, ax] >> np.uint64(b)) & np.uint64(1)) << np.uint64(3 * b + shift)
    return out


@pytest.fixture(scope="module")
def built(ysi, ds):
    ix = ds.build(new_index(ysi, ds))
    ix.finalize()
    return ix


# ================================================================ input handling
def test_noncontiguous_and_fortran_arrays_are_accepted(ysi, ds):
    d = ds.chunks[0]
    variants = {
        "c": d["dm"],
        "fortran": np.asfortranarray(d["dm"]),
        "strided": np.repeat(d["dm"], 2, axis=0)[::2],
    }
    results = {}
    for name, pos in variants.items():
        ix = new_index(ysi, ds)
        ix.add(0, "dm", pos)
        ix.finalize(coarsen_level=None)
        results[name] = ix.select_sphere(ds.centres[0], 3.0).chunk_types()
    assert results["c"] == results["fortran"] == results["strided"] == {0: frozenset({"dm"})}


def test_float32_hsml_with_float64_positions(ysi, ds):
    d = ds.chunks[0]
    a = new_index(ysi, ds)
    a.add(0, "gas", d["gas"], d["hsml"].astype(np.float32))
    a.finalize()
    assert 0 in as_set(a.select_sphere(ds.centres[0], 1.0).kernel["gas"])


@pytest.mark.parametrize("pos", [
    np.zeros(30),                      # 1-d
    np.zeros((10, 3, 1)),              # 3-d
    np.zeros((10, 4)),                 # wrong width
    np.zeros((10, 3), dtype=np.int64),  # integers
], ids=["1d", "3d", "width4", "int64"])
def test_bad_positions_raise_cleanly(ysi, pos):
    ix = new_index(ysi)
    with pytest.raises((TypeError, ValueError)):
        ix.add(0, "dm", pos)
    # and the index is still usable afterwards
    ix.add(0, "dm", np.zeros((1, 3)))
    ix.finalize()


def test_bad_hsml_raises_and_adds_nothing(ysi):
    ix = new_index(ysi)
    with pytest.raises(ValueError):
        ix.add(0, "gas", np.zeros((5, 3)), np.ones(4))
    with pytest.raises((TypeError, ValueError)):
        ix.add(0, "gas", np.zeros((5, 3)), np.ones((5, 1)))
    assert ix.nchunks == 0
    assert ix.ptypes == []


def test_bad_ranges_raise(built):
    with pytest.raises(ValueError):
        built.select_ranges(np.zeros((3, 3), dtype=np.uint64))
    with pytest.raises((TypeError, ValueError)):
        built.select_ranges(np.zeros(4, dtype=np.uint64))


def test_empty_ranges_select_nothing(built):
    for r in (np.zeros((0, 2), dtype=np.uint64), np.array([[0, 0], [7, 7]], dtype=np.uint64)):
        sel = built.select_ranges(r)
        assert sel.primary == {} and sel.kernel == {}


@pytest.mark.parametrize("left,right", [
    ([0, 0, 0], [1, 0, 1]),             # zero width
    ([0, 0, 0], [1, 1, -1]),            # inverted
    ([np.nan, 0, 0], [1, 1, 1]),        # NaN
], ids=["zero", "inverted", "nan"])
def test_bad_edges_are_rejected(ysi, left, right):
    with pytest.raises(ValueError):
        ysi.Index(left, right, (True,) * 3)


def test_infinite_edges_are_rejected(ysi):
    """TODO 9: inf edges give an infinite width, so every normalized position
    is 0 or NaN."""
    with pytest.raises(ValueError):
        ysi.Index([0, 0, 0], [np.inf, 1, 1], (True,) * 3)


# ================================================================ state
def test_getters_are_the_same_before_and_after_finalize(ysi, ds):
    ix = ds.build(new_index(ysi, ds, periodic=False, order=9, kernel_order=7, kernel_extra=1))
    before = (ix.order, ix.kernel_order, ix.kernel_extra, tuple(ix.left_edge),
              tuple(ix.right_edge), tuple(ix.periodic), ix.ptypes, ix.nchunks)
    ix.finalize()
    after = (ix.order, ix.kernel_order, ix.kernel_extra, tuple(ix.left_edge),
             tuple(ix.right_edge), tuple(ix.periodic), ix.ptypes, ix.nchunks)
    assert before == after


def test_finalize_twice_raises_and_index_still_works(built, ds):
    with pytest.raises(RuntimeError):
        built.finalize()
    assert 0 in as_set(built.select_sphere(ds.centres[0], 1.0).primary["dm"])


def test_ptypes_are_sorted_and_nchunks_counts_empty_adds(ysi):
    ix = new_index(ysi)
    ix.add(4, "stars", np.zeros((1, 3)))
    ix.add(2, "dm", np.zeros((0, 3)))      # no particles, still a chunk
    ix.add(9, "gas", np.zeros((2, 3)), np.ones(2))
    assert ix.ptypes == ["dm", "gas", "stars"]
    assert ix.nchunks == 3
    ix.finalize()
    assert ix.nchunks == 3


def test_ptypes_filter_on_every_selector(built):
    for sel in (built.select_box(LEFT, RIGHT, ptypes=["gas"]),
                built.select_sphere([0, 0, 0], 40.0, ptypes=["gas"]),
                built.select_ranges(np.array([[0, 2**30]], dtype=np.uint64), ptypes=["gas"])):
        assert set(sel.primary) <= {"gas"}
        assert set(sel.kernel) <= {"gas"}
    for empty in ([], ["stars"]):
        sel = built.select_box(LEFT, RIGHT, ptypes=empty)
        assert sel.primary == {} and sel.kernel == {}


# ================================================================ Selection
def test_selection_public_surface(built):
    sel = built.select_box(LEFT, RIGHT)
    public = {a for a in dir(sel) if not a.startswith("_")}
    assert public == {"primary", "kernel", "chunk_types"}


def test_chunk_types_types(built):
    ct = built.select_box(LEFT, RIGHT).chunk_types()
    assert ct, "whole domain hits something"
    for c, ts in ct.items():
        assert type(c) is int
        assert type(ts) is frozenset and ts <= {"dm", "gas"}


def test_chunk_types_is_the_union_of_primary_and_kernel(built, ds):
    for c in ds.centres:
        sel = built.select_sphere(c, 4.0)
        want = {}
        for d in (sel.primary, sel.kernel):
            for t, chunks in d.items():
                for ch in chunks:
                    want.setdefault(int(ch), set()).add(t)
        assert sel.chunk_types() == {k: frozenset(v) for k, v in want.items()}


def test_selection_dicts_are_copies(built):
    sel = built.select_box(LEFT, RIGHT)
    p = sel.primary
    p["dm"][:] = 999
    p["bogus"] = np.zeros(1, dtype=np.uint32)
    assert "bogus" not in sel.primary
    assert 999 not in as_set(sel.primary["dm"])


# ================================================================ 5. keys
def test_keys_are_sorted_unique_uint32_in_range(ysi, ds):
    ix = ds.build(new_index(ysi, ds))
    ix.finalize(coarsen_level=None)
    for c in ds.chunks:
        for t, kernel in (("dm", False), ("gas", False), ("gas", True)):
            k = np.asarray(ix.keys(c, t, kernel=kernel))
            assert k.dtype == np.uint32 and k.ndim == 1 and len(k)
            assert (np.diff(k.astype(np.int64)) > 0).all()
            assert int(k[-1]) < 2**30


def test_keys_match_independently_computed_morton_keys(ysi, slab):
    ix = slab.build(new_index(ysi, slab))
    ix.finalize(coarsen_level=None)
    for c, d in slab.chunks.items():
        expect = np.unique(_morton(slab, d["dm"]))
        np.testing.assert_array_equal(np.asarray(ix.keys(c, "dm"), dtype=np.uint64), expect)


def test_keys_of_missing_units_are_empty(ysi, ds):
    ix = ds.build(new_index(ysi, ds), chunks=[0])
    ix.finalize()
    assert len(ix.keys(5, "dm")) == 0
    assert len(ix.keys(0, "stars")) == 0
    assert len(ix.keys(0, "dm", kernel=True)) == 0


def test_kernel_keys_contain_primary_keys(ysi, ds):
    ix = ds.build(new_index(ysi, ds))
    ix.finalize(coarsen_level=None)
    for c in ds.chunks:
        assert np.isin(ix.keys(c, "gas"), ix.keys(c, "gas", kernel=True)).all()


# ================================================================ 6. merge
def test_merge_leaves_other_usable(ysi, ds):
    a = ds.build(new_index(ysi, ds), chunks=[0, 1])
    b = ds.build(new_index(ysi, ds), chunks=[2, 3])
    assert a.merge(b) is None
    assert b.nchunks == 2
    ds.build(b, chunks=[4])
    b.finalize()
    assert a.nchunks == 4


def test_merge_overlapping_units_is_a_union(ysi, ds):
    d = ds.chunks[0]
    a, b, whole = new_index(ysi, ds), new_index(ysi, ds), new_index(ysi, ds)
    a.add(0, "gas", d["gas"][:1500], d["hsml"][:1500])
    b.add(0, "gas", d["gas"][1500:], d["hsml"][1500:])
    whole.add(0, "gas", d["gas"], d["hsml"])
    a.merge(b)
    a.finalize(coarsen_level=None)
    whole.finalize(coarsen_level=None)
    assert a.to_bytes("h") == whole.to_bytes("h")


@pytest.mark.parametrize("kw", [
    dict(order=9), dict(kernel_order=8), dict(kernel_extra=1),
    dict(left=LEFT - 1), dict(right=RIGHT + 1), dict(periodic=(True, False, True)),
], ids=lambda kw: next(iter(kw)))
def test_merge_rejects_each_mismatched_parameter(ysi, kw):
    base = dict(left=LEFT, right=RIGHT, periodic=(True,) * 3,
                order=10, kernel_order=10, kernel_extra=2)
    other = {**base, **kw}
    mk = lambda p: ysi.Index(p["left"], p["right"], p["periodic"], order=p["order"],
                             kernel_order=p["kernel_order"], kernel_extra=p["kernel_extra"])
    a, b = mk(base), mk(other)
    with pytest.raises(ValueError):
        a.merge(b)


def test_merge_with_finalized_side_raises(ysi, ds):
    a = ds.build(new_index(ysi, ds), chunks=[0])
    b = ds.build(new_index(ysi, ds), chunks=[1])
    b.finalize()
    with pytest.raises(RuntimeError):
        a.merge(b)
    with pytest.raises(RuntimeError):
        b.merge(a)


def test_merge_with_itself_raises(ysi, ds):
    a = ds.build(new_index(ysi, ds), chunks=[0])
    with pytest.raises(RuntimeError):
        a.merge(a)


# ================================================================ 7. persistence
def test_bytes_do_not_depend_on_add_order(ysi, ds):
    a = ds.build(new_index(ysi, ds), chunks=list(range(8)))
    b = ds.build(new_index(ysi, ds), chunks=[5, 2, 7, 0, 3, 6, 1, 4])
    a.finalize(); b.finalize()
    assert a.to_bytes("h") == b.to_bytes("h")


@pytest.mark.parametrize("h", ["", "ünïcødé", "x" * 1000])
def test_any_hash_round_trips(built, ds, h):
    back = type(built).from_bytes(built.to_bytes(h), h, len(ds.chunks))
    assert back is not None
    assert back.from_bytes(built.to_bytes(h), h + "!", len(ds.chunks)) is None


def test_loaded_index_is_finalized(ysi, built, ds):
    back = ysi.Index.from_bytes(built.to_bytes("h"), "h", len(ds.chunks))
    with pytest.raises(RuntimeError):
        back.add(99, "dm", np.zeros((1, 3)))
    with pytest.raises(RuntimeError):
        back.finalize()
    assert back.nchunks == len(ds.chunks)


def test_from_bytes_never_raises_on_bad_data(ysi, built, ds):
    good = built.to_bytes("h")
    rng = np.random.default_rng(15)
    blobs = [b"", b"YTSI0003", good + b"extra"]
    blobs += [good[:n] for n in rng.integers(0, len(good), 50)]
    blobs += [bytes(rng.integers(0, 256, n, dtype=np.uint8)) for n in (1, 10, 100, 10000)]
    for _ in range(50):
        m = bytearray(good)
        m[int(rng.integers(len(m)))] ^= 0xFF
        blobs.append(bytes(m))
    for b in blobs:
        out = ysi.Index.from_bytes(b, "h", len(ds.chunks))   # must not raise
        assert out is None or out.nchunks == len(ds.chunks)
    for b in blobs[:3 + 50]:   # empty, magic only, trailing bytes, truncations
        assert ysi.Index.from_bytes(b, "h", len(ds.chunks)) is None


def test_long_ptype_names_are_rejected(ysi):
    """TODO 7: names are stored with a one-byte length."""
    ix = new_index(ysi)
    ix.add(0, "p" * 255, np.zeros((1, 3)))
    with pytest.raises(ValueError):
        ix.add(1, "p" * 256, np.zeros((1, 3)))


def test_unicode_ptype_round_trips(ysi):
    ix = new_index(ysi)
    ix.add(0, "gäs", np.zeros((1, 3)))
    ix.add(1, "星", np.ones((1, 3)))
    ix.finalize()
    back = ysi.Index.from_bytes(ix.to_bytes("h"), "h", 2)
    assert back.ptypes == ["gäs", "星"]


# ================================================================ 8. stats
def test_stats_meanings(built, ds):
    s = built.stats()
    assert all(type(v) is int for v in s.values())
    assert s["units_primary"] == 2 * len(ds.chunks)       # dm and gas per chunk
    assert s["units_kernel"] == len(ds.chunks)            # gas only
    assert s["serialized_bytes"] == s["serialized_primary"] + s["serialized_kernel"]
    assert s["containers"] == s["containers_primary"] + s["containers_kernel"]
    assert s["serialized_bytes"] < len(built.to_bytes("h"))


def test_stats_before_finalize(ysi, ds):
    ix = ds.build(new_index(ysi, ds), chunks=[0, 1])
    s = ix.stats()
    assert s["units_primary"] == 4 and s["units_kernel"] == 2


def test_empty_index_stats_are_zero(ysi):
    s = new_index(ysi).stats()
    assert s["units_primary"] == s["units_kernel"] == 0
    assert s["serialized_bytes"] == s["containers"] == 0


# ================================================================ 9. constructor
def test_constructor_defaults_match_readme(ysi):
    ix = ysi.Index(LEFT, RIGHT, (True,) * 3)
    assert (ix.order, ix.kernel_order, ix.kernel_extra) == (10, 10, 2)
