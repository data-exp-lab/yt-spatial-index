"""select_callback: selection driven by a C callback in a PyCapsule.

yt passes a capsule named "yt.select_bbox_edge" holding
``int f(void *selector, const double *lo, const double *hi)`` (0 outside,
1 inside, 2 partial, node box in code units) together with the selector
object, which arrives in ``f`` as ``selector``. Here the C function is a
ctypes trampoline into Python, so any object with a ``classify(lo, hi)``
method can play the selector.
"""
import ctypes

import numpy as np
import pytest

from conftest import LEFT, RIGHT, as_set, new_index

NAME = b"yt.select_bbox_edge"  # must outlive every capsule made with it

BboxEdge = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
)

_capsule_new = ctypes.pythonapi.PyCapsule_New
_capsule_new.restype = ctypes.py_object
_capsule_new.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]


@BboxEdge
def _trampoline(sel, lo, hi):
    # `sel` is the selector's PyObject*; the caller keeps it alive
    obj = ctypes.cast(sel, ctypes.py_object).value
    return obj.classify(np.array(lo[:3]), np.array(hi[:3]))


def capsule(fn=_trampoline, name=NAME):
    return _capsule_new(ctypes.cast(fn, ctypes.c_void_p).value, name, None)


class BoxSelector:
    """A box in code units, classified like select_box (touching is outside)."""

    def __init__(self, lo, hi):
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)

    def classify(self, lo, hi):
        if ((hi <= self.lo) | (lo >= self.hi)).any():
            return 0
        if ((lo >= self.lo) & (hi <= self.hi)).all():
            return 1
        return 2


class Recorder:
    """Records every node box it is asked about; calls them all partial."""

    def __init__(self):
        self.seen = []

    def classify(self, lo, hi):
        self.seen.append((lo, hi))
        return 2


class Constant:
    def __init__(self, value):
        self.value = value

    def classify(self, lo, hi):
        return self.value


@pytest.fixture(scope="module", params=[None, 6], ids=["uncoarsened", "coarsened"])
def built(request, ysi, ds):
    ix = ds.build(new_index(ysi, ds, periodic=False))
    ix.finalize(coarsen_level=request.param)
    return ix


def _same(a, b):
    for x, y in ((a.primary, b.primary), (a.kernel, b.kernel)):
        assert x.keys() == y.keys()
        for k in x:
            np.testing.assert_array_equal(x[k], y[k])


def boxes(ds, n=12, seed=3):
    rng = np.random.default_rng(seed)
    out = [(c - 2.0, c + 3.0) for c in ds.centres]
    for _ in range(n):
        a, b = LEFT + (RIGHT - LEFT) * rng.random((2, 3))
        out.append((np.minimum(a, b), np.maximum(a, b)))
    return out


def test_box_callback_matches_select_box(built, ds):
    cap = capsule()
    for lo, hi in boxes(ds):
        got = built.select_callback(cap, BoxSelector(lo, hi), budget=512)
        _same(got, built.select_box(lo, hi, budget=512))


def test_box_callback_never_misses(built, ds):
    cap = capsule()
    for lo, hi in boxes(ds, seed=4):
        sel = built.select_callback(cap, BoxSelector(lo, hi), budget=512)
        prim, kern = ds.truth_box(lo, hi)
        for pt in ("dm", "gas"):
            assert prim[pt] <= as_set(sel.primary.get(pt, []))
        assert kern <= as_set(sel.kernel.get("gas", []))


def test_callback_gets_code_units(ysi, ds):
    # a non-cubic domain, so unit and code coordinates can't be confused
    left, right = np.array([-1.0, -2.0, 10.0]), np.array([1.0, 2.0, 16.0])
    ix = ysi.Index(left, right, (False,) * 3)
    ix.add(0, "dm", np.array([[0.0, 0.0, 13.0]]))
    ix.finalize()
    rec = Recorder()
    ix.select_callback(capsule(), rec, budget=64)
    assert len(rec.seen) == 1 + 8 + 64  # levels 0..2, then the budget stops it
    los, his = (np.array(x) for x in zip(*rec.seen))
    assert any((lo == left).all() and (hi == right).all() for lo, hi in rec.seen)
    assert (los >= left).all() and (his <= right).all() and (los < his).all()


def test_all_outside_and_all_inside(built, ds):
    cap = capsule()
    none = built.select_callback(cap, Constant(0))
    assert not none.primary and not none.kernel
    _same(built.select_callback(cap, Constant(1)), built.select_box(LEFT, RIGHT))


def test_ptypes(built):
    sel = built.select_callback(capsule(), Constant(1), ptypes=["dm"])
    assert list(sel.primary) == ["dm"]
    assert not sel.kernel


def test_wrong_capsule_name_is_rejected(built):
    with pytest.raises(ValueError):
        built.select_callback(capsule(name=b"something.else"), Constant(1))


def test_non_capsule_is_rejected(built):
    with pytest.raises(TypeError):
        built.select_callback(_trampoline, Constant(1))


def test_select_before_finalize_raises(ysi, ds):
    ix = ds.build(new_index(ysi, ds), chunks=[0])
    with pytest.raises(RuntimeError):
        ix.select_callback(capsule(), Constant(1))
