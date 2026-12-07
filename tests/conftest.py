"""Synthetic datasets and brute-force ground truth for the target API.

Ground truth is computed directly from the particles: a chunk is *needed*
for a (selection, ptype) if one of its particles of that type lies inside the
selection (primary), or if one of its SPH particles' kernels (radius = hsml)
reaches into it (kernel). The index may return extra chunks, never fewer.
"""
import os

import numpy as np
import pytest

LEFT = np.array([-50.0, -50.0, -50.0])
RIGHT = np.array([50.0, 50.0, 50.0])
WIDTH = RIGHT - LEFT


class Dataset:
    """nchunks chunks, each a Gaussian blob of "dm" and "gas" particles around
    its own centre, in code units inside [LEFT, RIGHT)."""

    def __init__(self, nchunks=8, n=4000, spread=3.0, hsml=(0.2, 1.5), seed=0,
                 left=LEFT, right=RIGHT):
        rng = np.random.default_rng(seed)
        self.left, self.right = np.asarray(left, float), np.asarray(right, float)
        w = self.right - self.left
        self.centres = self.left + w * (0.15 + 0.7 * rng.random((nchunks, 3)))
        self.chunks = {}
        for c in range(nchunks):
            d = {}
            for pt in ("dm", "gas"):
                p = self.centres[c] + rng.normal(0, spread, (n, 3))
                d[pt] = np.clip(p, self.left, self.right - 1e-9 * w)
            d["hsml"] = rng.uniform(*hsml, n)
            self.chunks[c] = d

    def build(self, ix, chunks=None, dtype=np.float64):
        for c in (self.chunks if chunks is None else chunks):
            d = self.chunks[c]
            ix.add(c, "dm", d["dm"].astype(dtype))
            ix.add(c, "gas", d["gas"].astype(dtype), d["hsml"].astype(dtype))
        return ix

    # ---- ground truth -------------------------------------------------
    def _delta(self, p, c, periodic):
        d = p - c
        if periodic:
            w = self.right - self.left
            d = d - w * np.round(d / w)
        return d

    def truth_sphere(self, centre, radius, periodic=True):
        prim, kern = {"dm": set(), "gas": set()}, set()
        for c, d in self.chunks.items():
            for pt in ("dm", "gas"):
                r = np.linalg.norm(self._delta(d[pt], centre, periodic), axis=1)
                if (r < radius).any():
                    prim[pt].add(c)
            r = np.linalg.norm(self._delta(d["gas"], centre, periodic), axis=1)
            if (r < radius + d["hsml"]).any():
                kern.add(c)
        return prim, kern

    def truth_box(self, lo, hi):
        lo, hi = np.asarray(lo), np.asarray(hi)
        prim, kern = {"dm": set(), "gas": set()}, set()
        for c, d in self.chunks.items():
            for pt in ("dm", "gas"):
                if ((d[pt] >= lo) & (d[pt] < hi)).all(axis=1).any():
                    prim[pt].add(c)
            gap = np.maximum(np.maximum(lo - d["gas"], d["gas"] - hi), 0)
            if (np.linalg.norm(gap, axis=1) < d["hsml"]).any():
                kern.add(c)
        return prim, kern


@pytest.fixture(scope="session")
def ds():
    return Dataset()


@pytest.fixture(scope="session")
def ysi():
    # YSI_MODULE lets the suite run against another implementation of the API
    return pytest.importorskip(os.environ.get("YSI_MODULE", "yt_spatial_index"))


def new_index(ysi, ds=None, periodic=True, **kw):
    left = LEFT if ds is None else ds.left
    right = RIGHT if ds is None else ds.right
    return ysi.Index(left, right, (periodic,) * 3, **kw)


def as_set(a):
    return set(int(x) for x in np.asarray(a).ravel())


def contains(sorted_keys, x):
    """Boolean array: which of `x` are in `sorted_keys` (sorted, unique, as
    `keys()` returns). Binary search, so a huge `sorted_keys` is never
    re-sorted, unlike np.isin."""
    sorted_keys, x = np.asarray(sorted_keys), np.asarray(x)
    if len(sorted_keys) == 0:
        return np.zeros(len(x), dtype=bool)
    i = np.searchsorted(sorted_keys, x)
    return (i < len(sorted_keys)) & (sorted_keys[np.minimum(i, len(sorted_keys) - 1)] == x)
