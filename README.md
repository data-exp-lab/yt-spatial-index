# yt-spatial-index

A single-level Roaring-bitmap particle index for yt: which chunks does this
selector touch, per particle type? It is meant to replace yt's two-level
(coarse + refined) EWAH index (`ParticleBitmap`).

**Status:** working prototype (`src/lib.rs`, ~480 lines). The API in
`tests/test_api.py` is the target; every test fails against the prototype
today. 

## Development

```
source $SOMEPLACE/.venv/bin/activate   # yt venv (Python 3.12, maturin 1.16)
maturin develop --release        # build and install into the venv
pytest tests                     # target-API tests (Python)
cargo test                       # Rust unit tests (none yet)
```

Run anything large under a memory cap; order 10 with big kernels or selectors
can use a lot of memory, and an uncapped run took the machine down once:

```
systemd-run --user --scope --quiet -p MemoryMax=8G -p MemorySwapMax=0 -- <cmd>
```

## Design in one paragraph

One Morton key space at order N ≤ 10 (30-bit keys, so 32-bit Roaring), in
yt's bit order (`spread(x)<<2 | spread(y)<<1 | spread(z)`; checked against
`yt.utilities.lib.geometry_utils.get_morton_indices`). A cell at level l is the
contiguous key range `[m << 3(N−l), (m+1) << 3(N−l))`, so a coarse cell, a fine
cell and a whole octant are all just runs of keys. The index stores one
bitmap per (chunk, ptype) for positions, plus one per (chunk, SPH ptype) for
kernels (aligned blocks two levels finer than the kernel's own size).
Coarsening replaces fine detail with a large block wherever one chunk is the
only owner of a region. A query is also a set of key ranges (an octree
descent with a node budget), and each chunk is tested with an intersection.

Order 10 is a hard ceiling: Roaring does not compress above its 2^16-key
containers, so a whole-box block costs 226 KB at N=10, 14 MB at N=12 and
~7 GB at N=15.

## Target API

```python
class Index:
    def __init__(self, left_edge, right_edge, periodic,           # domain in code units
                 order=10, kernel_order=10, kernel_extra=2): ...  # kernel_order capped at order
    order: int; kernel_order: int; kernel_extra: int
    left_edge: ndarray; right_edge: ndarray; periodic: tuple[bool, bool, bool]
    ptypes: list[str]; nchunks: int

    # build: one pass, any order, GIL released
    def add(self, chunk: int, ptype: str, pos, hsml=None): ...   # (n,3) f32/f64; adding again = union
    def merge(self, other: "Index"): ...                         # MPI: union of per-rank builds
    def finalize(self, coarsen_level: int | None = 6): ...       # None = no coarsening; read-only after

    # query (only after finalize)
    def select_ranges(self, ranges, ptypes=None) -> Selection: ...   # (m,2) uint64 [start, end)
    def select_sphere(self, center, radius, ptypes=None) -> Selection: ...
    def select_box(self, lo, hi, ptypes=None) -> Selection: ...

    # persistence: versioned and self-validating
    def to_bytes(self, dataset_hash: str) -> bytes: ...
    @staticmethod
    def from_bytes(data, dataset_hash, nchunks) -> "Index | None": ...  # None if stale or corrupt

    def keys(self, chunk, ptype, kernel=False) -> ndarray: ...   # uint32, for tests and debugging
    def stats(self) -> dict: ...   # units_primary, units_kernel, serialized_bytes, containers

class Selection:
    primary: dict[str, ndarray]   # ptype -> sorted uint32 chunk ids with particles inside
    kernel:  dict[str, ndarray]   # ptype -> chunk ids whose kernels reach inside
    def chunk_types(self) -> dict[int, frozenset[str]]: ...   # chunk -> ptypes to read
```

Decisions:
- **No ghost-zone (`ngz`) selection** (decided 2026-12-03). Nothing in yt calls
  `identify_data_files(..., ngz)`. SPH kernels are covered by the kernel sets.
- Selections are conservative: never a missed chunk, extra chunks allowed.
- Generic yt selectors go through `select_ranges`. The adapter that walks an
  implicit octree with `SelectorObject.select_bbox_edge` lives in yt, in
  Cython, because that function is Cython-only.
- `to_bytes` is deterministic: the same data gives the same bytes, however the
  index was built (one process or merged).

## Tests

`tests/test_api.py` (63 tests) builds synthetic Gaussian-blob chunks in a
[-50, 50)^3 domain and checks against brute-force ground truth
(`tests/conftest.py`):

| Area | What must hold |
|---|---|
| Construction | Domain in code units; order ≤ 10; kernel order capped at order |
| Building | String ptypes; f32 and f64; shape errors; no add after finalize, no select before; repeated add is a union; empty arrays |
| Correctness | No false negatives for spheres (4 radii, 18 centres), boxes, a slab, the whole domain; uncoarsened and coarsened |
| Precision | A small sphere on a well-separated blob selects exactly that chunk; `ptypes=` filters |
| Periodicity | Periodic spheres and kernels wrap; non-periodic ones don't |
| Kernels | A kernel reaching in is in `kernel`, not `primary`; `chunk_types()` merges both |
| `select_ranges` | Full range, single keys, bad input, agreement with `select_box` on aligned cells, Morton order equals yt's |
| Coarsening | Smaller output, every original key still covered, claimed blocks exclusive among chunks of a type |
| Merge | Merged build is byte-identical to a single build; mismatched parameters rejected |
| Persistence | Round trip keeps selections, ptypes, domain and parameters; wrong hash or chunk count → None; truncated, old-format or garbage bytes → None (no panic); unfinalized index can't be saved |
| Introspection | `stats()` keys; selection arrays are sorted uint32 |

The tests were checked against a throwaway Python wrapper around the
prototype (`YSI_MODULE=<module> pytest tests` runs them against any module).
With that wrapper, all pass except `test_nonperiodic_kernels_do_not_wrap`.
Prototype behaviour the tests will catch:
- Kernels always wrap periodically, even in non-periodic domains.
- `deserialize` panics (`PanicException`) on truncated input instead of
  returning an error (`src/lib.rs`, slice indexing in `deserialize`).

Not covered by tests yet: build and finalize peak memory (see below), thread
safety of `add`, and real-data regression (use the harness).

## Work list

1. Move pyo3/numpy from 0.25 to the current release.
2. Constructor takes the domain; normalize inside (f32 and f64 input), so yt
   need not make float64 copies.
3. String ptypes, stored in the file.
4. `finalize` with **streaming coarsening**: today `coarsen()` holds per-level
   prefix bitmaps for every chunk at once (+516 MB on big_gadget at order 10).
   Coarsen one level at a time and free each level's prefixes.
5. Non-periodic kernel cover (respect `periodic` per axis).
6. `select_ranges`, `Selection`, `ptypes=` filter, `keys()`.
   Rename "ghost" to "kernel" in `lib.rs` (`ghost` map, `ghost_order`, the
   second dict `select` returns): it means SPH kernel coverage, not yt's
   `ngz` ghost zones, which this index does not support.
7. `merge`.
8. New file format: magic + version, domain, orders, ptype names, dataset
   hash, chunk count; `from_bytes` returns None on any mismatch or corruption.
9. Rust unit tests for Morton keys, kernel cover and coarsening.
10. Wheels (abi3; Linux x86_64/aarch64, macOS Intel/Arm, Windows) and CI.

yt side, separately: an index protocol in `particle_geometry_handler.py` that
`ParticleBitmap` also satisfies (yt runs the read loop `passes` times: EWAH 2,
Roaring 1), the Cython `select_bbox_edge` adapter, per-type chunk planning
and reads, and the new cache extension in the Gadget/Gizmo/OWLS file
detection.
