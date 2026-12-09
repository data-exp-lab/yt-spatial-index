# yt-spatial-index

A spatial index for particle datasets, written in Rust with Python
bindings. Given a region of space, it tells you which chunks of a dataset
(files, or pieces of files) can have particles there, separately for each
particle type. It's being written as a replacement for yt's two-level EWAH
index (`ParticleBitmap`), but has no dependency on yt.

This is an early release. The API and the file format may still change
before 1.0.

## Installing

```
pip install yt-spatial-index
```

Wheels are built for Linux (x86_64, aarch64), macOS (Intel and Apple
silicon) and Windows (x86_64), for Python 3.10 and later. Building from
source needs a Rust toolchain.

## Example

```python
import numpy as np
import yt_spatial_index as ysi

ix = ysi.Index(left_edge=[0, 0, 0], right_edge=[100, 100, 100],
               periodic=[True, True, True])

rng = np.random.default_rng(0)
centres = [[20, 20, 20], [25, 22, 18], [70, 70, 70], [98, 50, 50]]
for chunk, c in enumerate(centres):
    pos = (c + rng.normal(0, 2, (1000, 3))) % 100
    ix.add(chunk, "dm", pos)
    ix.add(chunk, "gas", pos, hsml=np.full(len(pos), 0.5))
ix.finalize()

sel = ix.select_sphere([22, 21, 19], 5.0)
sel.primary         # {'dm': array([0, 1]), 'gas': array([0, 1])}
sel.chunk_types()   # {0: frozenset({'dm', 'gas'}), 1: frozenset({'dm', 'gas'})}

# boxes and spheres wrap across periodic boundaries
ix.select_box([-5, 45, 45], [5, 55, 55]).primary   # chunk 3, centred at x = 98

# save and reload; None means the cache doesn't match the dataset
data = ix.to_bytes("my-dataset-hash")
ysi.Index.from_bytes(data, "my-dataset-hash", 4)   # an Index
ysi.Index.from_bytes(data, "changed", 4)           # None
```

## API

`Index(left_edge, right_edge, periodic, order=10, kernel_order=10, kernel_extra=2)`
creates an empty index over a domain, in whatever units your positions use.

Building:

- `add(chunk, ptype, pos, hsml=None)` adds an `(n, 3)` float32 or float64
  array of positions for one chunk and particle type. Adding to the same
  chunk and type again takes the union. Passing smoothing lengths also
  records where each particle's kernel reaches.
- `to_partial_bytes()` / `Index.from_partial_bytes(data)` and `merge(other)`
  let separate processes each build part of the index and combine them.
- `finalize(coarsen_level=6)` makes the index read-only. By default it also
  coarsens it (see below); `None` keeps it exact.

Querying, after `finalize`:

- `select_sphere(center, radius, budget=4096, ptypes=None)`
- `select_box(left, right, budget=4096, ptypes=None)`
- `select_ranges(ranges, ptypes=None)`, for an `(n, 2)` uint64 array of
  half-open Morton key ranges, so that callers can do their own geometry.
- `select_callback(callback, selector, budget=4096, ptypes=None)`, for a
  region defined by a C function: `callback` is a PyCapsule named
  `"yt.select_bbox_edge"` holding
  `int f(void *selector, const double *lo, const double *hi)`, which returns
  0, 1 or 2 for a box [lo, hi] outside, inside or partly inside the region.
  `selector` is handed to `f` as its first argument. `f` is called from
  several threads at once without the GIL, so it must be thread-safe. This
  is how yt passes any of its selectors in.

Each returns a `Selection`. `primary` maps a particle type to the chunks
that may have particles of that type in the region, and `kernel` to the
chunks whose kernels may reach into it. `chunk_types()` gives, for each
chunk, the set of types worth reading. Selections are conservative: a chunk
may be included unnecessarily, but a chunk with particles in the region is
never left out. `budget` limits how finely a sphere or box is resolved;
larger values are slower and occasionally select fewer chunks.

Saving: `to_bytes(dataset_hash)` and
`Index.from_bytes(data, dataset_hash, nchunks)`. The hash is any string you
choose to identify the dataset, typically from file names, sizes and
modification times. `from_bytes` returns `None` if the hash or chunk count
differs, if the bytes come from a different format version, or if they are
corrupt; the caller then rebuilds.

Also: `keys(chunk, ptype, kernel=False)` returns a unit's Morton keys, and
`stats()` reports sizes. The getters `order`, `kernel_order`,
`kernel_extra`, `left_edge`, `right_edge`, `domain_width`, `periodic`,
`ptypes` and `nchunks` return what you'd expect.

## How it works

Space is divided into a single Morton-ordered grid of 2^order cells per
side (at most 2^10, so keys fit in 32 bits), using the same bit order as yt.
Every cell, at every level of refinement, is a contiguous range of keys.
Each (chunk, particle type) gets a Roaring bitmap of the cells its particles
occupy, and SPH types get a second bitmap covering their kernels.

A query turns the region into key ranges by walking an implicit octree, and
then checks each chunk's bitmap for an intersection.

Coarsening shrinks the index by replacing a chunk's fine cells with a
single large block wherever that chunk is the only one of its type in the
region. Where chunks of the same type overlap, the fine cells are kept, so
coarsening never makes chunks harder to tell apart than they are.

## Development

```
maturin develop --release    # build and install into the active environment
pytest tests                 # Python tests
cargo test --release         # Rust tests
```

Some tests compare saved bytes with checked-in files in `src/tests/golden/`,
so any change to the file format shows up. If a change is intended, bump
`FORMAT_VERSION` in `src/format.rs`, run `cargo bless` to regenerate the
files, and commit them.

Large indexes at order 10 can use a lot of memory while building; cap
memory when experimenting with big datasets.

Releases are built and published by `.github/workflows/release.yml` when a
`v*` tag is pushed. The version number is set in `Cargo.toml` only.

## Using it from yt

In progress. yt's selection routines export a capsule,
`bbox_edge_capsule`, that wraps a selector's `select_bbox_edge`, so any yt
selector can be passed to `select_callback`:

```python
from yt.geometry.selection_routines import bbox_edge_capsule

sel = ix.select_callback(bbox_edge_capsule, dobj.selector)
for chunk, ptypes in sel.chunk_types().items():
    ...  # read only these particle types from this chunk
```

Still to do on the yt side:

- caching the index (`to_bytes` / `from_bytes`) next to the dataset, and
  adding the new cache extension to the file detection in the Gadget, Gizmo
  and OWLS frontends;
- merging the per-process indexes (`to_partial_bytes` / `merge`) when the
  index is built in parallel.

## License

BSD 3-Clause; see `LICENSE`.
