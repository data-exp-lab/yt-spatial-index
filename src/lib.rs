//! Single-level Morton/Roaring particle index for yt.
//!
//! Key space: one Morton key at order N <= 10 (30 bits, so 32-bit Roaring),
//! yt bit order: spread(x)<<2 | spread(y)<<1 | spread(z). A cell at level
//! l <= N with code m covers keys [m << 3(N-l), (m+1) << 3(N-l)).
//!
//! Units are (chunk, ptype). Each unit has a *primary* set (cells holding its
//! particles) and, for SPH types, a *kernel* set (cells its kernels reach).
//! Positions and smoothing lengths are in code units, inside the domain given
//! by left_edge, right_edge and periodic.
//!
//! Lifecycle: build with `add` (possibly in several processes, combined with
//! `to_partial_bytes` / `from_partial_bytes` and `merge`), then `finalize`,
//! which by default also coarsens the primary sets (`coarsen_level=6`; `None`
//! keeps them exact). A finalized index answers `select_box`,
//! `select_sphere` and `select_ranges`, and is saved with `to_bytes` and
//! loaded with `from_bytes`, which returns `None` if the bytes are stale or
//! corrupt.

use std::collections::{BTreeMap, BTreeSet};

use crate::error::Error;
use crate::index::{Builder, Finalized, Hits};
use crate::morton::{cell, morton};
use numpy::ndarray::ArrayView2;
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyCapsule, PyCapsuleMethods, PyDict, PyFrozenSet};
use std::ffi::{c_int, c_void};

mod coarsen;
mod error;
mod format;
mod index;
mod kernel;
mod morton;
mod select;

enum State {
    Building(Builder),
    Ready(Finalized),
    Empty,
}

// This is a callback type so that we can pass a Cython selector capsule to this
// code.  This is constructed in yt's selection_routines.pyx.
pub(crate) type BboxEdge = unsafe extern "C" fn(*mut c_void, *const f64, *const f64) -> c_int;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Ctx(pub *mut c_void);
unsafe impl Send for Ctx {}
unsafe impl Sync for Ctx {}

impl Ctx {
    #[inline]
    pub(crate) fn ptr(self) -> *mut c_void {
        self.0
    }
}

#[pyclass(name = "Index")]
struct PyIndex {
    state: State,
}

// No methods are exposed from this sections
impl PyIndex {
    fn building(&mut self) -> PyResult<&mut Builder> {
        match &mut self.state {
            State::Building(ix) => Ok(ix),
            State::Ready(_) => Err(PyRuntimeError::new_err(
                "Index is finalized; cannot add more units",
            )),
            State::Empty => Err(PyRuntimeError::new_err(
                "Index is empty; cannot add more units",
            )),
        }
    }
    fn builder(&self) -> PyResult<&Builder> {
        match &self.state {
            State::Building(ix) => Ok(ix),
            State::Ready(_) => Err(PyRuntimeError::new_err(
                "Index is finalized; this needs a building index",
            )),
            State::Empty => Err(PyRuntimeError::new_err("Index is empty")),
        }
    }
    fn ready(&self) -> PyResult<&Finalized> {
        match &self.state {
            State::Ready(ix) => Ok(ix),
            State::Building(_) => Err(PyRuntimeError::new_err(
                "Index is still building; must finalize before selecting",
            )),
            State::Empty => Err(PyRuntimeError::new_err(
                "Index is empty; cannot select units",
            )),
        }
    }
}

// This macro will call the same expression, whichever state the index is in.
macro_rules! either {
    ($state:expr, $ix:ident => $body:expr) => {
        match $state {
            State::Building($ix) => $body,
            State::Ready($ix) => $body,
            State::Empty => unreachable!("Index is empty; cannot perform this operation",),
        }
    };
}

#[pymethods]
impl PyIndex {
    #[new]
    #[pyo3(signature = (left_edge, right_edge, periodic, order=10, kernel_order=10, kernel_extra=2))]
    fn new(
        left_edge: [f64; 3],
        right_edge: [f64; 3],
        periodic: [bool; 3],
        order: u32,
        kernel_order: u32,
        kernel_extra: u32,
    ) -> PyResult<Self> {
        let ix = Builder::new(
            order,
            kernel_order,
            kernel_extra,
            left_edge,
            right_edge,
            periodic,
        )?;
        Ok(Self {
            state: State::Building(ix),
        })
    }

    #[getter]
    fn order(&self) -> u32 {
        either!(&self.state, ix => ix.order())
    }

    #[getter]
    fn kernel_order(&self) -> u32 {
        either!(&self.state, ix => ix.kernel_order())
    }

    #[getter]
    fn kernel_extra(&self) -> u32 {
        either!(&self.state, ix => ix.kernel_extra())
    }

    #[getter]
    fn periodic(&self) -> (bool, bool, bool) {
        either!(&self.state, ix => ix.periodic().into())
    }

    #[getter]
    fn domain_width(&self) -> (f64, f64, f64) {
        either!(&self.state, ix => std::array::from_fn(|i| ix.right_edge()[i] - ix.left_edge()[i]).into())
    }

    #[getter]
    fn left_edge(&self) -> (f64, f64, f64) {
        either!(&self.state, ix => ix.left_edge().into())
    }

    #[getter]
    fn right_edge(&self) -> (f64, f64, f64) {
        either!(&self.state, ix => ix.right_edge().into())
    }

    /// Add particles to the unit (chunk, ptype); adding to the same unit again
    /// takes the union. pos: (n, 3) float32 or float64, code units, inside the
    /// domain. hsml: optional (n,) smoothing lengths in code units; when given,
    /// the unit also gets a kernel set (cells its kernels reach).
    #[pyo3(signature = (
        chunk,
        ptype,
        pos: "numpy.typing.NDArray[numpy.float32 | numpy.float64]",
        hsml: "numpy.typing.NDArray[numpy.float32 | numpy.float64] | None" = None,
    ))]
    fn add(
        &mut self,
        py: Python<'_>,
        chunk: u32,
        ptype: String,
        pos: Arr2<'_>,
        hsml: Option<Arr1<'_>>,
    ) -> PyResult<()> {
        let ix = self.building()?;
        let pos = pos.to_points()?;
        let h: Option<Vec<f64>> = hsml.map(|h| h.to_f64()).transpose()?;
        py.detach(|| ix.add(chunk, ptype, &pos, h.as_deref()))?;
        Ok(())
    }

    /// Units that may have particles in a region defined by a C callback.
    /// `callback` is a PyCapsule named "yt.select_bbox_edge" holding
    /// `int f(void *selector, const double *lo, const double *hi)`, which
    /// classifies the box [lo, hi] (code units) as 0 outside, 1 inside or
    /// 2 partial. `selector` is passed to `f` as its first argument (its
    /// PyObject*) and must be the object type `f` expects. `f` is called
    /// from several threads at once, without the GIL, so it must be
    /// thread-safe. Conservative, like `select_box`; `budget` and `ptypes`
    /// as for `select_box`. Returns a `Selection`.
    #[pyo3(signature = (callback, selector, budget=4096, ptypes=None))]
    fn select_callback(
        &self,
        py: Python<'_>,
        callback: &Bound<'_, PyCapsule>,
        selector: &Bound<'_, PyAny>,
        budget: usize,
        ptypes: Option<Vec<String>>,
    ) -> PyResult<Selection> {
        let ix = self.ready()?;
        // this checks that the function is exactly what we expect it to be
        let p = callback.pointer_checked(Some(c"yt.select_bbox_edge"))?;
        let f: BboxEdge = unsafe { std::mem::transmute::<*mut c_void, BboxEdge>(p.as_ptr()) };
        let ctx = Ctx(selector.as_ptr().cast::<c_void>());
        let (primary, kernel) = py.detach(|| ix.select_callback(f, ctx, budget, ptypes.as_deref()));
        Ok(Selection { primary, kernel })
    }

    /// Units that may have particles in the box [left, right] (code units).
    /// Conservative: never misses a unit, may include extra ones. `budget`
    /// caps how finely the box is resolved (in octree nodes); `ptypes`
    /// restricts the result to those particle types.
    /// Returns a `Selection` (`.primary`, `.kernel`: dict ptype -> chunk ids).
    #[pyo3(signature = (left, right, budget=4096, ptypes=None))]
    fn select_box(
        &self,
        py: Python<'_>,
        left: [f64; 3],
        right: [f64; 3],
        budget: usize,
        ptypes: Option<Vec<String>>,
    ) -> PyResult<Selection> {
        let ix = self.ready()?;
        let (primary, kernel) = py.detach(|| ix.select_box(left, right, budget, ptypes.as_deref()));
        Ok(Selection { primary, kernel })
    }

    /// Units that may have particles in the sphere (center, radius in code
    /// units), wrapping across periodic boundaries. Conservative: never misses
    /// a unit, may include extra ones. `budget` and `ptypes` as for
    /// `select_box`.
    ///
    /// On a periodic axis the center may lie outside the domain by at most
    /// (domain width - radius) on that axis: only the images one width either
    /// side are checked, so a center further out can miss the part of the
    /// sphere that wraps across the far face. Centers inside the domain (what
    /// yt passes) are always fine; wrap the center into the domain first if
    /// it may be further out. On a non-periodic axis the sphere is simply
    /// clipped to the domain.
    ///
    /// Returns a `Selection` (`.primary`, `.kernel`: dict ptype -> chunk ids).
    #[pyo3(signature = (center, radius, budget=4096, ptypes=None))]
    fn select_sphere(
        &self,
        py: Python<'_>,
        center: [f64; 3],
        radius: f64,
        budget: usize,
        ptypes: Option<Vec<String>>,
    ) -> PyResult<Selection> {
        let ix = self.ready()?;
        let (primary, kernel) =
            py.detach(|| ix.select_sphere(center, radius, budget, ptypes.as_deref()));
        Ok(Selection { primary, kernel })
    }

    #[pyo3(signature = () -> "dict[str, int]")]
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        let stats = either!(&self.state, ix => ix.stats());
        d.set_item("units_primary", stats.units_primary)?;
        d.set_item("units_kernel", stats.units_kernel)?;
        d.set_item("serialized_primary", stats.serialized_primary)?;
        d.set_item("serialized_kernel", stats.serialized_kernel)?;
        d.set_item(
            "serialized_bytes",
            stats.serialized_primary + stats.serialized_kernel,
        )?;
        d.set_item("card_primary", stats.card_primary)?;
        d.set_item("card_kernel", stats.card_kernel)?;
        d.set_item("containers_primary", stats.containers_primary)?;
        d.set_item("containers_kernel", stats.containers_kernel)?;
        d.set_item(
            "containers",
            stats.containers_primary + stats.containers_kernel,
        )?;
        Ok(d)
    }

    /// Units with any key in the given Morton key ranges at the index order.
    /// ranges: (n, 2) uint64, each row a half-open [lo, hi) with
    /// lo <= hi <= 8**order (ValueError otherwise). `ptypes` as for
    /// `select_box`. Returns a `Selection`.
    #[pyo3(signature = (ranges: "numpy.typing.NDArray[numpy.uint64]", ptypes=None))]
    fn select_ranges(
        &self,
        py: Python<'_>,
        ranges: PyReadonlyArray2<u64>,
        ptypes: Option<Vec<String>>,
    ) -> PyResult<Selection> {
        let ix = self.ready()?;
        let keys = ranges.as_array();
        if keys.ncols() != 2 {
            return Err(PyValueError::new_err("ranges must be (n, 2)"));
        }
        let iv: Vec<(u64, u64)> = keys.outer_iter().map(|r| (r[0], r[1])).collect();
        let (primary, kernel) = py.detach(|| ix.select_ranges(&iv, ptypes.as_deref()))?;
        Ok(Selection { primary, kernel })
    }

    /// Serialize a building (unfinalized, uncoarsened) index, for `merge`
    /// across processes. Layout: 8-byte file header ("YTSI", format version
    /// u16, kind 1 = partial, 0), parameters (orders, edges, periodic flags),
    /// record count, then per record chunk u32, ptype (u8 length + UTF-8),
    /// kind u8, length u64, Roaring bytes.
    fn to_partial_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let ix = self.builder()?;
        let buf = py.detach(|| ix.to_partial_bytes());
        Ok(PyBytes::new(py, &buf))
    }

    /// Load bytes from `to_partial_bytes` as a building index. Raises
    /// ValueError if they are corrupt or not partial bytes.
    #[staticmethod]
    fn from_partial_bytes(data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            state: State::Building(Builder::from_partial_bytes(data)?),
        })
    }

    /// Serialize a finalized index. `dataset_hash` and the chunk count are
    /// stored so `from_bytes` can reject an index for a different dataset.
    /// Layout: 8-byte file header (kind 0 = final), hash (u64 length +
    /// UTF-8), nchunks u32, then parameters, record count and records as in
    /// `to_partial_bytes`. Bytes from another format version, or the other
    /// kind, are rejected (`from_bytes` returns `None`).
    fn to_bytes<'py>(&self, py: Python<'py>, dataset_hash: &str) -> PyResult<Bound<'py, PyBytes>> {
        let ix = self.ready()?;
        let buf = py.detach(|| ix.to_bytes(dataset_hash));
        Ok(PyBytes::new(py, &buf))
    }
    /// Load bytes from `to_bytes`. Returns `None` if the hash or chunk count
    /// differs (stale index) or the bytes are corrupt, so the caller rebuilds.
    #[staticmethod]
    fn from_bytes(data: &[u8], dataset_hash: &str, nchunks: usize) -> Option<Self> {
        Finalized::from_bytes(data, dataset_hash, nchunks)
            .ok()
            .map(|ix| Self {
                state: State::Ready(ix),
            })
    }

    #[getter]
    fn nchunks(&self) -> usize {
        either!(&self.state, ix => ix.nchunks())
    }

    #[getter]
    fn ptypes(&self) -> Vec<String> {
        either!(&self.state, ix => ix.ptypes())
    }

    #[pyo3(signature = (chunk, ptype, kernel=false) -> "numpy.typing.NDArray[numpy.uint32]")]
    fn keys<'py>(
        &self,
        py: Python<'py>,
        chunk: u32,
        ptype: String,
        kernel: bool,
    ) -> Bound<'py, PyArray1<u32>> {
        let k = either!(&self.state, ix => ix.keys(chunk, &ptype, kernel));
        PyArray1::from_vec(py, k)
    }

    #[pyo3(signature = (coarsen_level=Some(6)))]
    fn finalize(&mut self, py: Python<'_>, coarsen_level: Option<u32>) -> PyResult<()> {
        match std::mem::replace(&mut self.state, State::Empty) {
            State::Building(ix) => {
                self.state = State::Ready(py.detach(|| ix.finalize(coarsen_level)));
                Ok(())
            }
            other => {
                self.state = other;
                Err(PyRuntimeError::new_err(
                    "Index is already finalized; cannot finalize again",
                ))
            }
        }
    }

    fn merge(&mut self, py: Python<'_>, other: &PyIndex) -> PyResult<()> {
        let ix = self.building()?;
        let other_ix = other.builder()?;
        py.detach(|| ix.merge(other_ix))?;
        Ok(())
    }
}

/// Morton keys at order n for normalized positions (testing helper).
#[pyfunction]
#[pyo3(signature = (pos: "numpy.typing.NDArray[numpy.float64]", n))]
fn _morton_keys(pos: PyReadonlyArray2<f64>, n: u32) -> Vec<u64> {
    pos.as_array()
        .outer_iter()
        .map(|r| morton(cell(r[0], n), cell(r[1], n), cell(r[2], n)))
        .collect()
}

impl From<Error> for PyErr {
    fn from(e: Error) -> PyErr {
        PyValueError::new_err(e.to_string())
    }
}

#[pyclass]
struct Selection {
    primary: Hits,
    kernel: Hits,
}

// A typed map rather than a PyDict, so the generated stub says
// dict[str, ...] (getters can't take a return annotation).
fn to_dict<'py>(py: Python<'py>, h: &Hits) -> BTreeMap<String, Bound<'py, PyArray1<u32>>> {
    h.iter()
        .map(|(t, v)| (t.clone(), PyArray1::from_slice(py, v)))
        .collect()
}

impl Selection {
    fn chunk_map(&self) -> BTreeMap<u32, BTreeSet<String>> {
        let mut out: BTreeMap<u32, BTreeSet<String>> = BTreeMap::new();
        for hits in [&self.primary, &self.kernel] {
            for (t, v) in hits {
                for &c in v {
                    out.entry(c).or_default().insert(t.clone());
                }
            }
        }
        out
    }
}

#[pymethods]
impl Selection {
    #[getter]
    fn primary<'py>(&self, py: Python<'py>) -> BTreeMap<String, Bound<'py, PyArray1<u32>>> {
        to_dict(py, &self.primary)
    }

    #[getter]
    fn kernel<'py>(&self, py: Python<'py>) -> BTreeMap<String, Bound<'py, PyArray1<u32>>> {
        to_dict(py, &self.kernel)
    }

    #[pyo3(signature = () -> "dict[int, frozenset[str]]")]
    fn chunk_types<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (c, ts) in self.chunk_map() {
            d.set_item(c, PyFrozenSet::new(py, &ts)?)?;
        }
        Ok(d)
    }
}

#[pymodule]
mod yt_spatial_index {
    #[pymodule_export]
    use super::{_morton_keys, PyIndex, Selection};
}

// We need to allow upconverting arrays
#[derive(FromPyObject)]
enum Arr1<'py> {
    F64(PyReadonlyArray1<'py, f64>),
    F32(PyReadonlyArray1<'py, f32>),
}

impl Arr1<'_> {
    fn to_f64(&self) -> PyResult<Vec<f64>> {
        match self {
            Arr1::F64(a) => Ok(a.as_array().to_vec()),
            Arr1::F32(a) => Ok(a.as_array().iter().map(|&x| x as f64).collect()),
        }
    }
}

#[derive(FromPyObject)]
enum Arr2<'py> {
    F64(PyReadonlyArray2<'py, f64>),
    F32(PyReadonlyArray2<'py, f32>),
}

// note from me: this T: thing is so confusing to me, but I might be starting to
// get it.  I am mandating that the type has Copy and Into for f64.  I think.
fn points<T: Copy + Into<f64>>(arr: ArrayView2<T>) -> PyResult<Vec<[f64; 3]>> {
    if arr.ncols() != 3 {
        return Err(PyValueError::new_err("pos must be (n, 3)"));
    }
    Ok(arr
        .outer_iter()
        .map(|r| [r[0].into(), r[1].into(), r[2].into()])
        .collect())
}

impl Arr2<'_> {
    fn to_points(&self) -> PyResult<Vec<[f64; 3]>> {
        match self {
            Arr2::F64(a) => points(a.as_array()),
            Arr2::F32(a) => points(a.as_array()),
        }
    }
}

#[cfg(test)]
mod tests;
