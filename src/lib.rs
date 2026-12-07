//! Prototype single-level Morton/Roaring particle index for yt.
//!
//! Key space: one Morton key at order N <= 10 (30 bits, so 32-bit Roaring),
//! yt bit order: spread(x)<<2 | spread(y)<<1 | spread(z). A cell at level
//! l <= N with code m covers keys [m << 3(N-l), (m+1) << 3(N-l)).
//!
//! Units are (chunk, ptype). Each unit has a *primary* set (cells holding its
//! particles) and, for SPH types, a *kernel* set (cells its kernels reach).
//! Positions arrive normalized to [0, 1).

use std::collections::{BTreeMap, BTreeSet};

use crate::error::Error;
use crate::index::{Builder, Finalized, Hits};
use crate::morton::{cell, morton};
use numpy::ndarray::ArrayView2;
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyFrozenSet};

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
                "Index is finalized; partial bytes are only for building indexes",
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

    /// Add one unit's particles. pos: (n, 3) float64 normalized to [0, 1).
    /// hsml: optional (n,) float64 smoothing lengths in the same units.
    #[pyo3(signature = (chunk, ptype, pos, hsml=None))]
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
        py.allow_threads(|| ix.add(chunk, ptype, &pos, h.as_deref()))?;
        Ok(())
    }

    /// Conservative coarsening of primary sets (per ptype): every key is
    /// replaced by its coarsest ancestor block at level >= lmin that holds
    /// keys of no other unit of the same ptype. If min_fill > 0, a block at
    /// level l is only used if at least that fraction of its children at
    /// level min(l + 2, N) are occupied by the unit.
    #[pyo3(signature = (lmin, min_fill=0.0))]
    fn coarsen(&mut self, py: Python<'_>, lmin: u32, min_fill: f64) -> PyResult<()> {
        let ix = self.building()?;
        py.allow_threads(move || ix.coarsen(lmin, min_fill));
        Ok(())
    }

    /// Select units for a box (a=lo, b=hi)
    /// Returns (dict ptype -> primary chunks, dict ptype -> kernel chunks).
    #[pyo3(signature = (left, right, budget=65536, ptypes=None))]
    fn select_box(
        &self,
        py: Python<'_>,
        left: [f64; 3],
        right: [f64; 3],
        budget: usize,
        ptypes: Option<Vec<String>>,
    ) -> PyResult<Selection> {
        let ix = self.ready()?;
        let (primary, kernel) =
            py.allow_threads(|| ix.select_box(left, right, budget, ptypes.as_deref()));
        Ok(Selection { primary, kernel })
    }

    /// Select units for a sphere (c and r)
    /// Returns (dict ptype -> primary chunks, dict ptype -> kernel chunks).
    #[pyo3(signature = (center, radius, budget=65536, ptypes=None))]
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
            py.allow_threads(|| ix.select_sphere(center, radius, budget, ptypes.as_deref()));
        Ok(Selection { primary, kernel })
    }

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

    #[pyo3(signature = (ranges, ptypes=None))]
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
        let (primary, kernel) = py.allow_threads(|| ix.select_ranges(&iv, ptypes.as_deref()))?;
        Ok(Selection { primary, kernel })
    }

    /// Header + per unit (chunk u32, ptype u8, kind u8, len u64, roaring bytes), unfinalized only.
    fn to_partial_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let ix = self.builder()?;
        let buf = py.allow_threads(|| ix.to_partial_bytes());
        Ok(PyBytes::new(py, &buf))
    }

    #[staticmethod]
    fn from_partial_bytes(data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            state: State::Building(Builder::from_partial_bytes(data)?),
        })
    }

    /// Header + per unit (chunk u32, ptype u8, kind u8, len u64, roaring bytes).
    fn to_bytes<'py>(&self, py: Python<'py>, dataset_hash: &str) -> PyResult<Bound<'py, PyBytes>> {
        let ix = self.ready()?;
        let buf = py.allow_threads(|| ix.to_bytes(dataset_hash));
        Ok(PyBytes::new(py, &buf))
    }
    /// Header + per unit (chunk u32, ptype u8, kind u8, len u64, roaring bytes).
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

    #[pyo3(signature = (chunk, ptype, kernel=false))]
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
                self.state = State::Ready(py.allow_threads(|| ix.finalize(coarsen_level)));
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

    #[pyo3(signature = (other))]
    fn merge(&mut self, py: Python<'_>, other: &PyIndex) -> PyResult<()> {
        let ix = self.building()?;
        let other_ix = other.builder()?;
        py.allow_threads(|| ix.merge(other_ix))?;
        Ok(())
    }
}

/// Morton keys at order n for normalized positions (testing helper).
#[pyfunction]
fn morton_keys(pos: PyReadonlyArray2<f64>, n: u32) -> Vec<u64> {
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

fn to_dict<'py>(py: Python<'py>, h: &Hits) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for (t, v) in h {
        d.set_item(t, PyArray1::from_slice(py, v))?;
    }
    Ok(d)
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
    fn primary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        to_dict(py, &self.primary)
    }

    #[getter]
    fn kernel<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        to_dict(py, &self.kernel)
    }

    fn chunk_types<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (c, ts) in self.chunk_map() {
            d.set_item(c, PyFrozenSet::new(py, &ts)?)?;
        }
        Ok(d)
    }
}

#[pymodule]
fn yt_spatial_index(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyIndex>()?;
    m.add_class::<Selection>()?;
    m.add_function(wrap_pyfunction!(morton_keys, m)?)?;
    Ok(())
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
            Arr1::F32(a) => Ok(a
                .as_array()
                .to_vec()
                .into_iter()
                .map(|x| x as f64)
                .collect()),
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
