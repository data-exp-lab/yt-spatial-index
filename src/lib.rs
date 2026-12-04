//! Prototype single-level Morton/Roaring particle index for yt.
//!
//! Key space: one Morton key at order N <= 10 (30 bits, so 32-bit Roaring),
//! yt bit order: spread(x)<<2 | spread(y)<<1 | spread(z). A cell at level
//! l <= N with code m covers keys [m << 3(N-l), (m+1) << 3(N-l)).
//!
//! Units are (chunk, ptype). Each unit has a *primary* set (cells holding its
//! particles) and, for SPH types, a *kernel* set (cells its kernels reach).
//! Positions arrive normalized to [0, 1).

use crate::error::Error;
use crate::index::{Builder, Finalized};
use crate::morton::{cell, morton};
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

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
    #[pyo3(signature = (left_edge = [0.0, 0.0, 0.0], right_edge  = [1.0, 1.0, 1.0], periodic=[true, true, true], order=10, kernel_order=9, kernel_extra=1))]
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
    fn domain(&self) -> (f64, f64, f64) {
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
        pos: PyReadonlyArray2<f64>,
        hsml: Option<PyReadonlyArray1<f64>>,
    ) -> PyResult<()> {
        let ix = self.building()?;
        let pos = pos.as_array();
        if pos.ncols() != 3 {
            return Err(PyValueError::new_err("pos must be (n, 3)"));
        }
        let pts: Vec<[f64; 3]> = pos.outer_iter().map(|r| [r[0], r[1], r[2]]).collect();
        let h: Option<Vec<f64>> = hsml.map(|h| h.as_array().to_vec());
        py.allow_threads(|| ix.add(chunk, ptype, &pts, h.as_deref()))?;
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
    #[pyo3(signature = (left, right, budget=65536))]
    fn select_box<'py>(
        &self,
        py: Python<'py>,
        left: [f64; 3],
        right: [f64; 3],
        budget: usize,
    ) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
        let ix = self.ready()?;
        let (prim, kern) = py.allow_threads(|| ix.select_box(left, right, budget));
        let (dp, dk) = (PyDict::new(py), PyDict::new(py));
        for (t, v) in prim {
            dp.set_item(t, v)?;
        }
        for (t, v) in kern {
            dk.set_item(t, v)?;
        }
        Ok((dp, dk))
    }

    /// Select units for a sphere (c and r)
    /// Returns (dict ptype -> primary chunks, dict ptype -> kernel chunks).
    #[pyo3(signature = (center, radius, budget=65536))]
    fn select_sphere<'py>(
        &self,
        py: Python<'py>,
        center: [f64; 3],
        radius: f64,
        budget: usize,
    ) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
        let ix = self.ready()?;
        let (prim, kern) = py.allow_threads(|| ix.select_sphere(center, radius, budget));
        let (dp, dk) = (PyDict::new(py), PyDict::new(py));
        for (t, v) in prim {
            dp.set_item(t, v)?;
        }
        for (t, v) in kern {
            dk.set_item(t, v)?;
        }
        Ok((dp, dk))
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        let stats = either!(&self.state, ix => ix.stats());
        d.set_item("units_primary", stats.units_primary)?;
        d.set_item("units_kernel", stats.units_kernel)?;
        d.set_item("serialized_primary", stats.serialized_primary)?;
        d.set_item("serialized_kernel", stats.serialized_kernel)?;
        d.set_item("card_primary", stats.card_primary)?;
        d.set_item("card_kernel", stats.card_kernel)?;
        d.set_item("containers_primary", stats.containers_primary)?;
        d.set_item("containers_kernel", stats.containers_kernel)?;
        Ok(d)
    }

    /// Header + per unit (chunk u32, ptype u8, kind u8, len u64, roaring bytes).
    fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let ix = self.ready()?;
        let buf = py.allow_threads(|| ix.to_bytes());
        Ok(PyBytes::new(py, &buf))
    }

    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            state: State::Ready(Finalized::from_bytes(data)?),
        })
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
}

/// Morton keys at order n for normalized positions (testing helper).
#[pyfunction]
fn morton_keys(pos: PyReadonlyArray2<f64>, n: u32) -> Vec<u64> {
    pos.as_array()
        .outer_iter()
        .map(|r| morton(cell(r[0], n), cell(r[1], n), cell(r[2], n)))
        .collect()
}

#[pymodule]
fn yt_spatial_index(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyIndex>()?;
    m.add_function(wrap_pyfunction!(morton_keys, m)?)?;
    Ok(())
}

impl From<Error> for PyErr {
    fn from(e: Error) -> PyErr {
        PyValueError::new_err(e.to_string())
    }
}

#[cfg(test)]
mod tests;
