//! Prototype single-level Morton/Roaring particle index for yt.
//!
//! Key space: one Morton key at order N <= 10 (30 bits, so 32-bit Roaring),
//! yt bit order: spread(x)<<2 | spread(y)<<1 | spread(z). A cell at level
//! l <= N with code m covers keys [m << 3(N-l), (m+1) << 3(N-l)).
//!
//! Units are (chunk, ptype). Each unit has a *primary* set (cells holding its
//! particles) and, for SPH types, a *kernel* set (cells its kernels reach).
//! Positions arrive normalized to [0, 1).

use crate::index::Index;
use crate::morton::{cell, morton};
use crate::select::Sel;
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use roaring::RoaringBitmap;
use std::collections::BTreeMap;

type Unit = (u32, u8); // (chunk, ptype)

mod coarsen;
mod format;
mod index;
mod kernel;
mod morton;

mod select;

#[pyclass(name = "Index")]
struct PyIndex {
    inner: index::Index,
}

#[pymethods]
impl PyIndex {
    #[new]
    #[pyo3(signature = (order=10, kernel_order=9, extra=1, left_edge = [0.0, 0.0, 0.0], right_edge  = [1.0, 1.0, 1.0], periodic=[true, true, true]))]
    fn new(
        order: u32,
        kernel_order: u32,
        extra: u32,
        left_edge: [f64; 3],
        right_edge: [f64; 3],
        periodic: [bool; 3],
    ) -> PyResult<Self> {
        let inner = Index::new(order, kernel_order, extra, left_edge, right_edge, periodic)?;
        Ok(Self { inner })
    }

    #[getter]
    fn order(&self) -> u32 {
        self.inner.order
    }

    #[getter]
    fn periodic(&self) -> (bool, bool, bool) {
        (
            self.inner.periodic[0],
            self.inner.periodic[1],
            self.inner.periodic[2],
        )
    }

    #[getter]
    fn domain(&self) -> (f64, f64, f64) {
        (
            self.inner.right_edge[0] - self.inner.left_edge[0],
            self.inner.right_edge[1] - self.inner.left_edge[1],
            self.inner.right_edge[2] - self.inner.left_edge[2],
        )
    }

    #[getter]
    fn left_edge(&self) -> (f64, f64, f64) {
        (
            self.inner.left_edge[0],
            self.inner.left_edge[1],
            self.inner.left_edge[2],
        )
    }

    #[getter]
    fn right_edge(&self) -> (f64, f64, f64) {
        (
            self.inner.right_edge[0],
            self.inner.right_edge[1],
            self.inner.right_edge[2],
        )
    }

    /// Add one unit's particles. pos: (n, 3) float64 normalized to [0, 1).
    /// hsml: optional (n,) float64 smoothing lengths in the same units.
    #[pyo3(signature = (chunk, ptype, pos, hsml=None))]
    fn add(
        &mut self,
        py: Python<'_>,
        chunk: u32,
        ptype: u8,
        pos: PyReadonlyArray2<f64>,
        hsml: Option<PyReadonlyArray1<f64>>,
    ) -> PyResult<()> {
        let pos = pos.as_array();
        if pos.ncols() != 3 {
            return Err(PyValueError::new_err("pos must be (n, 3)"));
        }
        let pts: Vec<[f64; 3]> = pos.outer_iter().map(|r| [r[0], r[1], r[2]]).collect();
        let h: Option<Vec<f64>> = hsml.map(|h| h.as_array().to_vec());
        py.allow_threads(|| self.inner.add(chunk, ptype, &pts, h.as_deref()))?;
        Ok(())
    }

    /// Conservative coarsening of primary sets (per ptype): every key is
    /// replaced by its coarsest ancestor block at level >= lmin that holds
    /// keys of no other unit of the same ptype. If min_fill > 0, a block at
    /// level l is only used if at least that fraction of its children at
    /// level min(l + 2, N) are occupied by the unit.
    #[pyo3(signature = (lmin, min_fill=0.0))]
    fn coarsen(&mut self, py: Python<'_>, lmin: u32, min_fill: f64) {
        py.allow_threads(move || self.inner.coarsen(lmin, min_fill));
    }

    /// Select units for a sphere (a=centre, b=[r]) or box (a=lo, b=hi), normalized.
    /// Returns (dict ptype -> primary chunks, dict ptype -> kernel chunks).
    #[pyo3(signature = (kind, a, b, budget=65536))]
    fn select<'py>(
        &self,
        py: Python<'py>,
        kind: &str,
        a: Vec<f64>,
        b: Vec<f64>,
        budget: usize,
    ) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
        let sel = match kind {
            "sphere" => Sel::Sphere {
                c: [a[0], a[1], a[2]],
                r: b[0],
                periodic: self.inner.periodic,
            },
            "box" => Sel::Box {
                lo: [a[0], a[1], a[2]],
                hi: [b[0], b[1], b[2]],
            },
            _ => return Err(PyValueError::new_err("kind must be sphere or box")),
        };
        let (prim, kern) = py.allow_threads(|| self.inner.select(&sel, budget));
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
        let sum = |m: &BTreeMap<Unit, RoaringBitmap>| -> (usize, u64, u64) {
            m.values().fold((0, 0, 0), |(s, c, k), b| {
                (
                    s + b.serialized_size(),
                    c + b.len(),
                    k + b.statistics().n_containers as u64,
                )
            })
        };
        let (ps, pc, pk) = sum(&self.inner.prim);
        let (gs, gc, gk) = sum(&self.inner.kernel);
        d.set_item("units_primary", self.inner.prim.len())?;
        d.set_item("units_kernel", self.inner.kernel.len())?;
        d.set_item("serialized_primary", ps)?;
        d.set_item("serialized_kernel", gs)?;
        d.set_item("card_primary", pc)?;
        d.set_item("card_kernel", gc)?;
        d.set_item("containers_primary", pk)?;
        d.set_item("containers_kernel", gk)?;
        Ok(d)
    }

    /// Header + per unit (chunk u32, ptype u8, kind u8, len u64, roaring bytes).
    fn serialize<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let buf = py.allow_threads(|| self.inner.to_bytes());
        PyBytes::new(py, &buf)
    }

    #[staticmethod]
    fn deserialize(data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: Index::from_bytes(data)?,
        })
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

impl From<index::Error> for PyErr {
    fn from(e: index::Error) -> PyErr {
        PyValueError::new_err(e.to_string())
    }
}
