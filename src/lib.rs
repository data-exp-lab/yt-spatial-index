//! Prototype single-level Morton/Roaring particle index for yt.
//!
//! Key space: one Morton key at order N <= 10 (30 bits, so 32-bit Roaring),
//! yt bit order: spread(x)<<2 | spread(y)<<1 | spread(z). A cell at level
//! l <= N with code m covers keys [m << 3(N-l), (m+1) << 3(N-l)).
//!
//! Units are (chunk, ptype). Each unit has a *primary* set (cells holding its
//! particles) and, for SPH types, a *kernel* set (cells its kernels reach).
//! Positions arrive normalized to [0, 1).

use crate::coarsen::coarsen_units;
use crate::format::{take, take_f64_le, take_u32_le, take_u64_le};
use crate::kernel::{kernel_bitmap, NOWRAP, WRAP};
use crate::morton::{cell, insert_intervals, morton};
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use rayon::prelude::*;
use roaring::RoaringBitmap;
use std::collections::BTreeMap;

type Unit = (u32, u8); // (chunk, ptype)

mod coarsen;
mod format;
mod kernel;
mod morton;

enum Sel {
    Sphere {
        c: [f64; 3],
        r: f64,
        periodic: [bool; 3],
    },
    Box {
        lo: [f64; 3],
        hi: [f64; 3],
    },
}

impl Sel {
    /// (inside, outside) for node box [lo, hi].
    fn classify(&self, lo: [f64; 3], hi: [f64; 3]) -> (bool, bool) {
        match self {
            Sel::Sphere { c, r, periodic } => {
                let mut inside = false;
                let mut outside = true;
                let sh: [&[f64]; 3] = periodic.map(|p| if p { WRAP } else { NOWRAP });
                for &sx in sh[0] {
                    for &sy in sh[1] {
                        for &sz in sh[2] {
                            let cc = [c[0] + sx, c[1] + sy, c[2] + sz];
                            let (mut near, mut far) = (0.0, 0.0);
                            for ax in 0..3 {
                                let d = cc[ax].clamp(lo[ax], hi[ax]) - cc[ax];
                                near += d * d;
                                let f = (lo[ax] - cc[ax]).abs().max((hi[ax] - cc[ax]).abs());
                                far += f * f;
                            }
                            if near <= r * r {
                                outside = false;
                            }
                            if far <= r * r {
                                inside = true;
                            }
                        }
                    }
                }
                (inside, outside)
            }
            Sel::Box { lo: blo, hi: bhi } => {
                let mut inside = true;
                let mut outside = false;
                for ax in 0..3 {
                    if !(lo[ax] >= blo[ax] && hi[ax] <= bhi[ax]) {
                        inside = false;
                    }
                    if hi[ax] <= blo[ax] || lo[ax] >= bhi[ax] {
                        outside = true;
                    }
                }
                (inside, outside)
            }
        }
    }
}

/// Implicit-octree descent: inside nodes emit their key range; partial nodes
/// recurse until level n or until the next frontier would exceed `budget`
/// nodes, then are emitted whole (conservative).
fn selector_bitmap(sel: &Sel, n: u32, budget: usize) -> RoaringBitmap {
    let mut iv: Vec<(u64, u64)> = Vec::new();
    let mut nodes: Vec<[u64; 3]> = vec![[0, 0, 0]];
    let mut l = 0u32;
    loop {
        let s = 1.0 / (1u64 << l) as f64;
        let cls: Vec<(bool, bool)> = nodes
            .par_iter()
            .map(|ijk| {
                let lo = [ijk[0] as f64 * s, ijk[1] as f64 * s, ijk[2] as f64 * s];
                sel.classify(lo, [lo[0] + s, lo[1] + s, lo[2] + s])
            })
            .collect();
        let npartial = cls.iter().filter(|(i, o)| !i && !o).count();
        let stop = l >= n || npartial * 8 > budget;
        let sh = 3 * (n - l);
        let mut next = Vec::with_capacity(if stop { 0 } else { npartial * 8 });
        for (ijk, &(inside, outside)) in nodes.iter().zip(&cls) {
            let partial = !inside && !outside;
            if inside || (partial && stop) {
                let m = morton(ijk[0], ijk[1], ijk[2]);
                iv.push((m << sh, (m + 1) << sh));
            } else if partial {
                for c in 0..8u64 {
                    next.push([
                        2 * ijk[0] + (c >> 2),
                        2 * ijk[1] + ((c >> 1) & 1),
                        2 * ijk[2] + (c & 1),
                    ]);
                }
            }
        }
        if stop || next.is_empty() {
            break;
        }
        nodes = next;
        l += 1;
    }
    let mut b = RoaringBitmap::new();
    insert_intervals(&mut b, iv);
    b.optimize();
    b
}

#[pyclass]
struct Index {
    order: u32,
    kernel_order: u32,
    extra: u32,
    left_edge: [f64; 3],
    right_edge: [f64; 3],
    periodic: [bool; 3],
    prim: BTreeMap<Unit, RoaringBitmap>,
    kernel: BTreeMap<Unit, RoaringBitmap>,
}

#[pymethods]
impl Index {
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
        if order > 10 {
            return Err(PyValueError::new_err("order must be <= 10 (32-bit keys)"));
        }
        Ok(Index {
            order,
            kernel_order: kernel_order.min(order),
            extra,
            left_edge,
            right_edge,
            periodic,
            prim: BTreeMap::new(),
            kernel: BTreeMap::new(),
        })
    }

    #[getter]
    fn order(&self) -> u32 {
        self.order
    }

    #[getter]
    fn periodic(&self) -> (bool, bool, bool) {
        (self.periodic[0], self.periodic[1], self.periodic[2])
    }

    #[getter]
    fn domain(&self) -> (f64, f64, f64) {
        (
            self.right_edge[0] - self.left_edge[0],
            self.right_edge[1] - self.left_edge[1],
            self.right_edge[2] - self.left_edge[2],
        )
    }

    #[getter]
    fn left_edge(&self) -> (f64, f64, f64) {
        (self.left_edge[0], self.left_edge[1], self.left_edge[2])
    }

    #[getter]
    fn right_edge(&self) -> (f64, f64, f64) {
        (self.right_edge[0], self.right_edge[1], self.right_edge[2])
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
        let (n, g, extra, periodic) = (self.order, self.kernel_order, self.extra, self.periodic);
        let (pb, gb) = py.allow_threads(move || {
            let mut keys: Vec<u32> = pts
                .par_iter()
                .map(|p| morton(cell(p[0], n), cell(p[1], n), cell(p[2], n)) as u32)
                .collect();
            keys.par_sort_unstable();
            keys.dedup();
            let mut pb = RoaringBitmap::from_sorted_iter(keys).unwrap();
            pb.optimize();
            let gb = h.map(|h| kernel_bitmap(&pts, &h, n, g, extra, periodic));
            (pb, gb)
        });
        *self.prim.entry((chunk, ptype)).or_default() |= pb;
        if let Some(gb) = gb {
            *self.kernel.entry((chunk, ptype)).or_default() |= gb;
        }
        Ok(())
    }

    /// Conservative coarsening of primary sets (per ptype): every key is
    /// replaced by its coarsest ancestor block at level >= lmin that holds
    /// keys of no other unit of the same ptype. If min_fill > 0, a block at
    /// level l is only used if at least that fraction of its children at
    /// level min(l + 2, N) are occupied by the unit.
    #[pyo3(signature = (lmin, min_fill=0.0))]
    fn coarsen(&mut self, py: Python<'_>, lmin: u32, min_fill: f64) {
        let n = self.order;
        let lmin = lmin.min(n);
        let prim = std::mem::take(&mut self.prim);
        self.prim = py.allow_threads(move || coarsen_units(prim, n, lmin, min_fill));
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
                periodic: self.periodic,
            },
            "box" => Sel::Box {
                lo: [a[0], a[1], a[2]],
                hi: [b[0], b[1], b[2]],
            },
            _ => return Err(PyValueError::new_err("kind must be sphere or box")),
        };
        let n = self.order;
        let (pm, gm) = py.allow_threads(|| {
            let q = selector_bitmap(&sel, n, budget);
            let hit = |m: &BTreeMap<Unit, RoaringBitmap>| {
                let v: Vec<Unit> = m
                    .par_iter()
                    .filter(|(_, bm)| !bm.is_disjoint(&q))
                    .map(|(u, _)| *u)
                    .collect();
                let mut out: BTreeMap<u8, Vec<u32>> = BTreeMap::new();
                for (c, t) in v {
                    out.entry(t).or_default().push(c);
                }
                out
            };
            (hit(&self.prim), hit(&self.kernel))
        });
        let (dp, dg) = (PyDict::new(py), PyDict::new(py));
        for (t, v) in pm {
            dp.set_item(t, v)?;
        }
        for (t, v) in gm {
            dg.set_item(t, v)?;
        }
        Ok((dp, dg))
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
        let (ps, pc, pk) = sum(&self.prim);
        let (gs, gc, gk) = sum(&self.kernel);
        d.set_item("units_primary", self.prim.len())?;
        d.set_item("units_kernel", self.kernel.len())?;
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
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"YTSI0002");
        for v in [self.order, self.kernel_order, self.extra] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        let _ = self
            .left_edge
            .map(|v| buf.extend_from_slice(&v.to_le_bytes()));
        let _ = self
            .right_edge
            .map(|v| buf.extend_from_slice(&v.to_le_bytes()));
        let flags: u32 = (self.periodic[0] as u32)
            | (self.periodic[1] as u32) << 1
            | (self.periodic[2] as u32) << 2;
        buf.extend_from_slice(&flags.to_le_bytes());
        for (kind, m) in [(0u8, &self.prim), (1u8, &self.kernel)] {
            for (u, b) in m {
                buf.extend_from_slice(&u.0.to_le_bytes());
                buf.push(u.1);
                buf.push(kind);
                buf.extend_from_slice(&(b.serialized_size() as u64).to_le_bytes());
                b.serialize_into(&mut buf).unwrap();
            }
        }
        PyBytes::new(py, &buf)
    }

    #[staticmethod]
    fn deserialize(data: &[u8]) -> PyResult<Self> {
        let mut rest = data
            .strip_prefix(b"YTSI0002")
            .ok_or_else(|| PyValueError::new_err("not a YTSI0002 index"))?;
        let order = take_u32_le(&mut rest)?;
        let kernel_order = take_u32_le(&mut rest)?;
        let extra = take_u32_le(&mut rest)?;
        let left_edge: [f64; 3] = [
            take_f64_le(&mut rest)?,
            take_f64_le(&mut rest)?,
            take_f64_le(&mut rest)?,
        ];
        let right_edge: [f64; 3] = [
            take_f64_le(&mut rest)?,
            take_f64_le(&mut rest)?,
            take_f64_le(&mut rest)?,
        ];
        let flags = take_u32_le(&mut rest)?;
        if flags & !0b111 != 0 {
            return Err(PyValueError::new_err("Incorrect periodicity flags."));
        }
        let periodic = [flags & 1 != 0, flags & 2 != 0, flags & 4 != 0];
        let mut ix = Index {
            order,
            kernel_order,
            extra,
            left_edge,
            right_edge,
            periodic,
            prim: BTreeMap::new(),
            kernel: BTreeMap::new(),
        };
        // This next bit is a clever idiom I wouldn't have come up with.  It's a shrinking cursor,
        // where we're just reading a bit from at a time.  I guess I'm not 100% sure why ptype and
        // kind are the types they are, but I suppose that's OK.
        while !rest.is_empty() {
            let chunk = take_u32_le(&mut rest)?;
            let ptype = take(&mut rest, 1)?[0];
            let kind = take(&mut rest, 1)?[0];
            let len = take_u64_le(&mut rest)? as usize;
            let b = RoaringBitmap::deserialize_from(take(&mut rest, len)?)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            match kind {
                0 => ix.prim.insert((chunk, ptype), b),
                1 => ix.kernel.insert((chunk, ptype), b),
                _ => return Err(PyValueError::new_err("bad unit kind")),
            };
        }
        Ok(ix)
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
    m.add_class::<Index>()?;
    m.add_function(wrap_pyfunction!(morton_keys, m)?)?;
    Ok(())
}
