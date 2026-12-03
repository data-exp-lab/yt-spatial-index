//! Prototype single-level Morton/Roaring particle index for yt.
//!
//! Key space: one Morton key at order N <= 10 (30 bits, so 32-bit Roaring),
//! yt bit order: spread(x)<<2 | spread(y)<<1 | spread(z). A cell at level
//! l <= N with code m covers keys [m << 3(N-l), (m+1) << 3(N-l)).
//!
//! Units are (chunk, ptype). Each unit has a *primary* set (cells holding its
//! particles) and, for SPH types, a *kernel* set (cells its kernels reach).
//! Positions arrive normalized to [0, 1).

use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use rayon::prelude::*;
use roaring::RoaringBitmap;
use std::collections::BTreeMap;

type Unit = (u32, u8); // (chunk, ptype)

// ------------------------------------------------------------------ Morton

#[inline]
fn spread(v: u64) -> u64 {
    let mut v = v & 0x1F_FFFF;
    v = (v | (v << 32)) & 0x1F00000000FFFF;
    v = (v | (v << 16)) & 0x1F0000FF0000FF;
    v = (v | (v << 8)) & 0x100F00F00F00F00F;
    v = (v | (v << 4)) & 0x10C30C30C30C30C3;
    v = (v | (v << 2)) & 0x1249249249249249;
    v
}

#[inline]
fn morton(x: u64, y: u64, z: u64) -> u64 {
    (spread(x) << 2) | (spread(y) << 1) | spread(z)
}

#[inline]
fn cell(p: f64, level: u32) -> u64 {
    let n = 1u64 << level;
    let c = (p * n as f64).floor();
    if c < 0.0 {
        0
    } else if c >= n as f64 {
        n - 1
    } else {
        c as u64
    }
}

fn take<'a>(rest: &mut &'a [u8], n: usize) -> PyResult<&'a [u8]> {
    // Split off bytes from the front of a buffer, error if it's too short, and manage it mutably so
    // we can read stuff one bit at a time.
    // This gets used in our serialization.  I'm not 100% sure about the various lifetimes, but I
    // think this is accurate for how it's supposed to manage the existence of the various objects.
    let (head, tail) = rest
        .split_at_checked(n)
        .ok_or_else(|| PyValueError::new_err("truncated index"))?;
    *rest = tail;
    Ok(head)
}

fn take_u32_le(rest: &mut &[u8]) -> PyResult<u32> {
    Ok(u32::from_le_bytes(take(rest, 4)?.try_into().unwrap()))
}

fn take_u64_le(rest: &mut &[u8]) -> PyResult<u64> {
    Ok(u64::from_le_bytes(take(rest, 8)?.try_into().unwrap()))
}

fn take_f64_le(rest: &mut &[u8]) -> PyResult<f64> {
    Ok(f64::from_le_bytes(take(rest, 8)?.try_into().unwrap()))
}

/// Merge half-open intervals and insert them into a bitmap. This takes a range (like Python's
/// range) that is [start, end). This helps for situations like having adjacent cells inserted in a
/// single call, so that we can hit the bitmap itself a minimal number of times.
fn insert_intervals(b: &mut RoaringBitmap, mut iv: Vec<(u64, u64)>) {
    if iv.is_empty() {
        return;
    }
    iv.par_sort_unstable();
    let (mut a, mut z) = iv[0];
    for &(lo, hi) in &iv[1..] {
        if lo <= z {
            z = z.max(hi);
        } else {
            b.insert_range(a as u32..=(z - 1) as u32);
            a = lo;
            z = hi;
        }
    }
    b.insert_range(a as u32..=(z - 1) as u32);
}

/// Aligned-block cover of one kernel cube [p-r, p+r] (periodic): pushes the Morton codes of the
/// covering cells at level l into `codes[l]`. Level: the cube is at most one cell wide at level
/// l0, then go `extra` levels finer, capped at `gmax`.
/// This largely follows the convention and method used in yt, where we apply shifts individually
/// to the three spatial axes.  Note that it's also using NAN as a guard.
fn kernel_cells(
    p: [f64; 3],
    r: f64,
    n: u32,
    gmax: u32,
    extra: u32,
    codes: &mut [Vec<u32>],
    periodic: [bool; 3],
) {
    let w = (2.0 * r).max(1e-300);
    let l0 = (-w.log2()).floor() as i64 + extra as i64;
    let l = l0.clamp(0, gmax.min(n) as i64) as u32;
    let out = &mut codes[l as usize];
    let nc = 1u64 << l;
    let top = 1.0 - f64::EPSILON;
    let mut shifts: [&[f64]; 3] = [NOWRAP; 3];
    for ax in 0..3 {
        if !periodic[ax] {
            continue;
        }
        if p[ax] - r < 0.0 {
            shifts[ax] = LEFTWRAP;
        } else if p[ax] + r >= 1.0 {
            shifts[ax] = RIGHTWRAP;
        }
    }
    for sx in shifts[0] {
        for sy in shifts[1] {
            for sz in shifts[2] {
                let q = [p[0] + sx, p[1] + sy, p[2] + sz];
                let mut a = [0u64; 3];
                let mut b = [0u64; 3];
                let mut ok = true;
                for ax in 0..3 {
                    let lo = q[ax] - r;
                    let hi = q[ax] + r;
                    if hi < 0.0 || lo >= 1.0 {
                        ok = false;
                        break;
                    }
                    a[ax] = cell(lo.clamp(0.0, top), l).min(nc - 1);
                    b[ax] = cell(hi.clamp(0.0, top), l).min(nc - 1);
                }
                if !ok {
                    continue;
                }
                for x in a[0]..=b[0] {
                    for y in a[1]..=b[1] {
                        for z in a[2]..=b[2] {
                            out.push(morton(x, y, z) as u32);
                        }
                    }
                }
            }
        }
    }
}

/// Kernel cover of many particles as one bitmap at order n. Cells are
/// collected per level in batches, deduplicated into one bitmap per level
/// (memory ~ distinct cells, not particles x cells), merged in parallel, then
/// expanded to key ranges once, skipping cells inside a coarser cell.
fn kernel_bitmap(
    pts: &[[f64; 3]],
    h: &[f64],
    n: u32,
    gmax: u32,
    extra: u32,
    periodic: [bool; 3],
) -> RoaringBitmap {
    let nl = gmax.min(n) as usize + 1;
    let empty = || vec![RoaringBitmap::new(); nl];
    let levels: Vec<RoaringBitmap> = pts
        .par_chunks(1 << 14)
        .zip(h.par_chunks(1 << 14))
        .map(|(pc, hc)| {
            let mut codes: Vec<Vec<u32>> = vec![Vec::new(); nl];
            for (p, &r) in pc.iter().zip(hc) {
                kernel_cells(*p, r, n, gmax, extra, &mut codes, periodic);
            }
            codes
                .into_iter()
                .map(|mut v| {
                    v.sort_unstable();
                    v.dedup();
                    RoaringBitmap::from_sorted_iter(v).unwrap()
                })
                .collect::<Vec<_>>()
        })
        .reduce(empty, |mut a, b| {
            for (x, y) in a.iter_mut().zip(b) {
                *x |= y;
            }
            a
        });
    let mut iv: Vec<(u64, u64)> = Vec::new();
    for (l, bm) in levels.iter().enumerate() {
        let sh = 3 * (n as usize - l);
        for c in bm.iter() {
            let mut a = c;
            let covered = (0..l).rev().any(|k| {
                a >>= 3;
                levels[k].contains(a)
            });
            if !covered {
                iv.push(((c as u64) << sh, ((c as u64) + 1) << sh));
            }
        }
    }
    let mut out = RoaringBitmap::new();
    insert_intervals(&mut out, iv);
    out.optimize();
    out
}

// ------------------------------------------------------------------ selectors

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

const WRAP: &[f64] = &[-1.0, 0.0, 1.0];
const NOWRAP: &[f64] = &[0.0];
const LEFTWRAP: &[f64] = &[0.0, 1.0];
const RIGHTWRAP: &[f64] = &[0.0, -1.0];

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

// ------------------------------------------------------------------ index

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
        let out = py.allow_threads(move || {
            let mut by_type: BTreeMap<u8, Vec<(Unit, RoaringBitmap)>> = BTreeMap::new();
            for (u, b) in prim {
                by_type.entry(u.1).or_default().push((u, b));
            }
            let mut out = BTreeMap::new();
            for (_, units) in by_type {
                let levels: Vec<u32> = (lmin..=n).collect();
                let pref: Vec<Vec<RoaringBitmap>> = units
                    .par_iter()
                    .map(|(_, b)| {
                        levels
                            .iter()
                            .map(|&l| {
                                let sh = 3 * (n - l);
                                let mut v: Vec<u32> = b.iter().map(|k| k >> sh).collect();
                                v.dedup();
                                RoaringBitmap::from_sorted_iter(v).unwrap()
                            })
                            .collect()
                    })
                    .collect();
                let excl: Vec<RoaringBitmap> = (0..levels.len())
                    .into_par_iter()
                    .map(|li| {
                        let mut once = RoaringBitmap::new();
                        let mut twice = RoaringBitmap::new();
                        for p in &pref {
                            let x = &p[li];
                            twice |= &once & x;
                            once |= x;
                        }
                        once - twice
                    })
                    .collect();
                let res: Vec<(Unit, RoaringBitmap)> = units
                    .par_iter()
                    .zip(pref.par_iter())
                    .map(|((u, b), p)| {
                        let mut r = b - &excl[levels.len() - 1]; // non-exclusive keys stay as points
                        let mut iv = Vec::new();
                        let mut prev: Option<RoaringBitmap> = None; // prefixes already emitted coarser
                        for (li, &l) in levels.iter().enumerate() {
                            let mut e = &p[li] & &excl[li];
                            if min_fill > 0.0 && l < n {
                                let lf = (l + 2).min(n);
                                let fi = (lf - lmin) as usize;
                                let kids = 1u64 << (3 * (lf - l));
                                let child = &p[fi];
                                e = e
                                    .iter()
                                    .filter(|&q| {
                                        let a = (q as u64) << (3 * (lf - l));
                                        child.range_cardinality(a as u32..=(a + kids - 1) as u32)
                                            as f64
                                            >= min_fill * kids as f64
                                    })
                                    .collect();
                            }
                            let sh = 3 * (n - l);
                            let mut used = RoaringBitmap::new();
                            for q in e.iter() {
                                used.insert(q);
                                if prev.as_ref().is_some_and(|pv| pv.contains(q >> 3)) {
                                    continue;
                                }
                                let q = q as u64;
                                iv.push((q << sh, (q + 1) << sh));
                            }
                            prev = Some(used);
                        }
                        insert_intervals(&mut r, iv);
                        r.optimize();
                        (*u, r)
                    })
                    .collect();
                out.extend(res);
            }
            out
        });
        self.prim = out;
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
        let extra = take_u32_le(&mut rest)?;
        let kernel_order = take_u32_le(&mut rest)?;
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
