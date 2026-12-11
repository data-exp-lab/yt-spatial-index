use crate::coarsen::coarsen_units;
use crate::error::{check_same, Error};
use crate::format::{
    check_header, header, take, take_f64_le, take_str_u64, take_str_u8, take_u32_le, take_u64_le,
    FileKind,
};
use crate::kernel::kernel_bitmap;
use crate::morton::{cell, morton};
use crate::select::{selector_bitmap, Sel};
use crate::{BboxEdge, Ctx};
use rayon::prelude::*;
use roaring::RoaringBitmap;
use std::collections::BTreeMap;
use std::marker::PhantomData; // this is neat. I like this.

pub(crate) type Unit = (u32, String); // (chunk, ptype)

pub(crate) struct Building;
pub(crate) struct Ready;

struct Data {
    pub order: u32,
    pub kernel_order: u32,
    pub kernel_extra: u32,
    pub left_edge: [f64; 3],
    pub right_edge: [f64; 3],
    pub periodic: [bool; 3],
    prim: BTreeMap<Unit, RoaringBitmap>,
    kernel: BTreeMap<Unit, RoaringBitmap>,
}

pub(crate) struct Index<S> {
    data: Data,
    _state: PhantomData<S>,
}

pub(crate) type Builder = Index<Building>;
pub(crate) type Finalized = Index<Ready>;
pub(crate) struct Stats {
    pub units_primary: usize,
    pub units_kernel: usize,
    pub serialized_primary: usize,
    pub serialized_kernel: usize,
    pub card_primary: u64,
    pub card_kernel: u64,
    pub containers_primary: u64,
    pub containers_kernel: u64,
}

pub(crate) type Hits = BTreeMap<String, Vec<u32>>; // ptype -> chunks

impl<S> Index<S> {
    pub fn order(&self) -> u32 {
        self.data.order
    }
    pub fn kernel_order(&self) -> u32 {
        self.data.kernel_order
    }
    pub fn kernel_extra(&self) -> u32 {
        self.data.kernel_extra
    }
    pub fn left_edge(&self) -> [f64; 3] {
        self.data.left_edge
    }
    pub fn right_edge(&self) -> [f64; 3] {
        self.data.right_edge
    }
    pub fn periodic(&self) -> [bool; 3] {
        self.data.periodic
    }
    fn width(&self) -> [f64; 3] {
        std::array::from_fn(|i| self.data.right_edge[i] - self.data.left_edge[i])
    }

    fn p_from_unit(&self, p: [f64; 3]) -> [f64; 3] {
        let w = self.width();
        std::array::from_fn(|i| p[i] * w[i] + self.data.left_edge[i])
    }

    fn to_unit(&self, p: [f64; 3]) -> [f64; 3] {
        let w = self.width();
        std::array::from_fn(|i| (p[i] - self.data.left_edge[i]) / w[i])
    }
    fn into_state<T>(self) -> Index<T> {
        Index {
            data: self.data,
            _state: PhantomData,
        }
    }
    /// Returns statistics about the index.
    pub fn stats(&self) -> Stats {
        let sum = |m: &BTreeMap<Unit, RoaringBitmap>| -> (usize, u64, u64) {
            m.values().fold((0, 0, 0), |(s, c, k), b| {
                (
                    s + b.serialized_size(),
                    c + b.len(),
                    k + b.statistics().n_containers as u64,
                )
            })
        };
        let (ps, pc, pk) = sum(&self.data.prim);
        let (gs, gc, gk) = sum(&self.data.kernel);
        Stats {
            units_primary: self.data.prim.len(),
            units_kernel: self.data.kernel.len(),
            serialized_primary: ps,
            serialized_kernel: gs,
            card_primary: pc,
            card_kernel: gc,
            containers_primary: pk,
            containers_kernel: gk,
        }
    }

    pub fn ptypes(&self) -> Vec<String> {
        let mut ptypes: Vec<String> = self
            .data
            .prim
            .keys()
            .map(|(_, t)| t.clone())
            .chain(self.data.kernel.keys().map(|(_, t)| t.clone()))
            .collect();
        ptypes.sort_unstable();
        ptypes.dedup();
        ptypes
    }

    pub fn nchunks(&self) -> usize {
        let mut chunks: Vec<u32> = self
            .data
            .prim
            .keys()
            .map(|(c, _)| *c)
            .chain(self.data.kernel.keys().map(|(c, _)| *c))
            .collect();
        chunks.sort_unstable();
        chunks.dedup();
        chunks.len()
    }

    pub fn keys(&self, chunk: u32, ptype: &str, kernel: bool) -> Vec<u32> {
        let source = match kernel {
            false => &self.data.prim,
            true => &self.data.kernel,
        };
        source
            .get(&(chunk, ptype.to_string()))
            .map(|b| b.iter().collect())
            .unwrap_or_default()
    }

    fn write_body(&self, buf: &mut Vec<u8>) {
        for v in [
            self.data.order,
            self.data.kernel_order,
            self.data.kernel_extra,
        ] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for v in self
            .data
            .left_edge
            .iter()
            .chain(self.data.right_edge.iter())
        {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        let flags: u32 = (self.data.periodic[0] as u32)
            | (self.data.periodic[1] as u32) << 1
            | (self.data.periodic[2] as u32) << 2;
        buf.extend_from_slice(&flags.to_le_bytes());
        // nunits, which is the lengths put together. prim then kernel.
        let nunits = u32::try_from(self.data.prim.len() + self.data.kernel.len())
            .expect("nunits should fit in u32::MAX units");
        buf.extend_from_slice(&nunits.to_le_bytes());
        for (kind, m) in [(0u8, &self.data.prim), (1u8, &self.data.kernel)] {
            for (u, b) in m {
                buf.extend_from_slice(&u.0.to_le_bytes());
                buf.push(u.1.len() as u8);
                buf.extend_from_slice(u.1.as_bytes());
                buf.push(kind);
                buf.extend_from_slice(&(b.serialized_size() as u64).to_le_bytes());
                b.serialize_into(&mut *buf).unwrap();
            }
        }
    }

    fn read_body(mut rest: &[u8]) -> Result<Index<S>, Error> {
        let mut ix = Index::new(
            take_u32_le(&mut rest)?,
            take_u32_le(&mut rest)?,
            take_u32_le(&mut rest)?,
            [
                take_f64_le(&mut rest)?,
                take_f64_le(&mut rest)?,
                take_f64_le(&mut rest)?,
            ],
            [
                take_f64_le(&mut rest)?,
                take_f64_le(&mut rest)?,
                take_f64_le(&mut rest)?,
            ],
            {
                let flags = take_u32_le(&mut rest)?;
                if flags & !0b111 != 0 {
                    return Err(Error::BadFlags(flags));
                }
                [flags & 1 != 0, flags & 2 != 0, flags & 4 != 0]
            },
        )?;
        let nunits = take_u32_le(&mut rest)? as usize;
        for _ in 0..nunits {
            let chunk = take_u32_le(&mut rest)?;
            let ptype = take_str_u8(&mut rest)?;
            let kind = take(&mut rest, 1)?[0];
            let len = usize::try_from(take_u64_le(&mut rest)?).map_err(|_| Error::Truncated)?;
            let unit = (chunk, ptype.to_owned());
            let b = RoaringBitmap::deserialize_from(take(&mut rest, len)?)
                .map_err(|e| Error::Roaring(e.to_string()))?;
            let old = match kind {
                0 => ix.data.prim.insert(unit, b),
                1 => ix.data.kernel.insert(unit, b),
                _ => return Err(Error::BadKind(kind)),
            };
            if old.is_some() {
                return Err(Error::DuplicateUnit {
                    chunk,
                    ptype: ptype.to_owned(),
                });
            }
        }
        if !rest.is_empty() {
            return Err(Error::TrailingBytes { got: rest.len() });
        }
        Ok(ix.into_state())
    }
}

impl Index<Building> {
    pub fn new(
        order: u32,
        kernel_order: u32,
        extra: u32,
        left_edge: [f64; 3],
        right_edge: [f64; 3],
        periodic: [bool; 3],
    ) -> Result<Self, Error> {
        if order > 10 {
            return Err(Error::BadOrder(order));
        }
        for ax in 0..3 {
            let (l, r) = (left_edge[ax], right_edge[ax]);
            if !l.is_finite() || !r.is_finite() || r <= l {
                return Err(Error::BadEdges { axis: ax });
            }
        }
        let data = Data {
            order,
            kernel_order: kernel_order.min(order),
            kernel_extra: extra,
            left_edge,
            right_edge,
            periodic,
            prim: BTreeMap::new(),   // prim
            kernel: BTreeMap::new(), // kernel
        };
        Ok(Self {
            data,
            _state: PhantomData,
        })
    }
    pub fn add(
        &mut self,
        chunk: u32,
        ptype: String,
        pts: &[[f64; 3]],
        hsml: Option<&[f64]>,
    ) -> Result<(), Error> {
        if ptype.len() > 255 {
            return Err(Error::NameTooLong(ptype));
        }
        if let Some(h) = hsml {
            if h.len() != pts.len() {
                return Err(Error::HsmlLength {
                    hsml: h.len(),
                    pts: pts.len(),
                });
            }
        }
        let n = self.data.order;
        let pnorm = pts.par_iter().map(|&p| self.to_unit(p)).collect::<Vec<_>>();
        let w = self.width();
        let hnorm: Option<Vec<[f64; 3]>> = hsml.map(|h| {
            h.iter()
                .map(|&r| [r / w[0], r / w[1], r / w[2]])
                .collect::<Vec<_>>()
        });
        let mut keys: Vec<u32> = pnorm
            .par_iter()
            .map(|p| morton(cell(p[0], n), cell(p[1], n), cell(p[2], n)) as u32)
            .collect();
        keys.par_sort_unstable();
        keys.dedup();
        let mut pb = RoaringBitmap::from_sorted_iter(keys).unwrap();
        pb.optimize();
        *self.data.prim.entry((chunk, ptype.clone())).or_default() |= pb;
        if let Some(hn) = &hnorm {
            let kb = kernel_bitmap(
                &pnorm,
                hn,
                n,
                self.data.kernel_order,
                self.data.kernel_extra,
                self.data.periodic,
            );
            *self.data.kernel.entry((chunk, ptype)).or_default() |= kb;
        }
        Ok(())
    }

    /// Conservative coarsening of primary sets (per ptype): every key is
    /// replaced by its coarsest ancestor block at level >= lmin that holds
    /// keys of no other unit of the same ptype. Keys shared with another unit
    /// stay as points.
    fn coarsen(&mut self, lmin: u32) {
        let n = self.data.order;
        let lmin = lmin.min(n);
        let prim = std::mem::take(&mut self.data.prim);
        self.data.prim = coarsen_units(prim, n, lmin);
    }

    pub fn finalize(mut self, coarsen_level: Option<u32>) -> Index<Ready> {
        if let Some(l) = coarsen_level {
            self.coarsen(l);
        }
        self.optimize_all();
        self.into_state()
    }

    fn optimize_all(&mut self) {
        self.data
            .prim
            .par_iter_mut()
            .chain(self.data.kernel.par_iter_mut())
            .for_each(|(_, b)| {
                b.optimize();
            });
    }

    pub fn to_partial_bytes(&self) -> Vec<u8> {
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(&header(FileKind::Partial));
        // No hash or nchunks
        self.write_body(&mut buf);
        buf
    }

    pub fn from_partial_bytes(data: &[u8]) -> Result<Self, Error> {
        let rest = check_header(data, FileKind::Partial)?;
        Self::read_body(rest)
    }

    pub fn merge(&mut self, other: &Builder) -> Result<(), Error> {
        check_same!(
            self.data,
            other.data,
            order,
            kernel_order,
            kernel_extra,
            left_edge,
            right_edge,
            periodic
        );

        for (left, right) in [
            (&mut self.data.prim, &other.data.prim),
            (&mut self.data.kernel, &other.data.kernel),
        ] {
            for (u, b) in right {
                let old = left.entry(u.clone()).or_default();
                *old |= b;
                old.optimize();
            }
        }
        Ok(())
    }
}

impl Index<Ready> {
    pub fn to_bytes(&self, dataset_hash: &str) -> Vec<u8> {
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(&header(FileKind::Final));
        // This is where we put the hash and nchunks
        buf.extend_from_slice((dataset_hash.len() as u64).to_le_bytes().as_ref());
        buf.extend_from_slice(dataset_hash.as_bytes());
        let nchunks = u32::try_from(self.nchunks()).expect("nchunks should fit in u32::MAX");
        buf.extend_from_slice(&nchunks.to_le_bytes());
        self.write_body(&mut buf);
        buf
    }

    pub fn from_bytes(data: &[u8], dataset_hash: &str, nchunks: usize) -> Result<Self, Error> {
        let mut rest = check_header(data, FileKind::Final)?;
        let idataset_hash = take_str_u64(&mut rest)?;
        if dataset_hash != idataset_hash {
            return Err(Error::StaleIndex {
                hash: idataset_hash.to_string(),
                expected: dataset_hash.to_string(),
            });
        }
        let in_nchunks = take_u32_le(&mut rest)? as usize;
        if in_nchunks != nchunks {
            return Err(Error::ChunkCountMismatch {
                expected: nchunks,
                got: in_nchunks,
            });
        }
        Self::read_body(rest)
    }

    fn select(&self, sel: &Sel, budget: usize, ptypes: Option<&[String]>) -> (Hits, Hits) {
        let q = selector_bitmap(|lo, hi| sel.classify(lo, hi), self.data.order, budget);
        self.query(&q, ptypes)
    }

    fn query(&self, q: &RoaringBitmap, ptypes: Option<&[String]>) -> (Hits, Hits) {
        let (Some(qlo), Some(qhi)) = (q.min(), q.max()) else {
            return (Hits::new(), Hits::new()); // empty gives nothing
        };
        let hit = |m: &BTreeMap<Unit, RoaringBitmap>| {
            let v: Vec<&Unit> = m
                .par_iter()
                .filter(|((_, t), _)| ptypes.is_none_or(|p| p.contains(t)))
                .filter(|(_, bm)| match (bm.min(), bm.max()) {
                    (Some(lo), Some(hi)) => lo <= qhi && hi >= qlo, // overlapping
                    _ => false,
                })
                .filter(|(_, bm)| !bm.is_disjoint(q))
                .map(|(u, _)| u)
                .collect();
            let mut out: BTreeMap<String, Vec<u32>> = BTreeMap::new();
            for (c, t) in v {
                out.entry(t.clone()).or_default().push(*c);
            }
            out
        };
        (hit(&self.data.prim), hit(&self.data.kernel))
    }

    pub fn select_ranges(
        &self,
        ranges: &[(u64, u64)],
        ptypes: Option<&[String]>,
    ) -> Result<(Hits, Hits), Error> {
        let mut q = RoaringBitmap::new();
        for &(lo, hi) in ranges {
            if lo > hi || hi > (1u64 << (3 * self.data.order)) {
                return Err(Error::BadRange { lo, hi });
            }
            if lo == hi {
                continue;
            }
            q.insert_range(lo as u32..hi as u32);
        }
        Ok(self.query(&q, ptypes))
    }

    /// Sphere in code units. On periodic axes the center may be outside the
    /// domain by at most (width - radius): `Sel::classify` tries images at
    /// -1, 0 and +1 widths only. See the Python `select_sphere` docstring and
    /// `correctness::periodic_sphere_outside_by_up_to_width_minus_radius_equals_its_image`.
    pub fn select_sphere(
        &self,
        center: [f64; 3],
        radius: f64,
        budget: usize,
        ptypes: Option<&[String]>,
    ) -> (Hits, Hits) {
        let w = self.width();
        let c = self.to_unit(center);
        let r = [radius / w[0], radius / w[1], radius / w[2]];
        let sel = Sel::Sphere {
            c,
            r,
            periodic: self.periodic(),
        };
        self.select(&sel, budget, ptypes)
    }

    pub fn select_box(
        &self,
        left: [f64; 3],
        right: [f64; 3],
        budget: usize,
        ptypes: Option<&[String]>,
    ) -> (Hits, Hits) {
        let sel = Sel::new_box(self.to_unit(left), self.to_unit(right), self.periodic());
        self.select(&sel, budget, ptypes)
    }

    pub fn select_callback(
        &self,
        f: BboxEdge,
        ctx: Ctx,
        budget: usize,
        ptypes: Option<&[String]>,
    ) -> (Hits, Hits) {
        let classify = |lo: [f64; 3], hi: [f64; 3]| {
            let (a, b) = (self.p_from_unit(lo), self.p_from_unit(hi));
            match unsafe { f(ctx.ptr(), a.as_ptr(), b.as_ptr()) } {
                0 => (false, true),  // outside
                1 => (true, false),  // inside
                _ => (false, false), // partial
            }
        };
        let q = selector_bitmap(classify, self.data.order, budget);
        self.query(&q, ptypes)
    }
}
