use crate::coarsen::coarsen_units;
use crate::error::Error;
use crate::format::{take, take_f64_le, take_str_u64, take_str_u8, take_u32_le, take_u64_le};
use crate::kernel::kernel_bitmap;
use crate::morton::{cell, morton};
use crate::select::{selector_bitmap, Sel};
use rayon::prelude::*;
use roaring::RoaringBitmap;
use std::collections::BTreeMap;
use std::marker::PhantomData; // this is neat. I like this.

const MAGICI: &[u8; 8] = b"YTSI0002";
const MAGICP: &[u8; 8] = b"YTSP0002";

pub(crate) type Unit = (u32, String); // (chunk, ptype)

pub(crate) struct Building;
pub(crate) struct Ready;

fn check_magic<'a>(data: &'a [u8], expected: &[u8; 8]) -> Result<&'a [u8], Error> {
    data.strip_prefix(expected).ok_or_else(|| {
        let mut received = [0u8; 8];
        let n = data.len().min(8);
        received[..n].copy_from_slice(&data[..n]);
        Error::BadMagic {
            received,
            expected: *expected,
        }
    })
}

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
            let len = take_u64_le(&mut rest)? as usize;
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
    /// keys of no other unit of the same ptype. If min_fill > 0, a block at
    /// level l is only used if at least that fraction of its children at
    /// level min(l + 2, N) are occupied by the unit.
    pub fn coarsen(&mut self, lmin: u32, min_fill: f64) {
        let n = self.data.order;
        let lmin = lmin.min(n);
        let prim = std::mem::take(&mut self.data.prim);
        self.data.prim = coarsen_units(prim, n, lmin, min_fill);
    }

    pub fn finalize(mut self, coarsen_level: Option<u32>) -> Index<Ready> {
        if let Some(l) = coarsen_level {
            self.coarsen(l, 0.0);
        }
        self.into_state()
    }

    pub fn to_partial_bytes(&self) -> Vec<u8> {
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(MAGICP);
        // No hash or nchunks
        self.write_body(&mut buf);
        buf
    }

    pub fn from_partial_bytes(data: &[u8]) -> Result<Self, Error> {
        let rest = check_magic(data, MAGICP)?;
        Self::read_body(rest)
    }

    pub fn merge(&mut self, other: &Builder) -> Result<(), Error> {
        if self.data.order != other.data.order
            || self.data.kernel_order != other.data.kernel_order
            || self.data.kernel_extra != other.data.kernel_extra
            || self.data.left_edge != other.data.left_edge
            || self.data.right_edge != other.data.right_edge
            || self.data.periodic != other.data.periodic
        {
            return Err(Error::ParameterMismatch {
                order_expected: self.data.order,
                order_got: other.data.order,
                kernel_expected: self.data.kernel_order,
                kernel_got: other.data.kernel_order,
                extra_expected: self.data.kernel_extra,
                extra_got: other.data.kernel_extra,
                left_expected: self.data.left_edge,
                right_expected: self.data.right_edge,
                left_got: other.data.left_edge,
                right_got: other.data.right_edge,
                periodic_expected: self.data.periodic,
                periodic_got: other.data.periodic,
            });
        }
        for (u, b) in &other.data.prim {
            let old = self.data.prim.entry(u.clone()).or_default();
            *old |= b;
        }
        for (u, b) in &other.data.kernel {
            let old = self.data.kernel.entry(u.clone()).or_default();
            *old |= b;
        }
        Ok(())
    }
}

impl Index<Ready> {
    pub fn to_bytes(&self, dataset_hash: &str) -> Vec<u8> {
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(MAGICI);
        buf.extend_from_slice((dataset_hash.len() as u64).to_le_bytes().as_ref());
        buf.extend_from_slice(dataset_hash.as_bytes());
        buf.extend_from_slice(&(self.nchunks() as u32).to_le_bytes());
        // This is where we put the hash and nchunks
        self.write_body(&mut buf);
        buf
    }

    pub fn from_bytes(data: &[u8], dataset_hash: &str, nchunks: usize) -> Result<Self, Error> {
        let mut rest = check_magic(data, MAGICI)?;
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

    pub fn select(&self, sel: &Sel, budget: usize, ptypes: Option<&[String]>) -> (Hits, Hits) {
        let q = selector_bitmap(sel, self.data.order, budget);
        self.query(&q, ptypes)
    }

    fn query(&self, q: &RoaringBitmap, ptypes: Option<&[String]>) -> (Hits, Hits) {
        let hit = |m: &BTreeMap<Unit, RoaringBitmap>| {
            let v: Vec<&Unit> = m
                .par_iter()
                .filter(|((_, t), bm)| ptypes.is_none_or(|p| p.contains(t)) && !bm.is_disjoint(q))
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
        let lo = self.to_unit(left);
        let hi = self.to_unit(right);
        let sel = Sel::Box { lo, hi };
        self.select(&sel, budget, ptypes)
    }
}
