use crate::coarsen::coarsen_units;
use crate::error::Error;
use crate::format::{take, take_f64_le, take_str, take_u32_le, take_u64_le};
use crate::kernel::kernel_bitmap;
use crate::morton::{cell, morton};
use crate::select::{selector_bitmap, Sel};
use rayon::prelude::*;
use roaring::RoaringBitmap;
use std::collections::BTreeMap;

pub(crate) type Unit = (u32, String); // (chunk, ptype)

pub(crate) struct Index {
    pub order: u32,
    pub kernel_order: u32,
    pub kernel_extra: u32,
    pub left_edge: [f64; 3],
    pub right_edge: [f64; 3],
    pub periodic: [bool; 3],
    prim: BTreeMap<Unit, RoaringBitmap>,
    kernel: BTreeMap<Unit, RoaringBitmap>,
}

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

impl Index {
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
        Ok(Self {
            order,
            kernel_order: kernel_order.min(order),
            kernel_extra: extra,
            left_edge,
            right_edge,
            periodic,
            prim: BTreeMap::new(),   // prim
            kernel: BTreeMap::new(), // kernel
        })
    }
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"YTSI0002");
        for v in [self.order, self.kernel_order, self.kernel_extra] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.left_edge.iter().chain(self.right_edge.iter()) {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        let flags: u32 = (self.periodic[0] as u32)
            | (self.periodic[1] as u32) << 1
            | (self.periodic[2] as u32) << 2;
        buf.extend_from_slice(&flags.to_le_bytes());
        for (kind, m) in [(0u8, &self.prim), (1u8, &self.kernel)] {
            for (u, b) in m {
                buf.extend_from_slice(&u.0.to_le_bytes());
                buf.push(u.1.len() as u8);
                buf.extend_from_slice(u.1.as_bytes());
                buf.push(kind);
                buf.extend_from_slice(&(b.serialized_size() as u64).to_le_bytes());
                b.serialize_into(&mut buf).unwrap();
            }
        }
        buf
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, Error> {
        let mut rest = data.strip_prefix(b"YTSI0002").ok_or(Error::BadMagic)?;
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
            return Err(Error::BadFlags(flags));
        }
        let periodic = [flags & 1 != 0, flags & 2 != 0, flags & 4 != 0];
        let mut ix = Index::new(order, kernel_order, extra, left_edge, right_edge, periodic)?;
        // This next bit is a clever idiom I wouldn't have come up with.  It's a shrinking cursor,
        // where we're just reading a bit from at a time.  I guess I'm not 100% sure why ptype and
        // kind are the types they are, but I suppose that's OK.
        while !rest.is_empty() {
            let chunk = take_u32_le(&mut rest)?;
            let ptype = take_str(&mut rest)?;
            let kind = take(&mut rest, 1)?[0];
            let len = take_u64_le(&mut rest)? as usize;
            let unit = (chunk, ptype.to_owned());
            let b = RoaringBitmap::deserialize_from(take(&mut rest, len)?)
                .map_err(|e| Error::Roaring(e.to_string()))?;
            match kind {
                0 => ix.prim.insert(unit, b),
                1 => ix.kernel.insert(unit, b),
                _ => return Err(Error::BadKind(kind)),
            };
        }
        Ok(ix)
    }

    pub fn add(
        &mut self,
        chunk: u32,
        ptype: String,
        pts: &[[f64; 3]],
        hsml: Option<&[f64]>,
    ) -> Result<(), Error> {
        if let Some(h) = hsml {
            if h.len() != pts.len() {
                return Err(Error::HsmlLength {
                    hsml: h.len(),
                    pts: pts.len(),
                });
            }
        }
        let n = self.order;
        let mut keys: Vec<u32> = pts
            .par_iter()
            .map(|p| morton(cell(p[0], n), cell(p[1], n), cell(p[2], n)) as u32)
            .collect();
        keys.par_sort_unstable();
        keys.dedup();
        let mut pb = RoaringBitmap::from_sorted_iter(keys).unwrap();
        pb.optimize();
        *self.prim.entry((chunk, ptype.clone())).or_default() |= pb;
        if let Some(h) = hsml {
            let kb = kernel_bitmap(
                pts,
                h,
                n,
                self.kernel_order,
                self.kernel_extra,
                self.periodic,
            );
            *self.kernel.entry((chunk, ptype)).or_default() |= kb;
        }
        Ok(())
    }

    /// Conservative coarsening of primary sets (per ptype): every key is
    /// replaced by its coarsest ancestor block at level >= lmin that holds
    /// keys of no other unit of the same ptype. If min_fill > 0, a block at
    /// level l is only used if at least that fraction of its children at
    /// level min(l + 2, N) are occupied by the unit.
    pub fn coarsen(&mut self, lmin: u32, min_fill: f64) {
        let n = self.order;
        let lmin = lmin.min(n);
        let prim = std::mem::take(&mut self.prim);
        self.prim = coarsen_units(prim, n, lmin, min_fill);
    }

    pub fn select(&self, sel: &Sel, budget: usize) -> (Hits, Hits) {
        let q = selector_bitmap(sel, self.order, budget);
        let hit = |m: &BTreeMap<Unit, RoaringBitmap>| {
            let v: Vec<&Unit> = m
                .par_iter()
                .filter(|(_, bm)| !bm.is_disjoint(&q))
                .map(|(u, _)| u)
                .collect();
            let mut out: BTreeMap<String, Vec<u32>> = BTreeMap::new();
            for (c, t) in v {
                out.entry(t.clone()).or_default().push(*c);
            }
            out
        };
        (hit(&self.prim), hit(&self.kernel))
    }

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
        let (ps, pc, pk) = sum(&self.prim);
        let (gs, gc, gk) = sum(&self.kernel);
        Stats {
            units_primary: self.prim.len(),
            units_kernel: self.kernel.len(),
            serialized_primary: ps,
            serialized_kernel: gs,
            card_primary: pc,
            card_kernel: gc,
            containers_primary: pk,
            containers_kernel: gk,
        }
    }
}
