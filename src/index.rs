use crate::coarsen::coarsen_units;
use crate::format::{take, take_f64_le, take_u32_le, take_u64_le};
use crate::kernel::kernel_bitmap;
use crate::morton::{cell, morton};
use crate::select::{selector_bitmap, Sel};
use crate::Unit;
use rayon::prelude::*;
use roaring::RoaringBitmap;
use std::collections::BTreeMap;

pub(crate) struct Index {
    pub order: u32,
    pub kernel_order: u32,
    pub extra: u32,
    pub left_edge: [f64; 3],
    pub right_edge: [f64; 3],
    pub periodic: [bool; 3],
    pub prim: BTreeMap<Unit, RoaringBitmap>,
    pub kernel: BTreeMap<Unit, RoaringBitmap>,
}

pub(crate) type Hits = BTreeMap<u8, Vec<u32>>; // ptype -> chunks
pub(crate) enum Error {
    BadOrder(u32),
    Truncated,
    BadMagic,
    BadFlags(u32),
    BadKind(u8),
    Roaring(String),
    HsmlLength(usize, usize),
}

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
            extra,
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
            let ptype = take(&mut rest, 1)?[0];
            let kind = take(&mut rest, 1)?[0];
            let len = take_u64_le(&mut rest)? as usize;
            let b = RoaringBitmap::deserialize_from(take(&mut rest, len)?)
                .map_err(|e| Error::Roaring(e.to_string()))?;
            match kind {
                0 => ix.prim.insert((chunk, ptype), b),
                1 => ix.kernel.insert((chunk, ptype), b),
                _ => return Err(Error::BadKind(kind)),
            };
        }
        Ok(ix)
    }

    pub fn add(
        &mut self,
        chunk: u32,
        ptype: u8,
        pts: &[[f64; 3]],
        hsml: Option<&[f64]>,
    ) -> Result<(), Error> {
        if let Some(h) = hsml {
            if h.len() != pts.len() {
                return Err(Error::HsmlLength(h.len(), pts.len()));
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
        *self.prim.entry((chunk, ptype)).or_default() |= pb;
        if let Some(h) = hsml {
            let kb = kernel_bitmap(pts, h, n, self.kernel_order, self.extra, self.periodic);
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
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadOrder(o) => write!(f, "bad order {o} (must be <= 10)"),
            Self::Truncated => write!(f, "truncated index"),
            Self::BadMagic => write!(f, "not a YTSI0002 index"),
            Self::BadFlags(flg) => write!(f, "bad flags {:#x}", flg),
            Self::BadKind(k) => write!(f, "bad kind {}", k),
            Self::Roaring(s) => write!(f, "roaring error: {}", s),
            Self::HsmlLength(hsml_len, pts_len) => write!(
                f,
                "hsml length {hsml_len} does not match points length {pts_len}"
            ),
        }
    }
}

impl std::fmt::Debug for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self)
    }
}
