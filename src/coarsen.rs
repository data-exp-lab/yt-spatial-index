use std::collections::BTreeMap;

use roaring::RoaringBitmap;

use crate::index::Unit;
use crate::morton::insert_intervals;
use rayon::prelude::*;

pub(crate) fn coarsen_units(
    prim: BTreeMap<Unit, RoaringBitmap>,
    n: u32,
    lmin: u32,
) -> BTreeMap<Unit, RoaringBitmap> {
    // Group units by ptype: exclusivity is only between chunks of the same
    // type. Unit = (chunk, ptype); the bitmaps are moved, not copied.
    let mut by_type: BTreeMap<String, Vec<(Unit, RoaringBitmap)>> = BTreeMap::new();
    for ((r, t), b) in prim {
        by_type.entry(t.clone()).or_default().push(((r, t), b));
    }
    let mut out = BTreeMap::new();
    // Per ptype, walk the implicit octree coarse to fine, one level at a
    // time (levels are sequential; units within a level run in parallel).
    // A Morton prefix q at level l is an octree node; its finest keys are
    // the contiguous range [q << sh, (q + 1) << sh), sh = 3 * (n - l).
    //
    // At each level: a prefix is exclusive if exactly one unit of this
    // ptype has keys under it. A unit claims each exclusive prefix whose
    // parent it didn't already claim one level up (`prev`), and the
    // claimed ranges go straight into its `acc` bitmap. Only one level of
    // prefixes is alive at a time.
    //
    // The finest level (l = n) is skipped: every range there is a single
    // key that is already in the unit's own bitmap `b`, so the result is
    // simply `b | acc`. Keys shared with another unit are never claimed and
    // stay as points.
    for (_, units) in by_type {
        let mut acc: Vec<RoaringBitmap> = vec![RoaringBitmap::new(); units.len()];
        let mut prev: Vec<RoaringBitmap> = vec![RoaringBitmap::new(); units.len()];
        for l in lmin..n {
            let sh = 3 * (n - l);
            // get prefixes for every unit on this level
            let pref: Vec<RoaringBitmap> = units
                .par_iter()
                .map(|(_, b)| {
                    let mut v: Vec<u32> = b.iter().map(|k| k >> sh).collect();
                    v.dedup();
                    RoaringBitmap::from_sorted_iter(v).unwrap()
                })
                .collect();
            let mut once = RoaringBitmap::new();
            let mut twice = RoaringBitmap::new();
            for p in &pref {
                twice |= &once & p;
                once |= p;
            }
            let excl = once - twice;
            acc.par_iter_mut()
                .zip(prev.par_iter_mut())
                .zip(pref.par_iter())
                .for_each(|((acc, prev), p)| {
                    let mut iv = Vec::new();
                    let e = p & &excl;
                    for q in &e {
                        if prev.contains(q >> 3) {
                            continue;
                        }
                        let q = q as u64;
                        iv.push((q << sh, (q + 1) << sh));
                    }
                    insert_intervals(acc, iv);
                    *prev = e;
                });
        }
        let res: Vec<(Unit, RoaringBitmap)> = units
            .into_par_iter()
            .zip(acc.into_par_iter())
            .map(|((u, b), acc)| {
                let mut r = b | acc;
                r.optimize();
                (u, r)
            })
            .collect();
        out.extend(res);
    }
    out
}
