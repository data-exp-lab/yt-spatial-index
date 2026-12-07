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
    let mut by_type: BTreeMap<String, Vec<(Unit, RoaringBitmap)>> = BTreeMap::new();
    // (r, t) is a Unit, b is a RoaringBitmap of keys.  We want to coarsen the keys for each unit, and then
    // make a new RoaringBitmap of the coarsened keys for each unit.
    for ((r, t), b) in prim {
        by_type.entry(t.clone()).or_default().push(((r, t), b));
    }
    let mut out = BTreeMap::new();
    // We should change this to have  an outermost level loop.  In that
    // level, instead of a Vec<Vec<RoaringBitmap>>, we should have a
    // Vec<Vec<RoaringBitmap>>.  Then we can parallelize over the levels,
    // and then over the units.  That will be more efficient for large
    // numbers of units. We walk down and make maps of where the bitmap
    // starts becoming exclusive for a given unit.  It's an implicit, flat
    // octree.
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
                    let e = &p[li] & &excl[li];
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
                (u.clone(), r)
            })
            .collect();
        out.extend(res);
    }
    out
}
