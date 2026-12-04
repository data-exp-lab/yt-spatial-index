use std::collections::BTreeMap;

use roaring::RoaringBitmap;

use crate::index::Unit;
use crate::morton::insert_intervals;
use rayon::prelude::*;

pub(crate) fn coarsen_units(
    prim: BTreeMap<Unit, RoaringBitmap>,
    n: u32,
    lmin: u32,
    min_fill: f64,
) -> BTreeMap<Unit, RoaringBitmap> {
    let mut by_type: BTreeMap<String, Vec<(Unit, RoaringBitmap)>> = BTreeMap::new();
    for ((r, t), b) in prim {
        by_type.entry(t.clone()).or_default().push(((r, t), b));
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
                                child.range_cardinality(a as u32..=(a + kids - 1) as u32) as f64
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
                (u.clone(), r)
            })
            .collect();
        out.extend(res);
    }
    out
}
