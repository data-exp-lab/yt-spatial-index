//! A frozen copy of `coarsen_units` as of 2026-12-07 (before streaming
//! coarsening, TODO item 11), used as an oracle: any rewrite of
//! `crate::coarsen::coarsen_units` must give exactly the same sets.
//!
//! Sequential (`iter` instead of `par_iter`) but otherwise unchanged; the
//! parallelism never affected the result. Don't "fix" this copy: if the
//! intended output ever changes on purpose, replace it with the new version.

use std::collections::BTreeMap;

use roaring::RoaringBitmap;

use super::{blob, key, Rng};
use crate::coarsen::coarsen_units;
use crate::index::Unit;
use crate::morton::insert_intervals;

fn reference(
    prim: BTreeMap<Unit, RoaringBitmap>,
    n: u32,
    lmin: u32,
) -> BTreeMap<Unit, RoaringBitmap> {
    let mut by_type: BTreeMap<String, Vec<(Unit, RoaringBitmap)>> = BTreeMap::new();
    for ((r, t), b) in prim {
        by_type.entry(t.clone()).or_default().push(((r, t), b));
    }
    let mut out = BTreeMap::new();
    for (_, units) in by_type {
        let levels: Vec<u32> = (lmin..=n).collect();
        let pref: Vec<Vec<RoaringBitmap>> = units
            .iter()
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
        for ((u, b), p) in units.iter().zip(pref.iter()) {
            let mut r = b - &excl[levels.len() - 1];
            let mut iv = Vec::new();
            let mut prev: Option<RoaringBitmap> = None;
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
            out.insert(u.clone(), r);
        }
    }
    out
}

/// Several ptypes; blobs of different sizes, some overlapping across chunks
/// of the same type, some across types; a unit with one key; an empty unit.
fn data(n: u32, seed: u64) -> BTreeMap<Unit, RoaringBitmap> {
    let mut rng = Rng::new(seed);
    let mut m = BTreeMap::new();
    let keys = |pts: Vec<[f64; 3]>| -> RoaringBitmap { pts.iter().map(|&p| key(p, n)).collect() };
    for c in 0..8u32 {
        let centre = rng.point();
        let half = rng.range(0.01, 0.15);
        m.insert(
            (c, "dm".to_string()),
            keys(blob(&mut rng, centre, half, 1500)),
        );
        if c % 2 == 0 {
            // gas around the same centre: overlaps dm (other type) only
            m.insert(
                (c, "gas".to_string()),
                keys(blob(&mut rng, centre, half, 800)),
            );
        }
    }
    // two stars chunks sharing one region: forced non-exclusive blocks
    m.insert(
        (20, "stars".to_string()),
        keys(blob(&mut rng, [0.5; 3], 0.05, 500)),
    );
    m.insert(
        (21, "stars".to_string()),
        keys(blob(&mut rng, [0.52; 3], 0.05, 500)),
    );
    m.insert((30, "bh".to_string()), keys(vec![[0.9, 0.1, 0.4]]));
    m.insert((31, "bh".to_string()), RoaringBitmap::new());
    m
}

#[test]
fn streaming_matches_reference() {
    for (n, lmins) in [
        (6, vec![0, 3, 6]),
        (8, vec![0, 2, 5, 8]),
        (10, vec![4, 6, 7]),
    ] {
        for seed in [1, 2] {
            let input = data(n, seed);
            for &lmin in &lmins {
                let want = reference(input.clone(), n, lmin);
                let got = coarsen_units(input.clone(), n, lmin);
                assert_eq!(got.len(), want.len(), "n={n} lmin={lmin} seed={seed}");
                for (u, w) in &want {
                    assert_eq!(
                        got.get(u),
                        Some(w),
                        "n={n} lmin={lmin} seed={seed} unit {u:?}"
                    );
                }
            }
        }
    }
}
