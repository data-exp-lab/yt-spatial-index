//! `keys(chunk, ptype, kernel)` (TODO item 5): the raw Morton keys of a unit.

use super::{blob, Rng};
use crate::index::Builder;
use crate::morton::{cell, morton};

const LEFT: [f64; 3] = [-200.0, -50.0, 0.0];
const RIGHT: [f64; 3] = [200.0, 50.0, 100.0];

fn code(u: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|ax| LEFT[ax] + u[ax] * (RIGHT[ax] - LEFT[ax]))
}

fn key_of(p: [f64; 3], n: u32) -> u32 {
    let u = [0, 1, 2].map(|ax| (p[ax] - LEFT[ax]) / (RIGHT[ax] - LEFT[ax]));
    morton(cell(u[0], n), cell(u[1], n), cell(u[2], n)) as u32
}

struct Data {
    dm: Vec<Vec<[f64; 3]>>,
    gas: Vec<Vec<[f64; 3]>>,
    h: Vec<Vec<f64>>,
}

fn data() -> Data {
    let mut rng = Rng::new(200);
    let centres = [[0.2, 0.3, 0.4], [0.7, 0.6, 0.5], [0.5, 0.8, 0.2]];
    let mut d = Data {
        dm: vec![],
        gas: vec![],
        h: vec![],
    };
    for c in centres {
        d.dm.push(blob(&mut rng, c, 0.05, 500).into_iter().map(code).collect());
        d.gas
            .push(blob(&mut rng, c, 0.05, 500).into_iter().map(code).collect());
        d.h.push((0..500).map(|_| rng.range(0.1, 2.0)).collect());
    }
    d
}

fn builder(d: &Data) -> Builder {
    let mut ix = Builder::new(8, 8, 2, LEFT, RIGHT, [true; 3]).unwrap();
    for c in 0..d.dm.len() {
        ix.add(c as u32, "dm".into(), &d.dm[c], None).unwrap();
        ix.add(c as u32, "gas".into(), &d.gas[c], Some(&d.h[c]))
            .unwrap();
    }
    ix
}

fn is_sorted_unique(v: &[u32]) -> bool {
    v.windows(2).all(|w| w[0] < w[1])
}

#[test]
fn primary_keys_are_exactly_the_particle_cells() {
    let d = data();
    let ix = builder(&d).finalize(None);
    for (c, dm) in d.dm.iter().enumerate() {
        let mut want: Vec<u32> = dm.iter().map(|p| key_of(*p, 8)).collect();
        want.sort_unstable();
        want.dedup();
        assert_eq!(ix.keys(c as u32, "dm", false), want, "chunk {c}");
    }
}

#[test]
fn keys_are_sorted_unique_and_in_the_key_space() {
    let d = data();
    for coarsen in [None, Some(3)] {
        let ix = builder(&d).finalize(coarsen);
        for c in 0..3u32 {
            for (t, kernel) in [("dm", false), ("gas", false), ("gas", true)] {
                let k = ix.keys(c, t, kernel);
                assert!(!k.is_empty(), "{c} {t} {kernel}");
                assert!(is_sorted_unique(&k), "{c} {t} {kernel}");
                assert!(*k.last().unwrap() < 1 << 24, "{c} {t} {kernel}");
            }
        }
    }
}

#[test]
fn missing_units_have_no_keys() {
    let d = data();
    let ix = builder(&d).finalize(None);
    assert!(ix.keys(99, "dm", false).is_empty(), "unknown chunk");
    assert!(ix.keys(0, "stars", false).is_empty(), "unknown ptype");
    assert!(ix.keys(0, "dm", true).is_empty(), "dm has no kernels");
}

#[test]
fn kernel_keys_contain_the_primary_keys() {
    let d = data();
    let ix = builder(&d).finalize(None);
    for c in 0..3u32 {
        let prim = ix.keys(c, "gas", false);
        let kern = ix.keys(c, "gas", true);
        assert!(prim.iter().all(|k| kern.binary_search(k).is_ok()), "{c}");
        assert!(kern.len() > prim.len(), "kernels reach further, {c}");
    }
}

#[test]
fn coarsened_keys_are_a_superset() {
    let d = data();
    let fine = builder(&d).finalize(None);
    let coarse = builder(&d).finalize(Some(3));
    for c in 0..3u32 {
        let (f, k) = (fine.keys(c, "dm", false), coarse.keys(c, "dm", false));
        assert!(f.iter().all(|x| k.binary_search(x).is_ok()), "{c}");
    }
}

#[test]
fn adding_twice_is_the_union_of_keys() {
    let d = data();
    let (a, b) = d.dm[0].split_at(200);
    let mut split = Builder::new(8, 8, 2, LEFT, RIGHT, [true; 3]).unwrap();
    split.add(0, "dm".into(), a, None).unwrap();
    split.add(0, "dm".into(), b, None).unwrap();
    let mut whole = Builder::new(8, 8, 2, LEFT, RIGHT, [true; 3]).unwrap();
    whole.add(0, "dm".into(), &d.dm[0], None).unwrap();
    assert_eq!(
        split.finalize(None).keys(0, "dm", false),
        whole.finalize(None).keys(0, "dm", false)
    );
}

/// Every key a unit has is found by `select_ranges` on that key.
#[test]
fn keys_agree_with_select_ranges() {
    let d = data();
    let ix = builder(&d).finalize(Some(3));
    for c in 0..3u32 {
        for k in ix.keys(c, "dm", false).into_iter().step_by(37) {
            let k = k as u64;
            let (prim, _) = ix.select_ranges(&[(k, k + 1)], None).unwrap();
            assert!(prim["dm"].contains(&c), "chunk {c} key {k}");
        }
    }
}
