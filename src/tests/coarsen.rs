use std::collections::BTreeMap;

use roaring::RoaringBitmap;

use super::{blob, key, Rng};
use crate::coarsen::coarsen_units;

type Units = BTreeMap<(u32, String), RoaringBitmap>; // (chunk, ptype) -> keys

fn unit(chunk: u32, ptype: &str) -> (u32, String) {
    (chunk, ptype.to_string())
}

const N: u32 = 7;

fn keys_of(pts: &[[f64; 3]]) -> RoaringBitmap {
    pts.iter().map(|&p| key(p, N)).collect()
}

/// Three well-separated "dm" blobs, plus a "gas" blob sitting on top of
/// chunk 0's region.
fn units() -> Units {
    let mut rng = Rng::new(20);
    let mut u = Units::new();
    u.insert(
        unit(0, "dm"),
        keys_of(&blob(&mut rng, [0.2, 0.2, 0.2], 0.08, 3000)),
    );
    u.insert(
        unit(1, "dm"),
        keys_of(&blob(&mut rng, [0.7, 0.3, 0.6], 0.08, 3000)),
    );
    u.insert(
        unit(2, "dm"),
        keys_of(&blob(&mut rng, [0.4, 0.8, 0.8], 0.08, 3000)),
    );
    u.insert(
        unit(3, "gas"),
        keys_of(&blob(&mut rng, [0.2, 0.2, 0.2], 0.08, 3000)),
    );
    u
}

/// Two "dm" blobs that overlap.
fn overlapping() -> Units {
    let mut rng = Rng::new(21);
    let mut u = Units::new();
    u.insert(
        unit(0, "dm"),
        keys_of(&blob(&mut rng, [0.45, 0.5, 0.5], 0.1, 4000)),
    );
    u.insert(
        unit(1, "dm"),
        keys_of(&blob(&mut rng, [0.55, 0.5, 0.5], 0.1, 4000)),
    );
    u
}

#[test]
fn empty_input_is_empty() {
    assert!(coarsen_units(Units::new(), N, 3, 0.0).is_empty());
}

#[test]
fn keeps_every_unit() {
    let before = units();
    let after = coarsen_units(before.clone(), N, 3, 0.0);
    assert_eq!(
        before.keys().collect::<Vec<_>>(),
        after.keys().collect::<Vec<_>>()
    );
}

#[test]
fn every_original_key_is_still_covered() {
    for (before, lmin) in [(units(), 3), (overlapping(), 2), (units(), 0)] {
        let after = coarsen_units(before.clone(), N, lmin, 0.0);
        for (u, b) in &before {
            assert!(b.is_subset(&after[u]), "unit {u:?} lost keys");
        }
    }
}

/// Keys a unit gains must not hold particles of another unit of the same type.
#[test]
fn claimed_blocks_are_exclusive_within_a_ptype() {
    for before in [units(), overlapping()] {
        let after = coarsen_units(before.clone(), N, 2, 0.0);
        for (u, b) in &before {
            let gained = &after[u] - b;
            for (v, other) in &before {
                if v != u && v.1 == u.1 {
                    assert!(gained.is_disjoint(other), "{u:?} claimed keys of {v:?}");
                }
            }
        }
    }
}

#[test]
fn ptypes_coarsen_independently() {
    let with = coarsen_units(units(), N, 3, 0.0);
    let mut alone = units();
    alone.remove(&unit(3, "gas"));
    let without = coarsen_units(alone, N, 3, 0.0);
    for c in 0..3 {
        assert_eq!(with[&unit(c, "dm")], without[&unit(c, "dm")], "chunk {c}");
    }
}

#[test]
fn well_separated_blobs_get_smaller() {
    let before = units();
    let after = coarsen_units(before.clone(), N, 3, 0.0);
    let size = |m: &Units| m.values().map(|b| b.serialized_size()).sum::<usize>();
    assert!(
        size(&after) * 2 < size(&before),
        "{} vs {}",
        size(&after),
        size(&before)
    );
}

#[test]
fn lmin_equal_to_order_changes_nothing() {
    let before = units();
    assert_eq!(coarsen_units(before.clone(), N, N, 0.0), before);
}

#[test]
fn a_lone_unit_with_lmin_zero_claims_the_whole_domain() {
    let mut u = Units::new();
    u.insert(unit(0, "dm"), [5u32, 6, 1000].into_iter().collect());
    let after = coarsen_units(u, N, 0, 0.0);
    assert_eq!(after[&unit(0, "dm")].len(), 1 << (3 * N));
}

#[test]
fn blocks_are_no_coarser_than_lmin() {
    // two units in opposite corners; with lmin = 1 neither may take more
    // than its own octant
    let mut u = Units::new();
    u.insert(unit(0, "dm"), [key([0.1; 3], N)].into_iter().collect());
    u.insert(unit(1, "dm"), [key([0.9; 3], N)].into_iter().collect());
    let after = coarsen_units(u, N, 1, 0.0);
    let octant = 1u64 << (3 * (N - 1));
    assert_eq!(after[&unit(0, "dm")].len(), octant);
    assert_eq!(after[&unit(0, "dm")].min(), Some(0));
    assert_eq!(after[&unit(1, "dm")].len(), octant);
    assert_eq!(after[&unit(1, "dm")].max(), Some((1 << (3 * N)) - 1));
}

#[test]
fn min_fill_is_still_conservative_and_tighter() {
    let before = units();
    let loose = coarsen_units(before.clone(), N, 2, 0.0);
    let tight = coarsen_units(before.clone(), N, 2, 1.0);
    for (u, b) in &before {
        assert!(b.is_subset(&tight[u]), "unit {u:?} lost keys");
        assert!(tight[u].is_subset(&loose[u]), "unit {u:?}");
    }
}
