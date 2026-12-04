use roaring::RoaringBitmap;

use crate::morton::{cell, insert_intervals, morton, spread};

// ------------------------------------------------------------------ spread

#[test]
fn spread_known_values() {
    assert_eq!(spread(0), 0);
    assert_eq!(spread(1), 1);
    assert_eq!(spread(0b10), 0b1000);
    assert_eq!(spread(0b11), 0b1001);
    assert_eq!(spread(0b101), 0b1_000_001);
    assert_eq!(spread(0x1F_FFFF), 0x1249_2492_4924_9249);
}

#[test]
fn spread_ignores_bits_above_21() {
    assert_eq!(spread(1 << 21), 0);
    assert_eq!(spread(0x3F_FFFF), spread(0x1F_FFFF));
}

#[test]
fn spread_puts_bits_every_third_position() {
    for v in [1u64, 2, 3, 0x155, 0xAAAA, 0x1F_FFFF, 1023, 700] {
        let s = spread(v);
        assert_eq!(s & !0x1249_2492_4924_9249, 0, "v = {v}");
        assert_eq!(s.count_ones(), v.count_ones(), "v = {v}");
    }
}

// ------------------------------------------------------------------ morton

/// Reference values from yt.utilities.lib.geometry_utils.get_morton_indices.
#[test]
fn morton_matches_yt() {
    let cases: [([u64; 3], u64); 12] = [
        ([0, 0, 0], 0),
        ([1, 0, 0], 4),
        ([0, 1, 0], 2),
        ([0, 0, 1], 1),
        ([1, 1, 1], 7),
        ([3, 5, 7], 239),
        ([1023, 0, 0], 613566756),
        ([0, 0, 1023], 153391689),
        ([1023, 1023, 1023], 1073741823),
        ([512, 256, 128], 572522496),
        ([700, 13, 999], 698797515),
        ([123, 456, 789], 190471269),
    ];
    for ([x, y, z], want) in cases {
        assert_eq!(morton(x, y, z), want, "({x}, {y}, {z})");
    }
}

#[test]
fn morton_is_a_bijection_at_order_3() {
    let mut seen = vec![false; 512];
    for x in 0..8 {
        for y in 0..8 {
            for z in 0..8 {
                let m = morton(x, y, z) as usize;
                assert!(m < 512);
                assert!(!seen[m], "duplicate key {m}");
                seen[m] = true;
            }
        }
    }
}

/// The property everything rests on: dropping 3 bits gives the parent cell,
/// so a cell at level l is the key range [m << 3(N-l), (m+1) << 3(N-l)).
#[test]
fn morton_shift_by_three_is_parent() {
    for (x, y, z) in [(5u64, 9, 12), (1023, 1, 512), (0, 7, 3), (77, 300, 1000)] {
        assert_eq!(morton(x, y, z) >> 3, morton(x >> 1, y >> 1, z >> 1));
    }
}

// ------------------------------------------------------------------ cell

#[test]
fn cell_bins_are_half_open() {
    assert_eq!(cell(0.0, 4), 0);
    assert_eq!(cell(0.5, 1), 1);
    assert_eq!(cell(0.5 - 1e-12, 1), 0);
    assert_eq!(cell(0.25, 2), 1);
    assert_eq!(cell(0.75, 2), 3);
}

#[test]
fn cell_clamps_out_of_range() {
    assert_eq!(cell(-0.3, 4), 0);
    assert_eq!(cell(1.0, 4), 15);
    assert_eq!(cell(7.0, 4), 15);
    assert_eq!(cell(1.0 - 1e-15, 10), 1023);
}

#[test]
fn cell_level_zero_is_always_zero() {
    for p in [0.0, 0.3, 0.999, 1.0, -1.0] {
        assert_eq!(cell(p, 0), 0);
    }
}

// ------------------------------------------------------------------ insert_intervals

fn bitmap_of(iv: Vec<(u64, u64)>) -> RoaringBitmap {
    let mut b = RoaringBitmap::new();
    insert_intervals(&mut b, iv);
    b
}

#[test]
fn insert_intervals_merges_overlapping_and_adjacent() {
    let b = bitmap_of(vec![(10, 20), (40, 41), (20, 30), (25, 27), (0, 5)]);
    let want: RoaringBitmap = (0..5).chain(10..30).chain(40..41).collect();
    assert_eq!(b, want);
}

#[test]
fn insert_intervals_ends_are_exclusive() {
    let b = bitmap_of(vec![(100, 108)]);
    assert!(b.contains(100) && b.contains(107));
    assert!(!b.contains(99) && !b.contains(108));
    assert_eq!(b.len(), 8);
}

#[test]
fn insert_intervals_empty_is_noop() {
    let mut b: RoaringBitmap = [3, 4].into_iter().collect();
    insert_intervals(&mut b, Vec::new());
    assert_eq!(b.len(), 2);
}

#[test]
fn insert_intervals_adds_to_existing() {
    let mut b: RoaringBitmap = [1000].into_iter().collect();
    insert_intervals(&mut b, vec![(0, 2)]);
    assert_eq!(b.iter().collect::<Vec<_>>(), vec![0, 1, 1000]);
}

#[test]
fn insert_intervals_whole_order_10_domain() {
    let b = bitmap_of(vec![(0, 1 << 30)]);
    assert_eq!(b.len(), 1 << 30);
    assert_eq!(b.max(), Some((1 << 30) - 1));
}
