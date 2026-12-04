use roaring::RoaringBitmap;

use super::{in_domain, key, wrap, Rng};
use crate::kernel::kernel_bitmap;

const PER: [bool; 3] = [true; 3];
const NONPER: [bool; 3] = [false; 3];

fn one(p: [f64; 3], r: f64, n: u32, gmax: u32, extra: u32, periodic: [bool; 3]) -> RoaringBitmap {
    kernel_bitmap(&[p], &[r], n, gmax, extra, periodic)
}

#[test]
fn empty_input_is_empty() {
    assert!(kernel_bitmap(&[], &[], 8, 8, 2, PER).is_empty());
}

#[test]
fn tiny_kernel_covers_own_cell() {
    let p = [0.3141, 0.5926, 0.5358];
    let b = one(p, 1e-12, 8, 8, 2, PER);
    assert!(b.contains(key(p, 8)));
}

#[test]
fn huge_kernel_covers_everything() {
    let b = one([0.5; 3], 2.0, 6, 6, 2, PER);
    assert_eq!(b.len(), 1 << 18);
}

/// Every point within distance r of a particle (inside the domain) is covered.
#[test]
fn covers_every_point_in_the_kernel_nonperiodic() {
    let mut rng = Rng::new(1);
    let n = 7;
    let pts: Vec<[f64; 3]> = (0..200).map(|_| rng.point()).collect();
    let h: Vec<f64> = (0..200).map(|_| rng.range(0.001, 0.08)).collect();
    let b = kernel_bitmap(&pts, &h, n, n, 2, NONPER);
    for (p, &r) in pts.iter().zip(&h) {
        for _ in 0..50 {
            let q = rng.in_ball(*p, r);
            if in_domain(q) {
                assert!(b.contains(key(q, n)), "p={p:?} r={r} q={q:?}");
            }
        }
    }
}

#[test]
fn covers_every_point_in_the_kernel_periodic() {
    let mut rng = Rng::new(2);
    let n = 7;
    // particles near faces and corners, so many kernels wrap
    let pts: Vec<[f64; 3]> = (0..200)
        .map(|_| {
            [0.0, 0.0, 0.0].map(|_: f64| {
                if rng.f64() < 0.5 {
                    rng.range(0.0, 0.05)
                } else {
                    rng.range(0.95, 1.0)
                }
            })
        })
        .collect();
    let h: Vec<f64> = (0..200).map(|_| rng.range(0.001, 0.1)).collect();
    let b = kernel_bitmap(&pts, &h, n, n, 2, PER);
    for (p, &r) in pts.iter().zip(&h) {
        for _ in 0..50 {
            let q = wrap(rng.in_ball(*p, r));
            assert!(b.contains(key(q, n)), "p={p:?} r={r} q={q:?}");
        }
    }
}

#[test]
fn periodic_kernel_wraps_low_face() {
    let p = [0.01, 0.5, 0.5];
    let far = key([0.99, 0.5, 0.5], 8);
    assert!(one(p, 0.05, 8, 8, 2, PER).contains(far));
    assert!(!one(p, 0.05, 8, 8, 2, NONPER).contains(far));
}

#[test]
fn periodic_kernel_wraps_high_face() {
    let p = [0.5, 0.5, 0.99];
    let far = key([0.5, 0.5, 0.01], 8);
    assert!(one(p, 0.05, 8, 8, 2, PER).contains(far));
    assert!(!one(p, 0.05, 8, 8, 2, NONPER).contains(far));
}

#[test]
fn periodicity_is_per_axis() {
    // near the low x face and the low y face; only y is periodic
    let p = [0.01, 0.01, 0.5];
    let b = one(p, 0.05, 8, 8, 2, [false, true, true]);
    assert!(b.contains(key([0.01, 0.99, 0.5], 8)), "y should wrap");
    assert!(!b.contains(key([0.99, 0.01, 0.5], 8)), "x must not wrap");
    assert!(
        !b.contains(key([0.99, 0.99, 0.5], 8)),
        "x must not wrap (corner)"
    );
}

#[test]
fn periodic_corner_kernel_reaches_all_eight_corners() {
    let b = one([0.005; 3], 0.02, 8, 8, 2, PER);
    for c in 0..8 {
        let q = [c >> 2, (c >> 1) & 1, c & 1].map(|bit| if bit == 1 { 0.995 } else { 0.005 });
        assert!(b.contains(key(q, 8)), "corner {q:?}");
    }
}

/// With kernel_order g < n, the bitmap is a union of whole level-g blocks.
#[test]
fn blocks_are_no_finer_than_kernel_order() {
    let mut rng = Rng::new(3);
    let (n, g) = (7, 4);
    let pts: Vec<[f64; 3]> = (0..300).map(|_| rng.point()).collect();
    let h: Vec<f64> = (0..300).map(|_| rng.range(0.0001, 0.01)).collect();
    let b = kernel_bitmap(&pts, &h, n, g, 2, PER);
    let block = 1u32 << (3 * (n - g));
    for k in b.iter().step_by(97) {
        let lo = k / block * block;
        assert_eq!(b.range_cardinality(lo..lo + block), block as u64, "key {k}");
    }
}

/// Coarser kernel_order means coarser cells: a superset of the finer cover.
#[test]
fn coarser_kernel_order_is_a_superset() {
    let mut rng = Rng::new(4);
    let pts: Vec<[f64; 3]> = (0..300).map(|_| rng.point()).collect();
    let h: Vec<f64> = (0..300).map(|_| rng.range(0.0005, 0.05)).collect();
    let fine = kernel_bitmap(&pts, &h, 8, 8, 2, PER);
    let coarse = kernel_bitmap(&pts, &h, 8, 4, 2, PER);
    assert!(fine.is_subset(&coarse));
    assert!(coarse.len() > fine.len());
}

/// More `extra` levels means finer cells: a subset of the coarser cover.
#[test]
fn more_extra_levels_is_a_subset() {
    let mut rng = Rng::new(5);
    let pts: Vec<[f64; 3]> = (0..300).map(|_| rng.point()).collect();
    let h: Vec<f64> = (0..300).map(|_| rng.range(0.005, 0.05)).collect();
    let loose = kernel_bitmap(&pts, &h, 8, 8, 0, PER);
    let tight = kernel_bitmap(&pts, &h, 8, 8, 3, PER);
    assert!(tight.is_subset(&loose));
    assert!(tight.len() < loose.len());
}

/// Batching (particles are processed in chunks of 2^14) must not change the result.
#[test]
fn result_is_the_union_of_single_particle_covers() {
    let mut rng = Rng::new(6);
    let pts: Vec<[f64; 3]> = (0..20_000).map(|_| rng.point()).collect();
    let h: Vec<f64> = (0..20_000).map(|_| rng.range(0.0001, 0.003)).collect();
    let all = kernel_bitmap(&pts, &h, 6, 6, 2, PER);
    let mut union = RoaringBitmap::new();
    for (p, &r) in pts.iter().zip(&h) {
        union |= one(*p, r, 6, 6, 2, PER);
    }
    assert_eq!(all, union);
}
