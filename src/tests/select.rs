use super::{in_domain, key, wrap, Rng};
use crate::select::{selector_bitmap, Sel};

const BUDGET: usize = 65536;
const PER: [bool; 3] = [true; 3];
const NONPER: [bool; 3] = [false; 3];

// ------------------------------------------------------------------ classify

#[test]
fn box_classify() {
    let sel = Sel::Box {
        lo: [0.25; 3],
        hi: [0.75; 3],
    };
    assert_eq!(sel.classify([0.25; 3], [0.5; 3]), (true, false), "inside");
    assert_eq!(
        sel.classify([0.0; 3], [0.25; 3]),
        (false, true),
        "touching the low face is outside"
    );
    assert_eq!(
        sel.classify([0.75; 3], [1.0; 3]),
        (false, true),
        "touching the high face is outside"
    );
    assert_eq!(sel.classify([0.0; 3], [0.5; 3]), (false, false), "partial");
}

#[test]
fn sphere_classify() {
    let sel = Sel::Sphere {
        c: [0.5; 3],
        r: 0.2,
        periodic: NONPER,
    };
    assert_eq!(sel.classify([0.45; 3], [0.55; 3]), (true, false), "inside");
    assert_eq!(sel.classify([0.0; 3], [0.1; 3]), (false, true), "outside");
    assert_eq!(sel.classify([0.5; 3], [1.0; 3]), (false, false), "partial");
}

#[test]
fn periodic_sphere_classify_sees_images() {
    let c = [0.02, 0.5, 0.5];
    let node = ([0.9, 0.45, 0.45], [1.0, 0.55, 0.55]);
    let per = Sel::Sphere {
        c,
        r: 0.1,
        periodic: PER,
    };
    let non = Sel::Sphere {
        c,
        r: 0.1,
        periodic: NONPER,
    };
    assert!(
        !per.classify(node.0, node.1).1,
        "periodic: the image overlaps"
    );
    assert!(non.classify(node.0, node.1).1, "non-periodic: outside");
}

// ------------------------------------------------------------------ selector_bitmap

#[test]
fn whole_domain_box_is_every_key() {
    let b = selector_bitmap(
        &Sel::Box {
            lo: [0.0; 3],
            hi: [1.0; 3],
        },
        6,
        BUDGET,
    );
    assert_eq!(b.len(), 1 << 18);
}

#[test]
fn aligned_octant_box_is_exact() {
    // [0, 0.5)^3 is the first octant: keys [0, 8^(n-1))
    let b = selector_bitmap(
        &Sel::Box {
            lo: [0.0; 3],
            hi: [0.5; 3],
        },
        4,
        BUDGET,
    );
    assert_eq!(b.len(), 512);
    assert_eq!(b.min(), Some(0));
    assert_eq!(b.max(), Some(511));
}

#[test]
fn aligned_cell_box_is_one_key() {
    let n = 5;
    let w = 1.0 / 32.0;
    let lo = [3.0 * w, 17.0 * w, 30.0 * w];
    let hi = lo.map(|v| v + w);
    let b = selector_bitmap(&Sel::Box { lo, hi }, n, BUDGET);
    assert_eq!(b.len(), 1);
    assert!(b.contains(key([lo[0] + w / 2.0, lo[1] + w / 2.0, lo[2] + w / 2.0], n)));
}

#[test]
fn box_covers_points_inside() {
    let mut rng = Rng::new(10);
    let n = 7;
    for _ in 0..30 {
        let lo = [
            rng.range(0.0, 0.8),
            rng.range(0.0, 0.8),
            rng.range(0.0, 0.8),
        ];
        let hi = lo.map(|v| v + rng.range(0.001, 0.2));
        let b = selector_bitmap(&Sel::Box { lo, hi }, n, BUDGET);
        for _ in 0..200 {
            let p = [0, 1, 2].map(|ax| rng.range(lo[ax], hi[ax]));
            assert!(b.contains(key(p, n)), "box {lo:?}..{hi:?} p {p:?}");
        }
    }
}

#[test]
fn sphere_covers_points_inside_nonperiodic() {
    let mut rng = Rng::new(11);
    let n = 7;
    for _ in 0..30 {
        let c = rng.point();
        let r = rng.range(0.001, 0.3);
        let b = selector_bitmap(
            &Sel::Sphere {
                c,
                r,
                periodic: NONPER,
            },
            n,
            BUDGET,
        );
        for _ in 0..200 {
            let p = rng.in_ball(c, r);
            if in_domain(p) {
                assert!(b.contains(key(p, n)), "c {c:?} r {r} p {p:?}");
            }
        }
    }
}

#[test]
fn sphere_covers_points_inside_periodic() {
    let mut rng = Rng::new(12);
    let n = 7;
    for _ in 0..30 {
        let c = rng.point();
        let r = rng.range(0.001, 0.3);
        let b = selector_bitmap(
            &Sel::Sphere {
                c,
                r,
                periodic: PER,
            },
            n,
            BUDGET,
        );
        for _ in 0..200 {
            let p = wrap(rng.in_ball(c, r));
            assert!(b.contains(key(p, n)), "c {c:?} r {r} p {p:?}");
        }
    }
}

#[test]
fn small_sphere_excludes_far_cells() {
    let b = selector_bitmap(
        &Sel::Sphere {
            c: [0.5; 3],
            r: 0.05,
            periodic: PER,
        },
        6,
        BUDGET,
    );
    assert!(!b.contains(key([0.1; 3], 6)));
    assert!(!b.contains(key([0.5, 0.5, 0.7], 6)));
    // a sphere of radius 0.05 covers far less than the domain
    assert!(b.len() < (1 << 18) / 100);
}

#[test]
fn periodic_sphere_wraps_only_on_periodic_axes() {
    let c = [0.02, 0.02, 0.5];
    let sel = |periodic| {
        selector_bitmap(
            &Sel::Sphere {
                c,
                r: 0.05,
                periodic,
            },
            7,
            BUDGET,
        )
    };
    let wrapped_x = key([0.99, 0.02, 0.5], 7);
    let wrapped_y = key([0.02, 0.99, 0.5], 7);
    let all = sel(PER);
    assert!(all.contains(wrapped_x) && all.contains(wrapped_y));
    let none = sel(NONPER);
    assert!(!none.contains(wrapped_x) && !none.contains(wrapped_y));
    let only_y = sel([false, true, true]);
    assert!(!only_y.contains(wrapped_x) && only_y.contains(wrapped_y));
}

/// Running out of budget emits partial nodes whole: coarser, never smaller.
#[test]
fn small_budget_is_a_superset() {
    let mut rng = Rng::new(13);
    for _ in 0..10 {
        let c = rng.point();
        let r = rng.range(0.01, 0.2);
        let sel = Sel::Sphere {
            c,
            r,
            periodic: PER,
        };
        let exact = selector_bitmap(&sel, 8, BUDGET);
        let rough = selector_bitmap(&sel, 8, 8);
        assert!(exact.is_subset(&rough));
    }
}

#[test]
fn higher_order_is_no_coarser() {
    // the same sphere at order 8 covers no more volume than at order 5
    let sel = Sel::Sphere {
        c: [0.4, 0.6, 0.5],
        r: 0.1,
        periodic: PER,
    };
    let coarse = selector_bitmap(&sel, 5, BUDGET);
    let fine = selector_bitmap(&sel, 8, BUDGET);
    // compare volumes as fractions of the domain
    let vol = |len: u64, n: u32| len as f64 / (1u64 << (3 * n)) as f64;
    assert!(vol(fine.len(), 8) <= vol(coarse.len(), 5));
    // and every fine key's parent at order 5 is in the coarse set
    for k in fine.iter().step_by(31) {
        assert!(coarse.contains(k >> 9));
    }
}
