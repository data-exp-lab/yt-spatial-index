use std::collections::BTreeSet;

use super::{in_domain, key, wrap, Rng};
use crate::morton::morton;
use roaring::RoaringBitmap;

use crate::select::{selector_bitmap, Sel};

const BUDGET: usize = 65536;
const PER: [bool; 3] = [true; 3];
const NONPER: [bool; 3] = [false; 3];

/// `selector_bitmap` with a `Sel` as the classifier, as `Index::select` calls it.
fn bitmap(sel: &Sel, n: u32, budget: usize) -> RoaringBitmap {
    selector_bitmap(|lo, hi| sel.classify(lo, hi), n, budget)
}

// ------------------------------------------------------------------ classify

#[test]
fn box_classify() {
    let sel = Sel::Box {
        lo: [0.25; 3],
        hi: [0.75; 3],
        periodic: NONPER,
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
        r: [0.2; 3],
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
        r: [0.1; 3],
        periodic: PER,
    };
    let non = Sel::Sphere {
        c,
        r: [0.1; 3],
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
    let b = bitmap(
        &Sel::Box {
            lo: [0.0; 3],
            hi: [1.0; 3],
            periodic: NONPER,
        },
        6,
        BUDGET,
    );
    assert_eq!(b.len(), 1 << 18);
}

#[test]
fn aligned_octant_box_is_exact() {
    // [0, 0.5)^3 is the first octant: keys [0, 8^(n-1))
    let b = bitmap(
        &Sel::Box {
            lo: [0.0; 3],
            hi: [0.5; 3],
            periodic: NONPER,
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
    let b = bitmap(
        &Sel::Box {
            lo,
            hi,
            periodic: NONPER,
        },
        n,
        BUDGET,
    );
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
        let b = bitmap(
            &Sel::Box {
                lo,
                hi,
                periodic: NONPER,
            },
            n,
            BUDGET,
        );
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
        let b = bitmap(
            &Sel::Sphere {
                c,
                r: [r; 3],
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
        let b = bitmap(
            &Sel::Sphere {
                c,
                r: [r; 3],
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
    let b = bitmap(
        &Sel::Sphere {
            c: [0.5; 3],
            r: [0.05; 3],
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
        bitmap(
            &Sel::Sphere {
                c,
                r: [0.05; 3],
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
            r: [r; 3],
            periodic: PER,
        };
        let exact = bitmap(&sel, 8, BUDGET);
        let rough = bitmap(&sel, 8, 8);
        assert!(exact.is_subset(&rough));
    }
}

#[test]
fn higher_order_is_no_coarser() {
    // the same sphere at order 8 covers no more volume than at order 5
    let sel = Sel::Sphere {
        c: [0.4, 0.6, 0.5],
        r: [0.1; 3],
        periodic: PER,
    };
    let coarse = bitmap(&sel, 5, BUDGET);
    let fine = bitmap(&sel, 8, BUDGET);
    // compare volumes as fractions of the domain
    let vol = |len: u64, n: u32| len as f64 / (1u64 << (3 * n)) as f64;
    assert!(vol(fine.len(), 8) <= vol(coarse.len(), 5));
    // and every fine key's parent at order 5 is in the coarse set
    for k in fine.iter().step_by(31) {
        assert!(coarse.contains(k >> 9));
    }
}

// ------------------------------------------------------------------ ellipsoids
//
// A code-unit sphere in a non-cubic domain is an ellipsoid in normalized
// units: radii r / width per axis.

#[test]
fn ellipsoid_classify() {
    let sel = Sel::Sphere {
        c: [0.5; 3],
        r: [0.4, 0.1, 0.1],
        periodic: NONPER,
    };
    // far along x but still inside: (0.35/0.4)^2 + 2 (0.02/0.1)^2 < 1
    assert_eq!(
        sel.classify([0.8, 0.48, 0.48], [0.85, 0.52, 0.52]),
        (true, false)
    );
    // only 0.15 away along y, but that is 1.5 y-radii: outside
    assert_eq!(
        sel.classify([0.5, 0.65, 0.5], [0.55, 0.7, 0.55]),
        (false, true)
    );
    // straddles the x tip at 0.9
    assert_eq!(
        sel.classify([0.85, 0.45, 0.45], [0.95, 0.55, 0.55]),
        (false, false)
    );
}

#[test]
fn ellipsoid_covers_points_inside() {
    let mut rng = Rng::new(14);
    let n = 7;
    for periodic in [PER, NONPER] {
        for _ in 0..20 {
            let c = rng.point();
            let r = [
                rng.range(0.01, 0.3),
                rng.range(0.01, 0.3),
                rng.range(0.01, 0.3),
            ];
            let b = bitmap(&Sel::Sphere { c, r, periodic }, n, BUDGET);
            for _ in 0..200 {
                let u = rng.in_ball([0.0; 3], 1.0);
                let q = [0, 1, 2].map(|ax| c[ax] + r[ax] * u[ax]);
                let q = if periodic == PER { wrap(q) } else { q };
                if in_domain(q) {
                    assert!(b.contains(key(q, n)), "c {c:?} r {r:?} q {q:?}");
                }
            }
        }
    }
}

#[test]
fn ellipsoid_excludes_cells_outside_its_short_axis() {
    let sel = Sel::Sphere {
        c: [0.5; 3],
        r: [0.4, 0.05, 0.05],
        periodic: NONPER,
    };
    let b = bitmap(&sel, 6, BUDGET);
    assert!(
        b.contains(key([0.85, 0.5, 0.5], 6)),
        "long axis reaches 0.9"
    );
    assert!(
        !b.contains(key([0.5, 0.7, 0.5], 6)),
        "short axis stops at 0.55"
    );
}

#[test]
fn ellipsoid_wraps_only_on_periodic_axes() {
    let c = [0.02, 0.02, 0.5];
    let r = [0.05, 0.1, 0.05];
    let sel = |periodic| bitmap(&Sel::Sphere { c, r, periodic }, 7, BUDGET);
    let wrapped_x = key([0.99, 0.02, 0.5], 7);
    let wrapped_y = key([0.02, 0.95, 0.5], 7);
    let only_y = sel([false, true, true]);
    assert!(!only_y.contains(wrapped_x) && only_y.contains(wrapped_y));
    let only_x = sel([true, false, true]);
    assert!(only_x.contains(wrapped_x) && !only_x.contains(wrapped_y));
}

// ------------------------------------------------------------------ periodic boxes (TODO item 12)
//
// Unit coordinates, as `Sel` sees them. A box may extend up to one width past
// the domain on a periodic axis and wraps there; on other axes it is clipped.
// Each axis wraps independently (a box across a corner has images shifted on
// two or three axes at once).

/// Through `Sel::new_box`, as `select_box` builds it: on periodic axes the
/// box is moved so its low edge is in [0, 1), which `classify` relies on.
fn pbox(lo: [f64; 3], hi: [f64; 3], periodic: [bool; 3]) -> Sel {
    Sel::new_box(lo, hi, periodic)
}

#[test]
fn periodic_box_classify_sees_images() {
    // box across the low x face; the node sits just inside the high x face
    let (lo, hi) = ([-0.1, 0.4, 0.4], [0.05, 0.6, 0.6]);
    let node = ([0.95, 0.45, 0.45], [1.0, 0.55, 0.55]);
    assert_eq!(
        pbox(lo, hi, PER).classify(node.0, node.1),
        (true, false),
        "periodic: inside the +1 image"
    );
    assert!(
        pbox(lo, hi, NONPER).classify(node.0, node.1).1,
        "non-periodic: outside"
    );
    // a node half covered by the image is partial, not inside
    let half = ([0.875, 0.45, 0.45], [1.0, 0.55, 0.55]);
    assert_eq!(pbox(lo, hi, PER).classify(half.0, half.1), (false, false));
    // a box ending exactly at the low face reaches the high side only by wrapping
    let edge = pbox([-0.25, 0.0, 0.0], [0.0, 1.0, 1.0], [true, false, false]);
    assert_eq!(
        edge.classify([0.75, 0.0, 0.0], [1.0, 1.0, 1.0]),
        (true, false)
    );
    assert!(
        edge.classify([0.0, 0.0, 0.0], [0.25, 1.0, 1.0]).1,
        "touching is outside"
    );
}

#[test]
fn periodic_box_wraps_only_on_periodic_axes() {
    let sel = |periodic| {
        bitmap(
            &pbox([-0.03, -0.03, 0.45], [0.03, 0.03, 0.55], periodic),
            7,
            BUDGET,
        )
    };
    let wrapped_x = key([0.99, 0.01, 0.5], 7);
    let wrapped_y = key([0.01, 0.99, 0.5], 7);
    let wrapped_xy = key([0.99, 0.99, 0.5], 7);
    let own = key([0.01, 0.01, 0.5], 7);
    let all = sel(PER);
    assert!(all.contains(own) && all.contains(wrapped_x) && all.contains(wrapped_y));
    assert!(
        all.contains(wrapped_xy),
        "the corner image is shifted on two axes"
    );
    let none = sel(NONPER);
    assert!(none.contains(own));
    assert!(!none.contains(wrapped_x) && !none.contains(wrapped_y) && !none.contains(wrapped_xy));
    let only_y = sel([false, true, true]);
    assert!(!only_y.contains(wrapped_x) && only_y.contains(wrapped_y));
    assert!(!only_y.contains(wrapped_xy));
}

/// Every point of the box, wrapped into the domain on periodic axes (and
/// dropped where it leaves a non-periodic axis), is in the bitmap.
#[test]
fn periodic_box_covers_every_point_of_every_image() {
    let mut rng = Rng::new(190);
    let n = 7;
    for periodic in [PER, [true, false, true], [false, true, false]] {
        for _ in 0..40 {
            let lo = [0, 1, 2].map(|_| rng.range(-0.4, 1.0));
            let hi = lo.map(|v| v + rng.range(0.005, 0.5));
            let b = bitmap(&pbox(lo, hi, periodic), n, BUDGET);
            for _ in 0..200 {
                let p = [0, 1, 2].map(|ax| rng.range(lo[ax], hi[ax]));
                let q = [0, 1, 2].map(|ax| {
                    if periodic[ax] {
                        p[ax].rem_euclid(1.0)
                    } else {
                        p[ax]
                    }
                });
                if !in_domain(q) {
                    continue;
                }
                assert!(
                    b.contains(key(q, n)),
                    "{periodic:?} box {lo:?}..{hi:?} p {p:?}"
                );
            }
        }
    }
}

/// Brute force at order 4: the bitmap is exactly the cells that overlap some
/// image of the box (shifts -1, 0, +1 on periodic axes, chosen per axis).
/// With this budget every descent reaches the finest level, so a cell
/// missing means a node wrongly called outside, and an extra cell means a
/// node wrongly called inside.
#[test]
fn periodic_box_bitmap_is_exactly_the_overlapping_cells() {
    let n = 4u32;
    let m = 1u64 << n;
    let s = 1.0 / m as f64;
    let want = |lo: [f64; 3], hi: [f64; 3], periodic: [bool; 3]| -> BTreeSet<u32> {
        let overlaps = |ax: usize, i: u64| {
            let shifts: &[f64] = if periodic[ax] {
                &[-1.0, 0.0, 1.0]
            } else {
                &[0.0]
            };
            let (a, b) = (i as f64 * s, (i + 1) as f64 * s);
            shifts.iter().any(|k| a < hi[ax] + k && b > lo[ax] + k)
        };
        let mut out = BTreeSet::new();
        for i in 0..m {
            for j in 0..m {
                for k in 0..m {
                    if overlaps(0, i) && overlaps(1, j) && overlaps(2, k) {
                        out.insert(morton(i, j, k) as u32);
                    }
                }
            }
        }
        out
    };
    let mut boxes: Vec<([f64; 3], [f64; 3])> = vec![
        ([-0.1, 0.4, 0.4], [0.05, 0.6, 0.6]), // across the low x face
        ([0.9, -0.2, 0.3], [1.15, 0.1, 0.7]), // across an x-y edge
        ([-0.05, -0.05, -0.05], [0.05, 0.05, 0.05]), // around a corner
        ([1.1, 0.2, 0.2], [1.3, 0.4, 0.4]),   // entirely past the high face
        ([-0.25, 0.0, 0.0], [0.0, 1.0, 1.0]), // ending exactly at the low face
        ([0.25, 0.5, 0.0], [0.75, 1.0, 1.0]), // cell-aligned, inside
        ([0.3, 0.2, 0.2], [1.3, 0.6, 0.6]),   // exactly one width on x
        ([-0.4, 0.2, 0.2], [1.1, 0.6, 0.6]),  // wider than the domain on x
    ];
    let mut rng = Rng::new(191);
    for _ in 0..60 {
        let lo = [0, 1, 2].map(|_| rng.range(-0.5, 1.2));
        let hi = lo.map(|v| v + rng.range(0.01, 0.8));
        boxes.push((lo, hi));
    }
    for periodic in [PER, NONPER, [true, false, true], [false, true, false]] {
        for &(lo, hi) in &boxes {
            let got: BTreeSet<u32> = bitmap(&pbox(lo, hi, periodic), n, BUDGET).iter().collect();
            let want = want(lo, hi, periodic);
            let missing: Vec<_> = want.difference(&got).collect();
            let extra: Vec<_> = got.difference(&want).collect();
            assert!(
                missing.is_empty() && extra.is_empty(),
                "{periodic:?} box {lo:?}..{hi:?}: {} missing (e.g. {:?}), {} extra (e.g. {:?})",
                missing.len(),
                missing.first(),
                extra.len(),
                extra.first()
            );
        }
    }
}

// ------------------------------------------------------------------ closures as classifiers
//
// `selector_bitmap` takes any `Fn(lo, hi) -> (inside, outside) + Sync`, not
// just a `Sel`; `select_callback` relies on this.

#[test]
fn closure_half_space_is_exact() {
    // x < 0.25 at order 4: exactly the cells with i < 4
    let n = 4u32;
    let b = selector_bitmap(
        |lo: [f64; 3], hi: [f64; 3]| (hi[0] <= 0.25, lo[0] >= 0.25),
        n,
        BUDGET,
    );
    let mut want = RoaringBitmap::new();
    for i in 0..4 {
        for j in 0..16 {
            for k in 0..16 {
                want.insert(morton(i, j, k) as u32);
            }
        }
    }
    assert_eq!(b, want);
}

#[test]
fn closure_all_inside_or_all_outside() {
    let all = selector_bitmap(|_, _| (true, false), 5, BUDGET);
    assert_eq!(all.len(), 1 << 15);
    let none = selector_bitmap(|_, _| (false, true), 5, BUDGET);
    assert!(none.is_empty());
}

#[test]
fn closure_matches_sel() {
    // a closure that just forwards to a Sel gives the same bitmap as `bitmap`
    let mut rng = Rng::new(200);
    for _ in 0..10 {
        let sel = Sel::Sphere {
            c: rng.point(),
            r: [rng.range(0.01, 0.3); 3],
            periodic: PER,
        };
        let f = |lo, hi| sel.classify(lo, hi);
        assert_eq!(selector_bitmap(f, 7, BUDGET), bitmap(&sel, 7, BUDGET));
    }
}

/// An always-partial classifier explores the most nodes the budget allows:
/// no level's frontier exceeds `budget`, and what's left is emitted whole.
#[test]
fn budget_bounds_classifier_calls() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    for budget in [8usize, 64, 100, 4096] {
        let calls = AtomicUsize::new(0);
        let b = selector_bitmap(
            |_, _| {
                calls.fetch_add(1, Ordering::Relaxed);
                (false, false)
            },
            8,
            budget,
        );
        assert_eq!(b.len(), 1 << 24, "partial nodes are emitted whole");
        let calls = calls.into_inner();
        // 1 + 8 + ... + 8^L with 8^L <= budget
        let mut want = 0;
        let mut level = 1;
        while level <= budget {
            want += level;
            level *= 8;
        }
        assert_eq!(calls, want, "budget {budget}");
    }
}

/// The classifier sees node boxes in unit coordinates that tile [0, 1)^3.
#[test]
fn classifier_sees_unit_boxes() {
    use std::sync::Mutex;
    let seen = Mutex::new(Vec::new());
    selector_bitmap(
        |lo: [f64; 3], hi: [f64; 3]| {
            seen.lock().unwrap().push((lo, hi));
            (false, false)
        },
        2,
        BUDGET,
    );
    let seen = seen.into_inner().unwrap();
    assert_eq!(seen.len(), 1 + 8 + 64); // stops at level n = 2
    for (lo, hi) in &seen {
        let s = hi[0] - lo[0];
        for ax in 0..3 {
            assert!(lo[ax] >= 0.0 && hi[ax] <= 1.0);
            assert_eq!(hi[ax] - lo[ax], s, "cubic nodes");
        }
    }
    assert!(seen.contains(&([0.0; 3], [1.0; 3])), "the root");
}
