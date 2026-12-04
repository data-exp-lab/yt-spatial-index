//! Code units and non-cubic domains: the index maps each axis onto [0, 1)
//! with (p - left) / width, so a code-unit sphere or kernel becomes an
//! ellipsoid in normalized units. Everything here is in code units.

use std::collections::BTreeSet;

use super::Rng;
use crate::error::Error;
use crate::index::{Builder, Finalized, Hits};

const BUDGET: usize = 65536;

/// A 4:1:1 domain.
const LEFT: [f64; 3] = [-200.0, -50.0, -50.0];
const RIGHT: [f64; 3] = [200.0, 50.0, 50.0];

fn width() -> [f64; 3] {
    [0, 1, 2].map(|ax| RIGHT[ax] - LEFT[ax])
}

fn new(periodic: [bool; 3]) -> Builder {
    Builder::new(8, 8, 2, LEFT, RIGHT, periodic).unwrap()
}

fn expect_err<T>(r: Result<T, Error>) -> Error {
    match r {
        Ok(_) => panic!("expected an error"),
        Err(e) => e,
    }
}

/// Distance in code units, using the nearest periodic image on periodic axes.
fn dist(a: [f64; 3], b: [f64; 3], periodic: [bool; 3]) -> f64 {
    let w = width();
    (0..3)
        .map(|ax| {
            let mut d = a[ax] - b[ax];
            if periodic[ax] {
                d -= w[ax] * (d / w[ax]).round();
            }
            d * d
        })
        .sum::<f64>()
        .sqrt()
}

fn chunks_of(h: &Hits, ptype: &str) -> BTreeSet<u32> {
    h.get(ptype)
        .map(|v| v.iter().copied().collect())
        .unwrap_or_default()
}

/// Random point inside the domain.
fn point(rng: &mut Rng) -> [f64; 3] {
    [0, 1, 2].map(|ax| rng.range(LEFT[ax], RIGHT[ax]))
}

struct Chunk {
    dm: Vec<[f64; 3]>,
    gas: Vec<[f64; 3]>,
    h: Vec<f64>,
}

/// Blobs elongated like the domain, some touching the faces.
fn chunks(rng: &mut Rng) -> Vec<Chunk> {
    (0..6)
        .map(|_| {
            let centre = point(rng);
            let mut blob = |count: usize| -> Vec<[f64; 3]> {
                (0..count)
                    .map(|_| {
                        [0, 1, 2].map(|ax| {
                            let half = 0.08 * width()[ax];
                            (centre[ax] + rng.range(-half, half)).clamp(LEFT[ax], RIGHT[ax] - 1e-9)
                        })
                    })
                    .collect()
            };
            let dm = blob(800);
            let gas = blob(800);
            let h = (0..gas.len()).map(|_| rng.range(0.5, 5.0)).collect();
            Chunk { dm, gas, h }
        })
        .collect()
}

fn build(chunks: &[Chunk], periodic: [bool; 3]) -> Finalized {
    let mut ix = new(periodic);
    for (c, ch) in chunks.iter().enumerate() {
        ix.add(c as u32, "dm".into(), &ch.dm, None).unwrap();
        ix.add(c as u32, "gas".into(), &ch.gas, Some(&ch.h))
            .unwrap();
    }
    ix.finalize(None)
}

// ------------------------------------------------------------------ validation

#[test]
fn new_rejects_empty_inverted_and_nan_axes() {
    let e = expect_err(Builder::new(8, 8, 2, [0.0; 3], [1.0, 0.0, 1.0], [true; 3]));
    assert!(matches!(e, Error::BadEdges { axis: 1 }), "{e}");
    let e = expect_err(Builder::new(8, 8, 2, [0.0; 3], [1.0, 1.0, -1.0], [true; 3]));
    assert!(matches!(e, Error::BadEdges { axis: 2 }), "{e}");
    let e = expect_err(Builder::new(
        8,
        8,
        2,
        [f64::NAN, 0.0, 0.0],
        [1.0; 3],
        [true; 3],
    ));
    assert!(matches!(e, Error::BadEdges { axis: 0 }), "{e}");
    assert!(Builder::new(8, 8, 2, LEFT, RIGHT, [true; 3]).is_ok());
}

// ------------------------------------------------------------------ correctness

/// Brute force: no chunk with a particle inside a sphere (primary), or a
/// kernel reaching into it, may be missing from the selection.
#[test]
fn noncubic_spheres_never_miss() {
    let mut rng = Rng::new(40);
    let chunks = chunks(&mut rng);
    for periodic in [[true; 3], [false; 3], [true, false, true]] {
        let ix = build(&chunks, periodic);
        for _ in 0..60 {
            let c = point(&mut rng);
            let r = rng.range(1.0, 60.0);
            let (prim, kern) = ix.select_sphere(c, r, BUDGET, None);
            for (i, ch) in chunks.iter().enumerate() {
                let i = i as u32;
                let near = |p: &[f64; 3]| dist(*p, c, periodic) < r;
                if ch.dm.iter().any(near) {
                    assert!(
                        chunks_of(&prim, "dm").contains(&i),
                        "dm {i} c {c:?} r {r} {periodic:?}"
                    );
                }
                if ch.gas.iter().any(near) {
                    assert!(
                        chunks_of(&prim, "gas").contains(&i),
                        "gas {i} c {c:?} r {r} {periodic:?}"
                    );
                }
                let reaches = ch
                    .gas
                    .iter()
                    .zip(&ch.h)
                    .any(|(p, h)| dist(*p, c, periodic) < r + h);
                if reaches {
                    assert!(
                        chunks_of(&kern, "gas").contains(&i),
                        "kernel {i} c {c:?} r {r} {periodic:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn noncubic_boxes_never_miss() {
    let mut rng = Rng::new(41);
    let chunks = chunks(&mut rng);
    let ix = build(&chunks, [false; 3]);
    for _ in 0..60 {
        let a = point(&mut rng);
        let b = point(&mut rng);
        let lo = [0, 1, 2].map(|ax| a[ax].min(b[ax]));
        let hi = [0, 1, 2].map(|ax| a[ax].max(b[ax]));
        let (prim, _) = ix.select_box(lo, hi, BUDGET, None);
        for (i, ch) in chunks.iter().enumerate() {
            let inside = |p: &[f64; 3]| (0..3).all(|ax| p[ax] >= lo[ax] && p[ax] < hi[ax]);
            if ch.dm.iter().any(inside) {
                assert!(
                    chunks_of(&prim, "dm").contains(&(i as u32)),
                    "dm {i} {lo:?}..{hi:?}"
                );
            }
        }
    }
}

#[test]
fn whole_domain_box_selects_every_chunk() {
    let mut rng = Rng::new(42);
    let chunks = chunks(&mut rng);
    let ix = build(&chunks, [true; 3]);
    let (prim, kern) = ix.select_box(LEFT, RIGHT, BUDGET, None);
    let all: BTreeSet<u32> = (0..chunks.len() as u32).collect();
    assert_eq!(chunks_of(&prim, "dm"), all);
    assert_eq!(chunks_of(&kern, "gas"), all);
}

/// Every point within h (code units) of an SPH particle is in its kernel set.
#[test]
fn noncubic_kernel_covers_its_ball() {
    let mut rng = Rng::new(43);
    for periodic in [[true; 3], [false; 3]] {
        let mut ix = new(periodic);
        let (p, h) = ([150.0, -45.0, 10.0], 8.0); // near the high x and low y faces
        ix.add(3, "gas".into(), &[p], Some(&[h])).unwrap();
        let ix = ix.finalize(None);
        for _ in 0..300 {
            let q = rng.in_ball(p, h);
            if (0..3).all(|ax| q[ax] >= LEFT[ax] && q[ax] < RIGHT[ax]) {
                let (_, kern) = ix.select_sphere(q, 1e-6, BUDGET, None);
                assert!(chunks_of(&kern, "gas").contains(&3), "q {q:?} {periodic:?}");
            }
        }
    }
}

// ------------------------------------------------------------------ per-axis scaling

/// A radius means the same distance along every axis. Using one axis's width
/// for another would make one of these four wrong.
#[test]
fn sphere_radius_is_the_same_distance_on_every_axis() {
    let mut ix = new([false; 3]);
    ix.add(0, "dm".into(), &[[0.0, 0.0, 0.0]], None).unwrap();
    let ix = ix.finalize(None);
    let hit =
        |c: [f64; 3], r: f64| chunks_of(&ix.select_sphere(c, r, BUDGET, None).0, "dm").contains(&0);
    // along x (width 400)
    assert!(!hit([60.0, 0.0, 0.0], 50.0), "x: 60 away, radius 50");
    assert!(hit([60.0, 0.0, 0.0], 70.0), "x: 60 away, radius 70");
    // along y (width 100)
    assert!(!hit([0.0, 30.0, 0.0], 25.0), "y: 30 away, radius 25");
    assert!(hit([0.0, 30.0, 0.0], 35.0), "y: 30 away, radius 35");
}

#[test]
fn noncubic_periodic_wrap_is_per_axis() {
    // x and z periodic, y not
    let periodic = [true, false, true];
    let mut ix = new(periodic);
    ix.add(0, "dm".into(), &[[-199.0, -49.0, 0.0]], None)
        .unwrap();
    ix.add(1, "gas".into(), &[[-199.5, 0.0, 0.0]], Some(&[3.0]))
        .unwrap();
    let ix = ix.finalize(None);
    // 2 units away across the x boundary
    let (prim, _) = ix.select_sphere([199.0, -49.0, 0.0], 3.0, BUDGET, None);
    assert!(chunks_of(&prim, "dm").contains(&0), "x wraps");
    // 2 units away across the y boundary, which is not periodic
    let (prim, _) = ix.select_sphere([-199.0, 49.0, 0.0], 3.0, BUDGET, None);
    assert!(!chunks_of(&prim, "dm").contains(&0), "y must not wrap");
    // a kernel reaching across the x boundary
    let (_, kern) = ix.select_sphere([199.0, 0.0, 0.0], 0.5, BUDGET, None);
    assert!(chunks_of(&kern, "gas").contains(&1), "kernel wraps in x");
}

#[test]
fn particle_on_the_right_edge_is_indexed() {
    let mut ix = new([false; 3]);
    ix.add(0, "dm".into(), &[RIGHT], None).unwrap();
    let ix = ix.finalize(None);
    let (prim, _) = ix.select_sphere([199.9, 49.9, 49.9], 0.5, BUDGET, None);
    assert!(chunks_of(&prim, "dm").contains(&0));
}

/// Translating and uniformly scaling the domain, the particles, h and the
/// queries together changes nothing.
#[test]
fn translation_and_uniform_scale_change_nothing() {
    let mut rng = Rng::new(44);
    let (shift, scale) = ([10.0, -3.0, 7.0], 4.0);
    let map = |p: [f64; 3]| [0, 1, 2].map(|ax| shift[ax] + scale * p[ax]);
    let unit = Builder::new(8, 8, 2, [0.0; 3], [1.0; 3], [true; 3]).unwrap();
    let moved = Builder::new(8, 8, 2, map([0.0; 3]), map([1.0; 3]), [true; 3]).unwrap();
    let (mut unit, mut moved) = (unit, moved);
    for c in 0..4u32 {
        let centre = [
            rng.range(0.1, 0.9),
            rng.range(0.1, 0.9),
            rng.range(0.1, 0.9),
        ];
        let pts: Vec<[f64; 3]> = (0..500)
            .map(|_| [0, 1, 2].map(|ax| (centre[ax] + rng.range(-0.05, 0.05)).clamp(0.0, 0.999)))
            .collect();
        let h: Vec<f64> = (0..pts.len()).map(|_| rng.range(0.001, 0.02)).collect();
        unit.add(c, "gas".into(), &pts, Some(&h)).unwrap();
        let pts2: Vec<[f64; 3]> = pts.iter().map(|&p| map(p)).collect();
        let h2: Vec<f64> = h.iter().map(|v| v * scale).collect();
        moved.add(c, "gas".into(), &pts2, Some(&h2)).unwrap();
    }
    let (unit, moved) = (unit.finalize(None), moved.finalize(None));
    let (a, b) = (unit.stats(), moved.stats());
    assert_eq!(
        (a.card_primary, a.card_kernel),
        (b.card_primary, b.card_kernel)
    );
    for _ in 0..30 {
        let c = [rng.f64(), rng.f64(), rng.f64()];
        let r = rng.range(0.01, 0.3);
        assert_eq!(
            unit.select_sphere(c, r, BUDGET, None),
            moved.select_sphere(map(c), r * scale, BUDGET, None)
        );
    }
}
