//! Brute-force correctness: build an index from random particles, run many
//! queries, and compare against ground truth computed directly from the
//! particles. The index may return extra chunks (it's conservative), never
//! fewer.
//!
//! Ground truth, per query and ptype:
//! - primary: a chunk is needed if one of its particles of that type is
//!   inside the region;
//! - kernel: a gas chunk is needed if one of its kernels (a ball of radius
//!   hsml, in code units) reaches into the region.
//!
//! Distances are in code units, with the minimum image on periodic axes.

use std::collections::{BTreeMap, BTreeSet};

use super::Rng;
use crate::index::{Builder, Finalized, Hits};
use crate::morton::{cell, morton};

const BUDGET: usize = 65536;

struct Chunk {
    dm: Vec<[f64; 3]>,
    gas: Vec<[f64; 3]>,
    h: Vec<f64>,
}

#[derive(Clone, Copy)]
struct Domain {
    left: [f64; 3],
    right: [f64; 3],
    periodic: [bool; 3],
}

impl Domain {
    fn width(&self) -> [f64; 3] {
        [0, 1, 2].map(|ax| self.right[ax] - self.left[ax])
    }
    /// Uniform point in the domain.
    fn point(&self, rng: &mut Rng) -> [f64; 3] {
        [0, 1, 2].map(|ax| rng.range(self.left[ax], self.right[ax]))
    }
    /// Clip into [left, right).
    fn clip(&self, p: [f64; 3]) -> [f64; 3] {
        let w = self.width();
        [0, 1, 2].map(|ax| p[ax].clamp(self.left[ax], self.right[ax] - 1e-9 * w[ax]))
    }
    /// Per-axis displacement b - a, minimum image on periodic axes.
    fn delta(&self, a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
        let w = self.width();
        [0, 1, 2].map(|ax| {
            let d = b[ax] - a[ax];
            if self.periodic[ax] {
                d - w[ax] * (d / w[ax]).round()
            } else {
                d
            }
        })
    }
    fn dist(&self, a: [f64; 3], b: [f64; 3]) -> f64 {
        self.delta(a, b).iter().map(|d| d * d).sum::<f64>().sqrt()
    }
    /// p is in the box [lo, hi) on every axis, trying the images at -1, 0
    /// and +1 widths on periodic axes (so boxes may extend up to one width
    /// past the domain there; on other axes they are simply clipped).
    fn in_box(&self, p: [f64; 3], lo: [f64; 3], hi: [f64; 3]) -> bool {
        let w = self.width();
        (0..3).all(|ax| {
            let shifts: &[f64] = if self.periodic[ax] {
                &[-1.0, 0.0, 1.0]
            } else {
                &[0.0]
            };
            shifts.iter().any(|k| {
                let q = p[ax] + k * w[ax];
                q >= lo[ax] && q < hi[ax]
            })
        })
    }
    /// Distance from p to the box [lo, hi] (0 inside), with periodic images.
    fn gap(&self, p: [f64; 3], lo: [f64; 3], hi: [f64; 3]) -> f64 {
        let w = self.width();
        let mut s = 0.0;
        for ax in 0..3 {
            let shifts: &[f64] = if self.periodic[ax] {
                &[-1.0, 0.0, 1.0]
            } else {
                &[0.0]
            };
            let g = shifts
                .iter()
                .map(|k| {
                    let q = p[ax] + k * w[ax];
                    (lo[ax] - q).max(q - hi[ax]).max(0.0)
                })
                .fold(f64::INFINITY, f64::min);
            s += g * g;
        }
        s.sqrt()
    }
    /// Morton key of a code-unit point at order n.
    fn key(&self, p: [f64; 3], n: u32) -> u64 {
        let w = self.width();
        let u = [0, 1, 2].map(|ax| (p[ax] - self.left[ax]) / w[ax]);
        morton(cell(u[0], n), cell(u[1], n), cell(u[2], n))
    }
}

const CUBE: Domain = Domain {
    left: [0.0; 3],
    right: [1.0; 3],
    periodic: [true; 3],
};
/// 4:1:1, off-centre, mixed periodicity.
const SLAB: Domain = Domain {
    left: [-150.0, 10.0, -60.0],
    right: [250.0, 110.0, 40.0],
    periodic: [true, false, true],
};
const SLAB_NONPER: Domain = Domain {
    left: SLAB.left,
    right: SLAB.right,
    periodic: [false; 3],
};

/// `nch` chunks, each a blob around its own centre (some near faces, so
/// kernels and spheres wrap), sizes relative to the domain.
fn chunks(rng: &mut Rng, d: Domain, nch: usize, n: usize) -> Vec<Chunk> {
    let w = d.width();
    let wmin = w.iter().copied().fold(f64::INFINITY, f64::min);
    (0..nch)
        .map(|_| {
            let c = d.point(rng);
            let blob = |rng: &mut Rng| -> Vec<[f64; 3]> {
                (0..n)
                    .map(|_| {
                        let off = rng.in_ball([0.0; 3], 0.08);
                        d.clip([0, 1, 2].map(|ax| c[ax] + off[ax] * w[ax]))
                    })
                    .collect()
            };
            let dm = blob(rng);
            let gas = blob(rng);
            let h = (0..n).map(|_| wmin * rng.range(0.001, 0.03)).collect();
            Chunk { dm, gas, h }
        })
        .collect()
}

fn build(
    chs: &[Chunk],
    d: Domain,
    (order, korder, extra): (u32, u32, u32),
    coarsen: Option<u32>,
) -> Finalized {
    let mut ix = Builder::new(order, korder, extra, d.left, d.right, d.periodic).unwrap();
    for (c, ch) in chs.iter().enumerate() {
        ix.add(c as u32, "dm".into(), &ch.dm, None).unwrap();
        ix.add(c as u32, "gas".into(), &ch.gas, Some(&ch.h))
            .unwrap();
    }
    ix.finalize(coarsen)
}

struct Truth {
    prim: BTreeMap<&'static str, BTreeSet<u32>>,
    kern: BTreeSet<u32>,
}

impl Truth {
    fn new() -> Self {
        Truth {
            prim: [("dm", BTreeSet::new()), ("gas", BTreeSet::new())].into(),
            kern: BTreeSet::new(),
        }
    }
}

fn truth_sphere(chs: &[Chunk], d: Domain, c: [f64; 3], r: f64) -> Truth {
    let mut t = Truth::new();
    for (i, ch) in chs.iter().enumerate() {
        let i = i as u32;
        if ch.dm.iter().any(|p| d.dist(*p, c) < r) {
            t.prim.get_mut("dm").unwrap().insert(i);
        }
        if ch.gas.iter().any(|p| d.dist(*p, c) < r) {
            t.prim.get_mut("gas").unwrap().insert(i);
        }
        if ch.gas.iter().zip(&ch.h).any(|(p, h)| d.dist(*p, c) < r + h) {
            t.kern.insert(i);
        }
    }
    t
}

/// Boxes wrap on periodic axes and are clipped on the others (TODO item
/// 12); kernels wrap too. For boxes inside the domain the images change
/// nothing.
fn truth_box(chs: &[Chunk], d: Domain, lo: [f64; 3], hi: [f64; 3]) -> Truth {
    let inside = |p: &[f64; 3]| d.in_box(*p, lo, hi);
    let mut t = Truth::new();
    for (i, ch) in chs.iter().enumerate() {
        let i = i as u32;
        if ch.dm.iter().any(inside) {
            t.prim.get_mut("dm").unwrap().insert(i);
        }
        if ch.gas.iter().any(inside) {
            t.prim.get_mut("gas").unwrap().insert(i);
        }
        if ch
            .gas
            .iter()
            .zip(&ch.h)
            .any(|(p, h)| d.gap(*p, lo, hi) < *h)
        {
            t.kern.insert(i);
        }
    }
    t
}

fn got(h: &Hits, t: &str) -> BTreeSet<u32> {
    h.get(t)
        .map(|v| v.iter().copied().collect())
        .unwrap_or_default()
}

/// Every needed chunk is returned.
fn check(sel: &(Hits, Hits), t: &Truth, what: &str) {
    for (pt, need) in &t.prim {
        let have = got(&sel.0, pt);
        let missed: Vec<_> = need.difference(&have).collect();
        assert!(missed.is_empty(), "{what}: {pt} primary missed {missed:?}");
    }
    let have = got(&sel.1, "gas");
    let missed: Vec<_> = t.kern.difference(&have).collect();
    assert!(missed.is_empty(), "{what}: gas kernel missed {missed:?}");
}

/// The index configurations every correctness test runs over.
const CONFIGS: [((u32, u32, u32), Option<u32>); 5] = [
    ((8, 8, 2), None),
    ((8, 8, 2), Some(3)),
    ((8, 5, 1), Some(5)),
    ((6, 6, 0), None),
    ((10, 10, 2), Some(6)),
];

// ------------------------------------------------------------------ spheres

fn spheres_never_miss(d: Domain, seed: u64) {
    let mut rng = Rng::new(seed);
    let chs = chunks(&mut rng, d, 10, 300);
    let wmin = d.width().iter().copied().fold(f64::INFINITY, f64::min);
    for (params, coarsen) in CONFIGS {
        let ix = build(&chs, d, params, coarsen);
        for q in 0..25 {
            // centres: chunk particles (dense), random points, and a few
            // just outside the domain
            let c = match q % 3 {
                0 => chs[q % chs.len()].gas[q],
                1 => d.point(&mut rng),
                _ => {
                    let w = d.width();
                    let p = d.point(&mut rng);
                    [p[0] + 0.51 * w[0], p[1], p[2]]
                }
            };
            let r = wmin * [0.002, 0.02, 0.1, 0.4][q % 4];
            let what = format!("{params:?} coarsen={coarsen:?} c={c:?} r={r}");
            check(
                &ix.select_sphere(c, r, BUDGET, None),
                &truth_sphere(&chs, d, c, r),
                &what,
            );
        }
    }
}

#[test]
fn spheres_never_miss_unit_cube() {
    spheres_never_miss(CUBE, 100);
}

#[test]
fn spheres_never_miss_noncubic_mixed_periodicity() {
    spheres_never_miss(SLAB, 101);
}

#[test]
fn spheres_never_miss_noncubic_nonperiodic() {
    spheres_never_miss(SLAB_NONPER, 102);
}

// ------------------------------------------------------------------ boxes

fn boxes_never_miss(d: Domain, seed: u64) {
    let mut rng = Rng::new(seed);
    let chs = chunks(&mut rng, d, 10, 300);
    let w = d.width();
    for (params, coarsen) in CONFIGS {
        let ix = build(&chs, d, params, coarsen);
        for q in 0..25 {
            let (a, b) = (d.point(&mut rng), d.point(&mut rng));
            let mut lo = [0, 1, 2].map(|ax| a[ax].min(b[ax]));
            let mut hi = [0, 1, 2].map(|ax| a[ax].max(b[ax]));
            match q % 4 {
                // thin slab, full extent on the other axes
                1 => {
                    lo = d.left;
                    hi = d.right;
                    lo[q % 3] = a[q % 3];
                    hi[q % 3] = a[q % 3] + 0.01 * w[q % 3];
                }
                // touching the low and high faces
                2 => {
                    lo[0] = d.left[0];
                    hi[1] = d.right[1];
                }
                // a small box around a particle
                3 => {
                    let p = chs[q % chs.len()].dm[q];
                    lo = [0, 1, 2].map(|ax| p[ax] - 0.005 * w[ax]);
                    hi = [0, 1, 2].map(|ax| p[ax] + 0.005 * w[ax]);
                }
                _ => {}
            }
            let what = format!("{params:?} coarsen={coarsen:?} lo={lo:?} hi={hi:?}");
            check(
                &ix.select_box(lo, hi, BUDGET, None),
                &truth_box(&chs, d, lo, hi),
                &what,
            );
        }
    }
}

#[test]
fn boxes_never_miss_unit_cube() {
    boxes_never_miss(CUBE, 110);
}

#[test]
fn boxes_never_miss_noncubic_mixed_periodicity() {
    boxes_never_miss(SLAB, 111);
}

#[test]
fn boxes_never_miss_noncubic_nonperiodic() {
    boxes_never_miss(SLAB_NONPER, 112);
}

// ------------------------------------------------------------------ select_ranges

/// Primary hits for a key range: any chunk with a particle whose key is in it.
#[test]
fn ranges_never_miss() {
    let d = SLAB;
    let mut rng = Rng::new(120);
    let chs = chunks(&mut rng, d, 10, 300);
    for (params, coarsen) in CONFIGS {
        let n = params.0;
        let ix = build(&chs, d, params, coarsen);
        let nkeys = 1u64 << (3 * n);
        for q in 0..40 {
            // around a particle's own key, and random spans of all sizes
            let (a, b) = if q % 2 == 0 {
                let k = d.key(chs[q % chs.len()].dm[q], n);
                (k.saturating_sub(q as u64), (k + 1 + q as u64).min(nkeys))
            } else {
                let a = (rng.f64() * nkeys as f64) as u64;
                let len = (nkeys as f64 * [1e-6, 1e-3, 0.05][q % 3]) as u64 + 1;
                (a, (a + len).min(nkeys))
            };
            let (prim, _) = ix.select_ranges(&[(a, b)], None).unwrap();
            for pt in ["dm", "gas"] {
                let need: BTreeSet<u32> = chs
                    .iter()
                    .enumerate()
                    .filter(|(_, ch)| {
                        let v = if pt == "dm" { &ch.dm } else { &ch.gas };
                        v.iter().any(|p| (a..b).contains(&d.key(*p, n)))
                    })
                    .map(|(i, _)| i as u32)
                    .collect();
                let have = got(&prim, pt);
                assert!(
                    need.is_subset(&have),
                    "{params:?} coarsen={coarsen:?} [{a}, {b}) {pt}: missed {:?}",
                    need.difference(&have).collect::<Vec<_>>()
                );
            }
        }
    }
}

// ------------------------------------------------------------------ hard cases

/// A tiny budget stops the octree descent early; the result must stay a
/// superset (partial nodes are emitted whole).
#[test]
fn tiny_budget_never_misses() {
    let d = SLAB;
    let mut rng = Rng::new(130);
    let chs = chunks(&mut rng, d, 10, 300);
    let ix = build(&chs, d, (8, 8, 2), Some(3));
    let wmin = 100.0; // SLAB's shortest width
    for budget in [1, 8, 64] {
        for q in 0..15 {
            let c = chs[q % chs.len()].dm[q];
            let r = wmin * [0.01, 0.1, 0.3][q % 3];
            check(
                &ix.select_sphere(c, r, budget, None),
                &truth_sphere(&chs, d, c, r),
                &format!("budget {budget} c={c:?} r={r}"),
            );
        }
    }
}

/// Particles exactly on faces, edges and corners of the domain, and on the
/// far side of the right edge (clipped into the last cell), are all found by
/// a small sphere around them.
#[test]
fn particles_on_the_boundary_are_found() {
    for d in [CUBE, SLAB, SLAB_NONPER] {
        let (l, r) = (d.left, d.right);
        let pts = [
            l,
            r,
            [l[0], r[1], l[2]],
            [r[0], l[1], r[2]],
            [l[0], 0.5 * (l[1] + r[1]), 0.5 * (l[2] + r[2])],
            [r[0], 0.5 * (l[1] + r[1]), 0.5 * (l[2] + r[2])],
        ];
        let mut ix = Builder::new(8, 8, 2, l, r, d.periodic).unwrap();
        for (c, p) in pts.iter().enumerate() {
            ix.add(c as u32, "dm".into(), &[*p], None).unwrap();
        }
        let ix = ix.finalize(None);
        let eps = 1e-6 * d.width()[0];
        for (c, p) in pts.iter().enumerate() {
            let (prim, _) = ix.select_sphere(*p, eps, BUDGET, None);
            assert!(
                got(&prim, "dm").contains(&(c as u32)),
                "{:?}: particle {c} at {p:?} not found",
                d.left
            );
        }
    }
}

/// A kernel bigger than the domain reaches everywhere, periodic or not.
#[test]
fn kernel_larger_than_the_domain_reaches_everywhere() {
    for d in [CUBE, SLAB, SLAB_NONPER] {
        let w = d.width();
        let big = 3.0 * w.iter().copied().fold(0.0, f64::max);
        let mut ix = Builder::new(8, 8, 2, d.left, d.right, d.periodic).unwrap();
        let p = [0, 1, 2].map(|ax| d.left[ax] + 0.3 * w[ax]);
        ix.add(0, "gas".into(), &[p], Some(&[big])).unwrap();
        let ix = ix.finalize(None);
        let mut rng = Rng::new(140);
        for _ in 0..20 {
            let c = d.point(&mut rng);
            let (_, kern) = ix.select_sphere(c, 1e-6 * w[0], BUDGET, None);
            assert_eq!(got(&kern, "gas"), [0].into(), "{:?} c={c:?}", d.left);
        }
    }
}

/// hsml = 0 is a point: its kernel set is still its own cell, so a sphere
/// containing the particle finds it as a kernel hit too.
#[test]
fn zero_hsml_kernel_is_its_own_cell() {
    let d = SLAB;
    let mut rng = Rng::new(150);
    let pts: Vec<[f64; 3]> = (0..50).map(|_| d.point(&mut rng)).collect();
    let mut ix = Builder::new(8, 8, 2, d.left, d.right, d.periodic).unwrap();
    for (c, p) in pts.iter().enumerate() {
        ix.add(c as u32, "gas".into(), &[*p], Some(&[0.0])).unwrap();
    }
    let ix = ix.finalize(None);
    for (c, p) in pts.iter().enumerate() {
        let (prim, kern) = ix.select_sphere(*p, 1e-6, BUDGET, None);
        assert!(got(&prim, "gas").contains(&(c as u32)), "primary {c}");
        assert!(got(&kern, "gas").contains(&(c as u32)), "kernel {c}");
    }
}

/// Overlapping chunks of the same type: coarsening may only claim blocks no
/// other chunk of that type touches, so queries on the overlap still return
/// every chunk with particles there.
#[test]
fn coarsening_with_overlapping_chunks_never_misses() {
    let d = CUBE;
    let mut rng = Rng::new(160);
    // all chunks share one centre: maximal overlap
    let c = [0.5, 0.5, 0.5];
    let chs: Vec<Chunk> = (0..6)
        .map(|_| {
            let blob = |rng: &mut Rng| -> Vec<[f64; 3]> {
                (0..400).map(|_| d.clip(rng.in_ball(c, 0.2))).collect()
            };
            let dm = blob(&mut rng);
            let gas = blob(&mut rng);
            let h = (0..400).map(|_| rng.range(0.001, 0.01)).collect();
            Chunk { dm, gas, h }
        })
        .collect();
    for lmin in [1, 3, 5] {
        let ix = build(&chs, d, (8, 8, 2), Some(lmin));
        for q in 0..30 {
            let c = rng.in_ball(c, 0.25);
            let r = [0.005, 0.02, 0.1][q % 3];
            check(
                &ix.select_sphere(c, r, BUDGET, None),
                &truth_sphere(&chs, d, c, r),
                &format!("lmin={lmin} c={c:?} r={r}"),
            );
        }
    }
}

/// Supported range on periodic axes: the centre may be outside the domain
/// by at most (width - radius). `classify` tries images at -1, 0 and +1 only,
/// so further out, a sphere whose in-domain image wraps across the far face
/// misses that wrap. Here: images that stay at least r from every face,
/// shifted by up to one width (by exactly width - r at the extreme).
#[test]
fn periodic_sphere_outside_by_up_to_width_minus_radius_equals_its_image() {
    let d = CUBE;
    let mut rng = Rng::new(170);
    let chs = chunks(&mut rng, d, 8, 200);
    let ix = build(&chs, d, (8, 8, 2), None);
    for _ in 0..30 {
        let r = rng.range(0.01, 0.2);
        let image = [0, 1, 2].map(|_| rng.range(r, 1.0 - r));
        let want = ix.select_sphere(image, r, BUDGET, None);
        for shift in [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [-1.0, 1.0, -1.0]] {
            let out = [0, 1, 2].map(|ax| image[ax] + shift[ax]);
            assert_eq!(
                ix.select_sphere(out, r, BUDGET, None),
                want,
                "c={out:?} r={r}"
            );
        }
    }
}

// ------------------------------------------------------------------ periodic boxes (TODO item 12)
//
// A box extending past a periodic face wraps to the other side, as spheres
// do; past a non-periodic face it is clipped. Boxes may extend up to one
// width past the domain on periodic axes.

/// Every chunk a selection names, by (kernel?, ptype).
fn sets(sel: &(Hits, Hits)) -> BTreeMap<(bool, String), BTreeSet<u32>> {
    let mut out = BTreeMap::new();
    for (kernel, h) in [(false, &sel.0), (true, &sel.1)] {
        for (t, v) in h {
            out.insert((kernel, t.clone()), v.iter().copied().collect());
        }
    }
    out
}

fn union(a: &(Hits, Hits), b: &(Hits, Hits)) -> BTreeMap<(bool, String), BTreeSet<u32>> {
    let mut out = sets(a);
    for (k, v) in sets(b) {
        out.entry(k).or_default().extend(v);
    }
    out
}

fn boxes_across_periodic_faces_never_miss(d: Domain, seed: u64) {
    let mut rng = Rng::new(seed);
    let chs = chunks(&mut rng, d, 10, 300);
    let w = d.width();
    for (params, coarsen) in CONFIGS {
        let ix = build(&chs, d, params, coarsen);
        for q in 0..30 {
            let half = [0, 1, 2].map(|ax| w[ax] * [0.01, 0.05, 0.2, 0.45][q % 4]);
            // centre on a face, an edge or a corner, or a chunk particle
            // pushed past a face, or just outside the domain
            let mut c = d.point(&mut rng);
            match q % 5 {
                0 => c[0] = d.left[0],
                1 => {
                    c[0] = d.right[0];
                    c[2] = d.left[2];
                }
                2 => c = d.left,
                3 => {
                    c = chs[q % chs.len()].gas[q];
                    c[0] += 0.5 * w[0];
                }
                _ => c[2] = d.right[2] + 0.5 * half[2],
            }
            let lo = [0, 1, 2].map(|ax| c[ax] - half[ax]);
            let hi = [0, 1, 2].map(|ax| c[ax] + half[ax]);
            let what = format!("{params:?} coarsen={coarsen:?} lo={lo:?} hi={hi:?}");
            check(
                &ix.select_box(lo, hi, BUDGET, None),
                &truth_box(&chs, d, lo, hi),
                &what,
            );
        }
    }
}

#[test]
fn boxes_across_periodic_faces_never_miss_unit_cube() {
    boxes_across_periodic_faces_never_miss(CUBE, 180);
}

/// x and z periodic, y not: the same boxes wrap on x and z, clip on y.
#[test]
fn boxes_across_periodic_faces_never_miss_mixed_periodicity() {
    boxes_across_periodic_faces_never_miss(SLAB, 181);
}

/// A box straddling a periodic face selects exactly what its two in-domain
/// halves do together. Order 6 with a large budget, so every descent reaches
/// the finest level and the comparison is exact.
#[test]
fn box_across_a_periodic_face_equals_its_two_halves() {
    let d = SLAB;
    let w = d.width();
    let mut rng = Rng::new(182);
    let chs = chunks(&mut rng, d, 10, 300);
    let ix = build(&chs, d, (6, 6, 1), None);
    for &ax in &[0usize, 2] {
        for _ in 0..10 {
            let mut lo = d.point(&mut rng);
            let mut hi = [0, 1, 2].map(|a| (lo[a] + rng.range(0.02, 0.3) * w[a]).min(d.right[a]));
            // move the box so it straddles the high face on `ax`
            let len = rng.range(0.02, 0.3) * w[ax];
            let inside = rng.range(0.1, 0.9) * len;
            lo[ax] = d.right[ax] - inside;
            hi[ax] = lo[ax] + len;
            let mut a_hi = hi;
            a_hi[ax] = d.right[ax];
            let mut b_lo = lo;
            let mut b_hi = hi;
            b_lo[ax] = d.left[ax];
            b_hi[ax] = hi[ax] - w[ax];
            let whole = ix.select_box(lo, hi, BUDGET, None);
            let parts = union(
                &ix.select_box(lo, a_hi, BUDGET, None),
                &ix.select_box(b_lo, b_hi, BUDGET, None),
            );
            assert_eq!(sets(&whole), parts, "axis {ax}: lo={lo:?} hi={hi:?}");
        }
    }
}

/// Shifting a box by a whole width on periodic axes changes nothing.
#[test]
fn periodic_box_shifted_by_a_width_equals_the_original() {
    let d = SLAB; // x and z periodic
    let w = d.width();
    let mut rng = Rng::new(183);
    let chs = chunks(&mut rng, d, 8, 200);
    for (params, coarsen) in [((8, 8, 2), None), ((8, 8, 2), Some(3))] {
        let ix = build(&chs, d, params, coarsen);
        for _ in 0..20 {
            let a = d.point(&mut rng);
            let lo = a;
            let hi = [0, 1, 2].map(|ax| (a[ax] + rng.range(0.01, 0.3) * w[ax]).min(d.right[ax]));
            let want = sets(&ix.select_box(lo, hi, BUDGET, None));
            for (sx, sz) in [(1.0, 0.0), (0.0, -1.0), (-1.0, 1.0)] {
                let s = [sx * w[0], 0.0, sz * w[2]];
                let lo2 = [0, 1, 2].map(|ax| lo[ax] + s[ax]);
                let hi2 = [0, 1, 2].map(|ax| hi[ax] + s[ax]);
                assert_eq!(
                    sets(&ix.select_box(lo2, hi2, BUDGET, None)),
                    want,
                    "{params:?} {coarsen:?} shift ({sx}, {sz}) lo={lo:?} hi={hi:?}"
                );
            }
        }
    }
}

/// A box at least one width wide on a periodic axis covers that whole axis.
/// Full extent on y and z, and x starting well inside the domain, so a box
/// that was clipped instead of wrapped would lose [left, lo) on x.
#[test]
fn box_wider_than_a_periodic_axis_covers_it() {
    let d = SLAB;
    let w = d.width();
    let mut rng = Rng::new(184);
    let chs = chunks(&mut rng, d, 8, 200);
    let ix = build(&chs, d, (8, 8, 2), Some(3));
    let everything = sets(&ix.select_box(d.left, d.right, BUDGET, None));
    for _ in 0..10 {
        for extra in [0.0, 0.3] {
            let (mut lo, mut hi) = (d.left, d.right);
            lo[0] = d.left[0] + rng.range(0.2, 0.6) * w[0];
            hi[0] = lo[0] + (1.0 + extra) * w[0];
            let sel = ix.select_box(lo, hi, BUDGET, None);
            check(
                &sel,
                &truth_box(&chs, d, lo, hi),
                &format!("lo={lo:?} hi={hi:?}"),
            );
            assert_eq!(sets(&sel), everything, "lo={lo:?} hi={hi:?}");
        }
    }
}

/// On a non-periodic axis (y here) a box past the face is just clipped:
/// the same selection as the box cut at the face, and nothing wraps.
#[test]
fn box_past_a_nonperiodic_face_is_clipped() {
    let d = SLAB;
    let w = d.width();
    let mut rng = Rng::new(185);
    let chs = chunks(&mut rng, d, 8, 200);
    let ix = build(&chs, d, (8, 8, 2), None);
    for _ in 0..10 {
        let lo0 = d.point(&mut rng);
        let mut lo = lo0;
        let mut hi = [0, 1, 2].map(|ax| (lo0[ax] + 0.1 * w[ax]).min(d.right[ax]));
        lo[1] = d.right[1] - 0.05 * w[1];
        hi[1] = d.right[1] + 0.2 * w[1];
        let mut cut = hi;
        cut[1] = d.right[1];
        assert_eq!(
            sets(&ix.select_box(lo, hi, BUDGET, None)),
            sets(&ix.select_box(lo, cut, BUDGET, None)),
            "lo={lo:?} hi={hi:?}"
        );
    }
}
