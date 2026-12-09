use super::{blob, key, Rng, MAGIC_FINAL, MAGIC_PARTIAL};
use crate::error::Error;
use crate::index::{Builder, Finalized};
use crate::morton::morton;
use crate::Ctx;
use std::ffi::{c_int, c_void};
use std::sync::Mutex;

const BUDGET: usize = 65536;
/// The dataset hash every test in this file saves and loads with.
const HASH: &str = "test-hash";
/// Bytes before the shared body: magic, hash (u64 length + bytes), nchunks.
const PRE: usize = 8 + 8 + HASH.len() + 4;
/// Byte offsets in a final blob saved with `HASH`.
const NCHUNKS_AT: usize = PRE - 4;
const ORDER_AT: usize = PRE; // order, kernel_order, kernel_extra
const EDGES_AT: usize = PRE + 3 * 4; // 6 x f64
const FLAGS_AT: usize = EDGES_AT + 6 * 8;
const NUNITS_AT: usize = FLAGS_AT + 4;
/// Everything before the first record.
const HEADER: usize = NUNITS_AT + 4;
/// Name bytes in `built()`: 4 x "dm" + 4 x "gas" primary, 4 x "gas" kernel.
const BUILT_NAME_BYTES: usize = 4 * 2 + 4 * 3 + 4 * 3;
const UNIT_HEADER: usize = 4 + 1 + 1 + 8; // chunk, name length, kind, len (+ the name)

/// A non-cubic domain (widths 2, 4, 6) for the header and round-trip tests.
const LEFT: [f64; 3] = [-1.0, -2.0, -3.0];
const RIGHT: [f64; 3] = [1.0, 2.0, 3.0];

fn new_in(left: [f64; 3], right: [f64; 3], periodic: [bool; 3]) -> Builder {
    Builder::new(8, 6, 2, left, right, periodic).unwrap()
}

/// The unit cube, where code units and normalized units coincide.
fn new(periodic: [bool; 3]) -> Builder {
    new_in([0.0; 3], [1.0; 3], periodic)
}

/// An empty, finalized index on LEFT..RIGHT.
fn empty(periodic: [bool; 3]) -> Finalized {
    new_in(LEFT, RIGHT, periodic).finalize(None)
}

/// Normalized point -> code units for the domain left..right.
fn to_code(p: [f64; 3], left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|ax| left[ax] + p[ax] * (right[ax] - left[ax]))
}

fn expect_err<T>(r: Result<T, Error>) -> Error {
    match r {
        Ok(_) => panic!("expected an error"),
        Err(e) => e,
    }
}

/// The nchunks stored in `b`, or 0 if `b` is too short to hold it.
fn stored_nchunks(b: &[u8]) -> usize {
    b.get(NCHUNKS_AT..NCHUNKS_AT + 4)
        .map_or(0, |x| u32::from_le_bytes(x.try_into().unwrap()) as usize)
}

/// Load a final blob with `HASH` and the nchunks it says it has, so tests of
/// the body don't trip the stale checks first.
fn load(b: &[u8]) -> Result<Finalized, Error> {
    Finalized::from_bytes(b, HASH, stored_nchunks(b))
}

const CENTRES: [[f64; 3]; 4] = [
    [0.2, 0.2, 0.2],
    [0.75, 0.25, 0.6],
    [0.4, 0.8, 0.8],
    [0.8, 0.7, 0.2],
];

/// Four well-separated chunks, each with "dm" (no hsml) and "gas" (hsml).
/// Units in file order: (0, dm), (0, gas), (1, dm), ...; kernels (c, gas).
/// Built in the unit cube; `built_in` maps the same particles onto another domain.
fn built(periodic: [bool; 3]) -> Builder {
    built_in([0.0; 3], [1.0; 3], periodic)
}

fn built_in(left: [f64; 3], right: [f64; 3], periodic: [bool; 3]) -> Builder {
    let mut rng = Rng::new(30);
    let mut ix = new_in(left, right, periodic);
    let code = |pts: Vec<[f64; 3]>| -> Vec<[f64; 3]> {
        pts.into_iter().map(|p| to_code(p, left, right)).collect()
    };
    let wmin = (0..3)
        .map(|ax| right[ax] - left[ax])
        .fold(f64::INFINITY, f64::min);
    for (c, centre) in CENTRES.iter().enumerate() {
        let dm = code(blob(&mut rng, *centre, 0.05, 2000));
        let gas = code(blob(&mut rng, *centre, 0.05, 2000));
        let h: Vec<f64> = (0..gas.len())
            .map(|_| wmin * rng.range(0.001, 0.01))
            .collect();
        ix.add(c as u32, "dm".into(), &dm, None).unwrap();
        ix.add(c as u32, "gas".into(), &gas, Some(&h)).unwrap();
    }
    ix
}

/// `built()`, finalized without coarsening.
fn ready(periodic: [bool; 3]) -> Finalized {
    built(periodic).finalize(None)
}

// ------------------------------------------------------------------ construction

#[test]
fn new_rejects_order_above_10() {
    assert!(matches!(
        expect_err(Builder::new(11, 6, 2, [0.0; 3], [1.0; 3], [true; 3])),
        Error::BadOrder(11)
    ));
    assert!(Builder::new(10, 10, 2, [0.0; 3], [1.0; 3], [true; 3]).is_ok());
}

#[test]
fn new_caps_kernel_order_at_order() {
    let ix = Builder::new(6, 9, 2, [0.0; 3], [1.0; 3], [true; 3]).unwrap();
    assert_eq!(ix.kernel_order(), 6);
}

#[test]
fn new_index_is_empty() {
    let s = new([true; 3]).stats();
    assert_eq!((s.units_primary, s.units_kernel), (0, 0));
}

// ------------------------------------------------------------------ add

#[test]
fn add_rejects_mismatched_hsml_and_adds_nothing() {
    let mut ix = new([true; 3]);
    let pts = [[0.1; 3], [0.2; 3], [0.3; 3]];
    let e = expect_err(ix.add(0, "gas".into(), &pts, Some(&[0.01, 0.01])));
    assert!(matches!(e, Error::HsmlLength { hsml: 2, pts: 3 }), "{e}");
    assert_eq!(ix.stats().units_primary, 0);
}

#[test]
fn add_without_hsml_makes_no_kernel_set() {
    let mut ix = new([true; 3]);
    ix.add(0, "dm".into(), &[[0.5; 3]], None).unwrap();
    let s = ix.stats();
    assert_eq!((s.units_primary, s.units_kernel), (1, 0));
    assert_eq!(s.card_primary, 1);
}

#[test]
fn add_with_hsml_makes_a_kernel_set() {
    let mut ix = new([true; 3]);
    ix.add(0, "gas".into(), &[[0.5; 3]], Some(&[0.01])).unwrap();
    let s = ix.stats();
    assert_eq!((s.units_primary, s.units_kernel), (1, 1));
    assert!(s.card_kernel >= 1);
}

#[test]
fn adding_twice_is_a_union() {
    let mut rng = Rng::new(31);
    let a = blob(&mut rng, [0.3; 3], 0.1, 500);
    let b = blob(&mut rng, [0.6; 3], 0.1, 500);
    let mut twice = new([true; 3]);
    twice.add(0, "dm".into(), &a, None).unwrap();
    twice.add(0, "dm".into(), &b, None).unwrap();
    let mut once = new([true; 3]);
    once.add(0, "dm".into(), &[a, b].concat(), None).unwrap();
    assert_eq!(
        twice.finalize(None).to_bytes(HASH),
        once.finalize(None).to_bytes(HASH)
    );
}

#[test]
fn add_order_does_not_matter() {
    let mut rng = Rng::new(32);
    let chunks: Vec<_> = (0..5)
        .map(|_| {
            let centre = rng_point(&mut rng);
            blob(&mut rng, centre, 0.05, 300)
        })
        .collect();
    let mut fwd = new([true; 3]);
    let mut rev = new([true; 3]);
    for (c, p) in chunks.iter().enumerate() {
        fwd.add(c as u32, "dm".into(), p, None).unwrap();
    }
    for (c, p) in chunks.iter().enumerate().rev() {
        rev.add(c as u32, "dm".into(), p, None).unwrap();
    }
    assert_eq!(
        fwd.finalize(None).to_bytes(HASH),
        rev.finalize(None).to_bytes(HASH)
    );
}

fn rng_point(rng: &mut Rng) -> [f64; 3] {
    [
        rng.range(0.1, 0.9),
        rng.range(0.1, 0.9),
        rng.range(0.1, 0.9),
    ]
}

#[test]
fn add_empty_is_fine() {
    let mut ix = new([true; 3]);
    ix.add(0, "dm".into(), &[], None).unwrap();
    ix.add(0, "gas".into(), &[], Some(&[])).unwrap();
    assert_eq!(ix.stats().card_primary, 0);
}

// ------------------------------------------------------------------ select

#[test]
fn small_sphere_selects_only_its_chunk() {
    let ix = ready([true; 3]);
    for (c, centre) in CENTRES.iter().enumerate() {
        let (prim, _) = ix.select_sphere(*centre, 0.01, BUDGET, None);
        assert_eq!(prim.get("dm"), Some(&vec![c as u32]), "dm, chunk {c}");
        assert_eq!(prim.get("gas"), Some(&vec![c as u32]), "gas, chunk {c}");
    }
}

#[test]
fn empty_region_selects_nothing() {
    let ix = ready([true; 3]);
    let (prim, kern) = ix.select_sphere([0.5, 0.5, 0.2], 0.03, BUDGET, None);
    assert!(prim.is_empty() && kern.is_empty(), "{prim:?} {kern:?}");
}

#[test]
fn whole_domain_selects_everything_sorted() {
    let ix = ready([true; 3]);
    let (prim, kern) = ix.select_box([0.0; 3], [1.0; 3], BUDGET, None);
    assert_eq!(prim["dm"], vec![0, 1, 2, 3]);
    assert_eq!(prim["gas"], vec![0, 1, 2, 3]);
    assert_eq!(kern["gas"], vec![0, 1, 2, 3]);
    assert!(!kern.contains_key("dm"), "dm has no kernels");
}

// ------------------------------------------------------------------ select_ranges

/// Number of keys at the test order (8): ranges may end here, not past it.
const NKEYS: u64 = 1 << 24;

#[test]
fn select_ranges_rejects_inverted_and_out_of_range() {
    let ix = ready([true; 3]);
    let bad = |r: &[(u64, u64)]| expect_err(ix.select_ranges(r, None));
    assert!(matches!(bad(&[(5, 3)]), Error::BadRange { lo: 5, hi: 3 }));
    assert!(matches!(
        bad(&[(0, NKEYS + 1)]),
        Error::BadRange { lo: 0, hi } if hi == NKEYS + 1
    ));
    assert!(matches!(
        bad(&[(u64::MAX, u64::MAX)]),
        Error::BadRange { .. }
    ));
    // one bad range spoils the call, wherever it is
    assert!(matches!(
        bad(&[(0, 10), (5, 3)]),
        Error::BadRange { lo: 5, hi: 3 }
    ));
    // the end of the key space itself is fine
    assert!(ix.select_ranges(&[(0, NKEYS)], None).is_ok());
}

#[test]
fn select_ranges_full_range_selects_everything() {
    let ix = ready([true; 3]);
    let (prim, kern) = ix.select_ranges(&[(0, NKEYS)], None).unwrap();
    assert_eq!(prim["dm"], vec![0, 1, 2, 3]);
    assert_eq!(prim["gas"], vec![0, 1, 2, 3]);
    assert_eq!(kern["gas"], vec![0, 1, 2, 3]);
}

/// Empty ranges select nothing, including (0, 0), where an inclusive
/// `end - 1` would underflow, and an empty range at the very end.
#[test]
fn select_ranges_empty_ranges_select_nothing() {
    let ix = ready([true; 3]);
    for r in [
        &[][..],
        &[(0, 0)],
        &[(12345, 12345)],
        &[(NKEYS, NKEYS)],
        &[(0, 0), (NKEYS, NKEYS)],
    ] {
        let (prim, kern) = ix.select_ranges(r, None).unwrap();
        assert!(prim.is_empty() && kern.is_empty(), "{r:?}");
    }
}

#[test]
fn select_ranges_single_key_finds_its_particle() {
    let pts = [
        [0.1, 0.2, 0.3],
        [0.9, 0.1, 0.5],
        [0.5, 0.5, 0.5],
        [0.3, 0.8, 0.95],
    ];
    let mut ix = new([true; 3]);
    for (c, p) in pts.iter().enumerate() {
        ix.add(c as u32, "dm".into(), &[*p], None).unwrap();
    }
    let ix = ix.finalize(None);
    for (c, p) in pts.iter().enumerate() {
        let k = key(*p, 8) as u64;
        let (prim, _) = ix.select_ranges(&[(k, k + 1)], None).unwrap();
        assert_eq!(prim.get("dm"), Some(&vec![c as u32]), "key {k}");
        // the empty range just past it finds nothing
        let (prim, _) = ix.select_ranges(&[(k + 1, k + 1)], None).unwrap();
        assert!(prim.is_empty());
    }
}

/// An aligned level-3 cell is one contiguous key range, and a box that is
/// exactly that cell; both entry points must agree.
#[test]
fn select_ranges_matches_select_box_on_aligned_cells() {
    let ix = ready([true; 3]);
    let shift = 3 * (8 - 3);
    let mut nonempty = 0;
    for x in 0..8u64 {
        for y in 0..8u64 {
            for z in 0..8u64 {
                let m = morton(x, y, z);
                let lo = [x, y, z].map(|v| v as f64 / 8.0);
                let hi = lo.map(|v| v + 1.0 / 8.0);
                let by_range = ix
                    .select_ranges(&[(m << shift, (m + 1) << shift)], None)
                    .unwrap();
                let by_box = ix.select_box(lo, hi, BUDGET, None);
                assert_eq!(by_range, by_box, "cell ({x}, {y}, {z})");
                nonempty += !by_range.0.is_empty() as usize;
            }
        }
    }
    assert!(nonempty >= 4, "the comparison should not be vacuous");
}

/// Order and overlap don't matter: the query is the union of the ranges.
#[test]
fn select_ranges_is_the_union_of_unsorted_overlapping_ranges() {
    let ix = ready([true; 3]);
    let mut rng = Rng::new(32);
    for _ in 0..20 {
        let mut cut: Vec<u64> = (0..3).map(|_| (rng.f64() * NKEYS as f64) as u64).collect();
        cut.sort_unstable();
        let (a, b, c) = (cut[0], cut[1], cut[2]);
        let whole = ix.select_ranges(&[(a, c)], None).unwrap();
        // reversed, overlapping at b, and with a duplicate
        let pieces = [(b, c), (a, b + 1), (a, b)];
        let split = ix.select_ranges(&pieces, None).unwrap();
        assert_eq!(whole, split, "{a} {b} {c}");
    }
}

#[test]
fn select_ranges_applies_the_ptypes_filter() {
    let ix = ready([true; 3]);
    let gas = names(&["gas"]);
    let (prim, kern) = ix.select_ranges(&[(0, NKEYS)], Some(&gas)).unwrap();
    assert_eq!(prim.keys().collect::<Vec<_>>(), ["gas"]);
    assert_eq!(kern["gas"], vec![0, 1, 2, 3]);
    let dm = names(&["dm"]);
    let (prim, kern) = ix.select_ranges(&[(0, NKEYS)], Some(&dm)).unwrap();
    assert_eq!(prim.keys().collect::<Vec<_>>(), ["dm"]);
    assert!(kern.is_empty());
}

// ------------------------------------------------------------------ ptypes filter

fn names(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

#[test]
fn ptypes_filter_keeps_only_listed_types() {
    let ix = ready([true; 3]);
    let dm = names(&["dm"]);
    let (prim, kern) = ix.select_box([0.0; 3], [1.0; 3], BUDGET, Some(&dm));
    assert_eq!(prim.keys().collect::<Vec<_>>(), ["dm"]);
    assert!(kern.is_empty(), "gas kernels are filtered too: {kern:?}");

    let gas = names(&["gas"]);
    let (prim, kern) = ix.select_box([0.0; 3], [1.0; 3], BUDGET, Some(&gas));
    assert_eq!(prim.keys().collect::<Vec<_>>(), ["gas"]);
    assert_eq!(kern["gas"], vec![0, 1, 2, 3]);
}

#[test]
fn ptypes_filter_listing_every_type_is_no_filter() {
    let ix = ready([true; 3]);
    let both = names(&["gas", "dm"]); // order doesn't matter
    for (c, r) in [([0.2, 0.2, 0.2], 0.1), ([0.6, 0.5, 0.4], 0.3)] {
        assert_eq!(
            ix.select_sphere(c, r, BUDGET, Some(&both)),
            ix.select_sphere(c, r, BUDGET, None)
        );
    }
}

#[test]
fn ptypes_filter_empty_or_unknown_selects_nothing() {
    let ix = ready([true; 3]);
    for list in [names(&[]), names(&["stars"]), names(&["DM"])] {
        let (prim, kern) = ix.select_box([0.0; 3], [1.0; 3], BUDGET, Some(&list));
        assert!(prim.is_empty() && kern.is_empty(), "{list:?}");
    }
}

/// Filtering by one type gives exactly that type's entries of the unfiltered
/// result: the filter only drops units, never changes the geometry.
#[test]
fn ptypes_filter_is_a_restriction_of_the_unfiltered_result() {
    let ix = ready([true; 3]);
    let mut rng = Rng::new(31);
    for _ in 0..20 {
        let c = rng.point();
        let r = rng.range(0.01, 0.3);
        let (all_p, all_k) = ix.select_sphere(c, r, BUDGET, None);
        for t in ["dm", "gas"] {
            let (p, k) = ix.select_sphere(c, r, BUDGET, Some(&names(&[t])));
            assert_eq!(p.get(t), all_p.get(t), "primary {t} c={c:?} r={r}");
            assert_eq!(k.get(t), all_k.get(t), "kernel {t} c={c:?} r={r}");
            assert!(p.keys().chain(k.keys()).all(|k| k == t), "only {t}");
        }
    }
}

#[test]
fn kernel_reaching_in_is_a_kernel_hit_not_primary() {
    let mut ix = new([true; 3]);
    ix.add(5, "gas".into(), &[[0.3, 0.5, 0.5]], Some(&[0.1]))
        .unwrap();
    let ix = ix.finalize(None);
    let (prim, kern) = ix.select_sphere([0.37, 0.5, 0.5], 0.01, BUDGET, None);
    assert!(prim.is_empty(), "{prim:?}");
    assert_eq!(kern.get("gas"), Some(&vec![5]));
}

#[test]
fn periodic_index_wraps_and_nonperiodic_does_not() {
    for (periodic, want) in [([true; 3], true), ([false; 3], false)] {
        let mut ix = new(periodic);
        ix.add(0, "dm".into(), &[[0.01, 0.5, 0.5]], None).unwrap();
        ix.add(1, "gas".into(), &[[0.02, 0.5, 0.5]], Some(&[0.05]))
            .unwrap();
        let ix = ix.finalize(None);
        let (prim, kern) = ix.select_sphere([0.98, 0.5, 0.5], 0.04, BUDGET, None);
        assert_eq!(
            prim.contains_key("dm"),
            want,
            "primary, periodic={periodic:?}"
        );
        assert_eq!(
            kern.contains_key("gas"),
            want,
            "kernel, periodic={periodic:?}"
        );
    }
}

#[test]
fn coarsening_only_adds_chunks() {
    let fine = ready([true; 3]);
    let coarse = built([true; 3]).finalize(Some(3));
    let mut rng = Rng::new(33);
    for _ in 0..50 {
        let (c, r) = (rng_point(&mut rng), rng.range(0.005, 0.2));
        let (fp, fk) = fine.select_sphere(c, r, BUDGET, None);
        let (cp, ck) = coarse.select_sphere(c, r, BUDGET, None);
        for (t, chunks) in &fp {
            for c in chunks {
                assert!(cp[t].contains(c), "lost chunk {c} of ptype {t}");
            }
        }
        assert_eq!(fk, ck, "coarsen only touches primary sets");
    }
}

#[test]
fn coarsening_shrinks_the_index() {
    let ix = built([true; 3]);
    let before = ix.stats().serialized_primary;
    let ix = ix.finalize(Some(3));
    assert!(ix.stats().serialized_primary < before);
}

// ------------------------------------------------------------------ to_bytes

#[test]
fn header_layout() {
    let b = empty([true, false, true]).to_bytes(HASH);
    assert_eq!(b.len(), HEADER, "an empty index is just the header");
    assert_eq!(&b[..8], MAGIC_FINAL);
    let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let f64_at = |o: usize| f64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    assert_eq!(
        (u32_at(ORDER_AT), u32_at(ORDER_AT + 4), u32_at(ORDER_AT + 8)),
        (8, 6, 2),
        "order, kernel_order, extra"
    );
    let edges: Vec<f64> = (0..6).map(|i| f64_at(EDGES_AT + 8 * i)).collect();
    assert_eq!(edges, [-1.0, -2.0, -3.0, 1.0, 2.0, 3.0]);
    assert_eq!(u32_at(FLAGS_AT), 0b101, "periodic flags, bit i = axis i");
    assert_eq!(u32_at(NUNITS_AT), 0, "nunits of an empty index");
}

#[test]
fn nunits_counts_primary_and_kernel_records() {
    let ix = ready([true; 3]);
    let b = ix.to_bytes(HASH);
    let n = u32::from_le_bytes(b[NUNITS_AT..NUNITS_AT + 4].try_into().unwrap());
    let s = ix.stats();
    assert_eq!(n as usize, s.units_primary + s.units_kernel);
    assert_eq!(n, 12, "8 primary + 4 kernel records");
}

/// A stored nunits that disagrees with the records that follow is an error,
/// whichever way it's off: too small leaves records over (trailing bytes),
/// too large runs out of bytes (truncated).
#[test]
fn wrong_nunits_is_an_error() {
    let b = ready([true; 3]).to_bytes(HASH);
    for n in [0u32, 1, 11] {
        let mut m = b.clone();
        m[NUNITS_AT..NUNITS_AT + 4].copy_from_slice(&n.to_le_bytes());
        let e = expect_err(load(&m));
        assert!(
            matches!(e, Error::TrailingBytes { .. }),
            "nunits = {n}: {e}"
        );
    }
    for n in [13u32, 1000, u32::MAX] {
        let mut m = b.clone();
        m[NUNITS_AT..NUNITS_AT + 4].copy_from_slice(&n.to_le_bytes());
        let e = expect_err(load(&m));
        assert!(matches!(e, Error::Truncated), "nunits = {n}: {e}");
    }
}

/// Byte length of the record starting at `at`.
fn record_len(b: &[u8], at: usize) -> usize {
    let name = b[at + 4] as usize;
    let len_at = at + 4 + 1 + name + 1;
    let roaring = u64::from_le_bytes(b[len_at..len_at + 8].try_into().unwrap()) as usize;
    UNIT_HEADER + name + roaring
}

/// The same unit twice (same kind) is rejected, not silently overwritten.
#[test]
fn duplicate_record_is_rejected() {
    let b = ready([true; 3]).to_bytes(HASH);
    let first = b[HEADER..HEADER + record_len(&b, HEADER)].to_vec();
    let mut m = b.clone();
    m.extend_from_slice(&first);
    m[NUNITS_AT..NUNITS_AT + 4].copy_from_slice(&13u32.to_le_bytes());
    match expect_err(load(&m)) {
        Error::DuplicateUnit { chunk, ptype } => assert_eq!((chunk, ptype.as_str()), (0, "dm")),
        e => panic!("expected DuplicateUnit, got {e}"),
    }
}

/// The same unit as a primary and a kernel record is normal, not a duplicate.
#[test]
fn same_unit_in_primary_and_kernel_is_not_a_duplicate() {
    let mut ix = Builder::new(8, 6, 2, [0.0; 3], [1.0; 3], [true; 3]).unwrap();
    ix.add(0, "gas".into(), &[[0.5; 3]], Some(&[0.1])).unwrap();
    let b = ix.finalize(None).to_bytes(HASH);
    assert!(load(&b).is_ok());
}

#[test]
fn flags_cover_each_axis() {
    for (periodic, flags) in [
        ([false; 3], 0),
        ([true, false, false], 1),
        ([false, true, false], 2),
        ([false, false, true], 4),
        ([true; 3], 7),
    ] {
        let b = empty(periodic).to_bytes(HASH);
        assert_eq!(
            u32::from_le_bytes(b[FLAGS_AT..FLAGS_AT + 4].try_into().unwrap()),
            flags
        );
    }
}

#[test]
fn byte_length_matches_stats() {
    let ix = ready([true; 3]);
    let s = ix.stats();
    let units = s.units_primary + s.units_kernel;
    assert_eq!(
        ix.to_bytes(HASH).len(),
        HEADER
            + UNIT_HEADER * units
            + BUILT_NAME_BYTES
            + s.serialized_primary
            + s.serialized_kernel
    );
}

#[test]
fn stats_counts_units() {
    let s = built([true; 3]).stats();
    assert_eq!(s.units_primary, 8, "4 chunks x 2 ptypes");
    assert_eq!(s.units_kernel, 4, "only gas has hsml");
    assert!(s.card_primary > 0 && s.card_kernel > 0);
    assert!(s.containers_primary > 0 && s.containers_kernel > 0);
}

// ------------------------------------------------------------------ select_callback
//
// The callback stands in for yt's `select_bbox_edge`: it gets an opaque
// context pointer and a node box in code units, and returns 0 (outside),
// 1 (inside) or 2 (partial). Here the context points at a Rust value.

/// An axis-aligned box in code units, classified like `Sel::Box`
/// (non-periodic; touching a face is outside).
struct CodeBox {
    lo: [f64; 3],
    hi: [f64; 3],
}

unsafe extern "C" fn box_cb(ctx: *mut c_void, lo: *const f64, hi: *const f64) -> c_int {
    let b = unsafe { &*(ctx as *const CodeBox) };
    let (lo, hi) = unsafe {
        (
            std::slice::from_raw_parts(lo, 3),
            std::slice::from_raw_parts(hi, 3),
        )
    };
    if (0..3).any(|ax| hi[ax] <= b.lo[ax] || lo[ax] >= b.hi[ax]) {
        0
    } else if (0..3).all(|ax| lo[ax] >= b.lo[ax] && hi[ax] <= b.hi[ax]) {
        1
    } else {
        2
    }
}

/// Records every node box it is asked about, and calls them all partial.
unsafe extern "C" fn record_cb(ctx: *mut c_void, lo: *const f64, hi: *const f64) -> c_int {
    let seen = unsafe { &*(ctx as *const Mutex<Vec<([f64; 3], [f64; 3])>>) };
    let (lo, hi) = unsafe { (*(lo as *const [f64; 3]), *(hi as *const [f64; 3])) };
    seen.lock().unwrap().push((lo, hi));
    2
}

unsafe extern "C" fn outside_cb(_: *mut c_void, _: *const f64, _: *const f64) -> c_int {
    0
}

unsafe extern "C" fn inside_cb(_: *mut c_void, _: *const f64, _: *const f64) -> c_int {
    1
}

fn ctx_of<T>(x: &T) -> Ctx {
    Ctx(x as *const T as *mut c_void)
}

/// On a non-cubic domain, so a mix-up between unit and code coordinates in
/// `select_callback` shows.
#[test]
fn callback_box_matches_select_box() {
    let ix = built_in(LEFT, RIGHT, [false; 3]).finalize(None);
    let mut rng = Rng::new(40);
    let mut boxes: Vec<([f64; 3], [f64; 3])> = CENTRES
        .iter()
        .map(|c| (c.map(|v| v - 0.03), c.map(|v| v + 0.07)))
        .collect();
    for _ in 0..40 {
        let lo = [0, 1, 2].map(|_| rng.range(0.0, 0.8));
        boxes.push((lo, lo.map(|v| v + rng.range(0.01, 0.2))));
    }
    let mut nonempty = 0;
    for (lo, hi) in boxes {
        let (lo, hi) = (to_code(lo, LEFT, RIGHT), to_code(hi, LEFT, RIGHT));
        let b = CodeBox { lo, hi };
        let got = ix.select_callback(box_cb, ctx_of(&b), BUDGET, None);
        let want = ix.select_box(lo, hi, BUDGET, None);
        assert_eq!(got, want, "box {lo:?}..{hi:?}");
        nonempty += !want.0.is_empty() as usize;
    }
    assert!(nonempty >= CENTRES.len(), "the boxes hit something");
}

#[test]
fn callback_sees_code_units() {
    let ix = built_in(LEFT, RIGHT, [false; 3]).finalize(None);
    let seen = Mutex::new(Vec::new());
    ix.select_callback(record_cb, ctx_of(&seen), 64, None);
    let seen = seen.into_inner().unwrap();
    assert_eq!(seen.len(), 1 + 8 + 64, "levels 0..=2 with budget 64");
    assert!(
        seen.contains(&(LEFT, RIGHT)),
        "the root is the whole domain"
    );
    for (lo, hi) in &seen {
        for ax in 0..3 {
            assert!(LEFT[ax] <= lo[ax] && lo[ax] < hi[ax] && hi[ax] <= RIGHT[ax]);
        }
    }
}

#[test]
fn callback_all_outside_selects_nothing() {
    let ix = ready([true; 3]);
    let (prim, kern) = ix.select_callback(outside_cb, Ctx(std::ptr::null_mut()), BUDGET, None);
    assert!(prim.is_empty() && kern.is_empty(), "{prim:?} {kern:?}");
}

#[test]
fn callback_all_inside_selects_everything() {
    let ix = ready([true; 3]);
    let got = ix.select_callback(inside_cb, Ctx(std::ptr::null_mut()), BUDGET, None);
    assert_eq!(got, ix.select_box([0.0; 3], [1.0; 3], BUDGET, None));
}

#[test]
fn callback_respects_ptypes() {
    let ix = ready([true; 3]);
    let dm = names(&["dm"]);
    let (prim, kern) = ix.select_callback(inside_cb, Ctx(std::ptr::null_mut()), BUDGET, Some(&dm));
    assert_eq!(prim.keys().collect::<Vec<_>>(), ["dm"]);
    assert!(kern.is_empty());
}

// ------------------------------------------------------------------ from_bytes

#[test]
fn round_trip_keeps_everything() {
    let ix = built_in(LEFT, RIGHT, [true, false, true]).finalize(Some(3));
    let bytes = ix.to_bytes(HASH);
    let back = load(&bytes).unwrap();
    assert_eq!(back.to_bytes(HASH), bytes);
    // distinct kernel_order and extra: catches them being swapped
    assert_eq!(
        (back.order(), back.kernel_order(), back.kernel_extra()),
        (8, 6, 2)
    );
    assert_eq!(back.left_edge(), [-1.0, -2.0, -3.0]);
    assert_eq!(back.right_edge(), [1.0, 2.0, 3.0]);
    assert_eq!(back.periodic(), [true, false, true]);
    let mut rng = Rng::new(34);
    for _ in 0..20 {
        let c = to_code(rng_point(&mut rng), LEFT, RIGHT);
        let r = rng.range(0.01, 0.5);
        assert_eq!(
            ix.select_sphere(c, r, BUDGET, None),
            back.select_sphere(c, r, BUDGET, None)
        );
    }
}

#[test]
fn round_trip_keeps_stats() {
    let ix = ready([true; 3]);
    let back = load(&ix.to_bytes(HASH)).unwrap();
    let (a, b) = (ix.stats(), back.stats());
    assert_eq!(
        (
            a.units_primary,
            a.units_kernel,
            a.card_primary,
            a.card_kernel
        ),
        (
            b.units_primary,
            b.units_kernel,
            b.card_primary,
            b.card_kernel
        )
    );
}

/// The magic `e` reports: (received, expected). Panics if `e` isn't BadMagic.
fn magic_of(e: Error) -> ([u8; 8], [u8; 8]) {
    match e {
        Error::BadMagic { received, expected } => (received, expected),
        e => panic!("expected BadMagic, got {e}"),
    }
}

#[test]
fn bad_magic_reports_what_it_got_and_wanted() {
    assert_eq!(
        magic_of(expect_err(load(b"NOTYTSI!"))),
        (*b"NOTYTSI!", *MAGIC_FINAL)
    );
    // the pre-release string magics: tag matches, reserved byte doesn't
    let mut b = empty([true; 3]).to_bytes(HASH);
    b[..8].copy_from_slice(b"YTSI0002");
    assert_eq!(magic_of(expect_err(load(&b))), (*b"YTSI0002", *MAGIC_FINAL));
}

/// Inputs shorter than the magic are BadMagic, not a panic. What `received`
/// holds for them is up to the implementation, so only `expected` is checked.
#[test]
fn input_shorter_than_the_magic_is_bad_magic() {
    for data in [&b""[..], b"Y", b"YTSI000"] {
        let (_, expected) = magic_of(expect_err(load(data)));
        assert_eq!(&expected, MAGIC_FINAL, "{data:?}");
        let (_, expected) = magic_of(expect_err(Builder::from_partial_bytes(data)));
        assert_eq!(&expected, MAGIC_PARTIAL, "{data:?}");
    }
}

#[test]
fn partial_and_final_blobs_are_rejected_by_each_other() {
    let mut ix = Builder::new(8, 7, 2, [0.0; 3], [1.0; 3], [true; 3]).unwrap();
    ix.add(0, "gas".into(), &[[0.5; 3]], Some(&[0.1])).unwrap();
    let partial = ix.to_partial_bytes();
    assert_eq!(&partial[..8], MAGIC_PARTIAL);
    match expect_err(load(&partial)) {
        Error::WrongFileKind { found, expected } => assert_eq!((found, expected), (1, 0)),
        e => panic!("expected WrongFileKind, got {e}"),
    }
    let fin = ix.finalize(None).to_bytes(HASH);
    match expect_err(Builder::from_partial_bytes(&fin)) {
        Error::WrongFileKind { found, expected } => assert_eq!((found, expected), (0, 1)),
        e => panic!("expected WrongFileKind, got {e}"),
    }
}

#[test]
fn partial_round_trip_is_byte_identical() {
    let mut rng = Rng::new(500);
    let mut ix = Builder::new(8, 7, 2, LEFT, RIGHT, [true, false, true]).unwrap();
    for c in 0..4u32 {
        let pts: Vec<_> = (0..200)
            .map(|_| [0, 1, 2].map(|ax| rng.range(LEFT[ax], RIGHT[ax])))
            .collect();
        let h: Vec<f64> = (0..200).map(|_| rng.range(0.1, 2.0)).collect();
        ix.add(c, "dm".into(), &pts, None).unwrap();
        ix.add(c, "gas".into(), &pts, Some(&h)).unwrap();
    }
    let b = ix.to_partial_bytes();
    let back = Builder::from_partial_bytes(&b).unwrap();
    assert_eq!(back.to_partial_bytes(), b);
    // finalizing either gives the same index
    assert_eq!(
        back.finalize(Some(3)).to_bytes(HASH),
        ix.finalize(Some(3)).to_bytes(HASH)
    );
}

#[test]
fn truncated_header() {
    let b = empty([true; 3]).to_bytes(HASH);
    for len in 8..HEADER {
        let e = expect_err(load(&b[..len]));
        assert!(matches!(e, Error::Truncated), "len {len}: {e}");
    }
}

/// Every proper prefix is an error, never a panic, and never a smaller valid
/// index. Before `nunits`, a cut exactly between two records was accepted.
#[test]
fn every_truncation_is_an_error() {
    let b = ready([true; 3]).to_bytes(HASH);
    for len in 0..b.len() {
        let e = expect_err(load(&b[..len]));
        if len < 8 {
            assert!(matches!(e, Error::BadMagic { .. }), "len {len}: {e}");
        } else {
            assert!(matches!(e, Error::Truncated), "len {len}: {e}");
        }
    }
    let mut ix = Builder::new(8, 6, 2, [0.0; 3], [1.0; 3], [true; 3]).unwrap();
    ix.add(0, "gas".into(), &[[0.5; 3]], Some(&[0.1])).unwrap();
    let p = ix.to_partial_bytes();
    for len in 0..p.len() {
        assert!(
            Builder::from_partial_bytes(&p[..len]).is_err(),
            "partial len {len}"
        );
    }
}

/// Anything after the last record is an error: junk shorter than a record,
/// the start of a record, or a whole second blob.
#[test]
fn trailing_bytes_are_an_error() {
    let b = ready([true; 3]).to_bytes(HASH);
    let record_start = b[HEADER..HEADER + UNIT_HEADER + 10].to_vec(); // looks like a record header
    for extra in [vec![0u8], vec![1, 2, 3], record_start, b.clone()] {
        let mut m = b.clone();
        m.extend_from_slice(&extra);
        match expect_err(load(&m)) {
            Error::TrailingBytes { got } => assert_eq!(got, extra.len()),
            e => panic!(
                "{} extra bytes: expected TrailingBytes, got {e}",
                extra.len()
            ),
        }
    }
}

#[test]
fn unknown_flag_bits_are_rejected() {
    let mut b = empty([true; 3]).to_bytes(HASH);
    b[FLAGS_AT..FLAGS_AT + 4].copy_from_slice(&0b1111u32.to_le_bytes());
    assert!(matches!(expect_err(load(&b)), Error::BadFlags(0b1111)));
}

#[test]
fn order_above_10_in_file_is_rejected() {
    let mut b = empty([true; 3]).to_bytes(HASH);
    b[ORDER_AT..ORDER_AT + 4].copy_from_slice(&11u32.to_le_bytes());
    assert!(matches!(expect_err(load(&b)), Error::BadOrder(11)));
}

#[test]
fn unknown_unit_kind_is_rejected() {
    let mut b = ready([true; 3]).to_bytes(HASH);
    b[HEADER + 4 + 1 + 2] = 2; // kind byte of the first unit, (0, "dm")
    assert!(matches!(expect_err(load(&b)), Error::BadKind(2)));
}

#[test]
fn corrupt_roaring_data_is_rejected() {
    let mut b = ready([true; 3]).to_bytes(HASH);
    let start = HEADER + UNIT_HEADER + 2; // first unit's name is "dm"
    b[start..start + 4].copy_from_slice(&[0xFF; 4]); // the Roaring cookie
    assert!(matches!(expect_err(load(&b)), Error::Roaring(_)));
}

// ------------------------------------------------------------------ errors

#[test]
fn errors_are_std_errors_with_useful_messages() {
    let e = Error::HsmlLength { hsml: 2, pts: 3 };
    let msg = e.to_string();
    assert!(msg.contains('2') && msg.contains('3'), "{msg}");
    let dyn_err: &dyn std::error::Error = &e;
    assert!(!dyn_err.to_string().is_empty());
    assert!(Error::BadOrder(11).to_string().contains("11"));
    assert!(!format!("{:?}", Error::Truncated).is_empty());
}

// ------------------------------------------------------------------ finalize

#[test]
fn finalize_without_coarsening_keeps_the_data() {
    let b = built([true; 3]);
    let before = b.stats();
    let after = b.finalize(None).stats();
    assert_eq!(
        (
            before.units_primary,
            before.units_kernel,
            before.card_primary,
            before.card_kernel
        ),
        (
            after.units_primary,
            after.units_kernel,
            after.card_primary,
            after.card_kernel
        )
    );
}

#[test]
fn finalize_keeps_parameters() {
    let ix = built_in(LEFT, RIGHT, [true, false, true]).finalize(Some(3));
    assert_eq!(
        (ix.order(), ix.kernel_order(), ix.kernel_extra()),
        (8, 6, 2)
    );
    assert_eq!(ix.left_edge(), [-1.0, -2.0, -3.0]);
    assert_eq!(ix.right_edge(), [1.0, 2.0, 3.0]);
    assert_eq!(ix.periodic(), [true, false, true]);
}

#[test]
fn coarsening_only_touches_primary_sets() {
    let fine = ready([true; 3]).stats();
    let coarse = built([true; 3]).finalize(Some(3)).stats();
    assert_eq!(fine.serialized_kernel, coarse.serialized_kernel);
    assert_eq!(fine.card_kernel, coarse.card_kernel);
}

// ------------------------------------------------------------------ ptypes, nchunks

#[test]
fn ptypes_are_sorted_and_distinct() {
    let mut ix = new([true; 3]);
    for (c, t) in [(0, "stars"), (1, "dm"), (0, "gas"), (2, "dm"), (1, "gas")] {
        ix.add(c, t.into(), &[[0.5; 3]], None).unwrap();
    }
    assert_eq!(ix.ptypes(), ["dm", "gas", "stars"]);
    assert_eq!(ix.finalize(Some(3)).ptypes(), ["dm", "gas", "stars"]);
}

#[test]
fn empty_index_has_no_ptypes_or_chunks() {
    let ix = new([true; 3]);
    assert!(ix.ptypes().is_empty());
    assert_eq!(ix.nchunks(), 0);
}

#[test]
fn nchunks_counts_distinct_chunk_ids_across_types() {
    let ix = built([true; 3]);
    assert_eq!(ix.nchunks(), 4);
    assert_eq!(ix.finalize(Some(3)).nchunks(), 4);
}

/// A chunk counts once `add` was called for it, even with no particles;
/// that's what yt's chunk count will be compared against.
#[test]
fn nchunks_counts_chunks_added_with_no_particles() {
    for coarsen in [None, Some(3)] {
        let mut ix = built([true; 3]);
        ix.add(9, "dm".into(), &[], None).unwrap();
        ix.add(10, "gas".into(), &[], Some(&[])).unwrap();
        assert_eq!(ix.nchunks(), 6);
        let ix = ix.finalize(coarsen);
        assert_eq!(ix.nchunks(), 6, "coarsen {coarsen:?}");
        let back = load(&ix.to_bytes(HASH)).unwrap();
        assert_eq!(back.nchunks(), 6, "round trip, coarsen {coarsen:?}");
    }
}

/// Chunk ids are labels, not positions: sparse ids count as they are.
#[test]
fn nchunks_is_a_count_not_the_largest_id() {
    let mut ix = new([true; 3]);
    ix.add(5, "dm".into(), &[[0.1; 3]], None).unwrap();
    ix.add(1000, "dm".into(), &[[0.9; 3]], None).unwrap();
    assert_eq!(ix.nchunks(), 2);
}

/// Names are stored with a one-byte length, so `add` caps them at 255 bytes.
#[test]
fn ptype_names_over_255_bytes_are_rejected() {
    let mut ix = new([true; 3]);
    ix.add(0, "p".repeat(255), &[[0.1; 3]], None).unwrap();
    let e = expect_err(ix.add(1, "p".repeat(256), &[[0.1; 3]], None));
    assert!(matches!(e, Error::NameTooLong(_)), "{e}");
    // and nothing was added for the rejected call
    assert_eq!(ix.nchunks(), 1);
    assert_eq!(ix.ptypes(), ["p".repeat(255)]);
}

/// The limit is in bytes, not characters: 星 is 3 bytes in UTF-8.
#[test]
fn ptype_name_limit_counts_bytes_not_chars() {
    let mut ix = new([true; 3]);
    ix.add(0, "星".repeat(85), &[[0.1; 3]], None).unwrap(); // 255 bytes
    let e = expect_err(ix.add(1, "星".repeat(86), &[[0.1; 3]], None)); // 258 bytes
    assert!(matches!(e, Error::NameTooLong(_)), "{e}");
}

/// The rejection happens before anything else, including with hsml.
#[test]
fn long_name_is_rejected_with_hsml_too() {
    let mut ix = new([true; 3]);
    let e = expect_err(ix.add(0, "g".repeat(300), &[[0.1; 3]], Some(&[0.1])));
    assert!(matches!(e, Error::NameTooLong(_)), "{e}");
    assert_eq!(ix.stats().units_kernel, 0);
}
