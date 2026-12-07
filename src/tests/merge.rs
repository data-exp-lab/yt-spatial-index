//! `Builder::merge` (TODO item 6b).
//!
//! Compares merged and single builds through `stats` and selections only, so
//! these don't depend on items 5 or 7. The byte-identical check is in
//! `pending_persist.rs`.

use super::Rng;
use crate::error::Error;
use crate::index::{Builder, Finalized};

const LEFT: [f64; 3] = [-1.0, -2.0, -3.0];
const RIGHT: [f64; 3] = [3.0, 2.0, 1.0];
const PER: [bool; 3] = [true, false, true];

pub(super) struct Chunk {
    pub dm: Vec<[f64; 3]>,
    pub gas: Vec<[f64; 3]>,
    pub h: Vec<f64>,
}

pub(super) fn chunks() -> Vec<Chunk> {
    let mut rng = Rng::new(300);
    (0..8)
        .map(|_| {
            let c = [0, 1, 2].map(|ax| rng.range(LEFT[ax] + 0.5, RIGHT[ax] - 0.5));
            let blob = |rng: &mut Rng| -> Vec<[f64; 3]> {
                (0..300).map(|_| rng.in_ball(c, 0.4)).collect()
            };
            let dm = blob(&mut rng);
            let gas = blob(&mut rng);
            let h = (0..300).map(|_| rng.range(0.01, 0.1)).collect();
            Chunk { dm, gas, h }
        })
        .collect()
}

pub(super) fn new() -> Builder {
    Builder::new(8, 7, 2, LEFT, RIGHT, PER).unwrap()
}

pub(super) fn build(chs: &[Chunk], which: impl IntoIterator<Item = usize>) -> Builder {
    let mut ix = new();
    for c in which {
        let ch = &chs[c];
        ix.add(c as u32, "dm".into(), &ch.dm, None).unwrap();
        ix.add(c as u32, "gas".into(), &ch.gas, Some(&ch.h))
            .unwrap();
    }
    ix
}

/// Same units, same sizes, same answers to a battery of queries.
fn assert_same(a: &Finalized, b: &Finalized) {
    let (sa, sb) = (a.stats(), b.stats());
    assert_eq!(
        (
            sa.units_primary,
            sa.units_kernel,
            sa.card_primary,
            sa.card_kernel
        ),
        (
            sb.units_primary,
            sb.units_kernel,
            sb.card_primary,
            sb.card_kernel
        )
    );
    assert_eq!(
        (sa.serialized_primary, sa.serialized_kernel),
        (sb.serialized_primary, sb.serialized_kernel)
    );
    assert_eq!(a.ptypes(), b.ptypes());
    assert_eq!(a.nchunks(), b.nchunks());
    let mut rng = Rng::new(301);
    for _ in 0..30 {
        let c = [0, 1, 2].map(|ax| rng.range(LEFT[ax], RIGHT[ax]));
        let r = rng.range(0.05, 1.5);
        assert_eq!(
            a.select_sphere(c, r, 65536, None),
            b.select_sphere(c, r, 65536, None),
            "c={c:?} r={r}"
        );
    }
    assert_eq!(
        a.select_ranges(&[(0, 1 << 24)], None).unwrap(),
        b.select_ranges(&[(0, 1 << 24)], None).unwrap()
    );
}

#[test]
fn merge_equals_single_build() {
    let chs = chunks();
    for coarsen in [None, Some(3)] {
        let whole = build(&chs, 0..8).finalize(coarsen);
        let mut a = build(&chs, 0..4);
        let b = build(&chs, 4..8);
        a.merge(&b).unwrap();
        assert_same(&a.finalize(coarsen), &whole);
    }
}

#[test]
fn merge_of_interleaved_and_overlapping_chunks_is_a_union() {
    let chs = chunks();
    let whole = build(&chs, 0..8).finalize(Some(3));
    // evens and odds, plus chunk 3 on both sides
    let mut a = build(&chs, [0, 2, 3, 4, 6]);
    let b = build(&chs, [1, 3, 5, 7]);
    a.merge(&b).unwrap();
    assert_same(&a.finalize(Some(3)), &whole);
}

#[test]
fn merge_of_split_particles_in_one_unit_is_a_union() {
    let chs = chunks();
    let ch = &chs[0];
    let mut whole = new();
    whole.add(0, "gas".into(), &ch.gas, Some(&ch.h)).unwrap();
    let mut a = new();
    a.add(0, "gas".into(), &ch.gas[..100], Some(&ch.h[..100]))
        .unwrap();
    let mut b = new();
    b.add(0, "gas".into(), &ch.gas[100..], Some(&ch.h[100..]))
        .unwrap();
    a.merge(&b).unwrap();
    assert_same(&a.finalize(None), &whole.finalize(None));
}

#[test]
fn merge_with_an_empty_index_changes_nothing() {
    let chs = chunks();
    let whole = build(&chs, 0..8).finalize(Some(3));
    let mut a = build(&chs, 0..8);
    a.merge(&new()).unwrap();
    assert_same(&a.finalize(Some(3)), &whole);
    let mut e = new();
    e.merge(&build(&chs, 0..8)).unwrap();
    assert_same(&e.finalize(Some(3)), &whole);
}

#[test]
fn merge_leaves_other_unchanged() {
    let chs = chunks();
    let mut a = build(&chs, 0..4);
    let b = build(&chs, 4..8);
    let before = b.stats();
    a.merge(&b).unwrap();
    let after = b.stats();
    assert_eq!(
        (
            before.card_primary,
            before.card_kernel,
            before.units_primary
        ),
        (after.card_primary, after.card_kernel, after.units_primary)
    );
}

#[test]
fn merge_rejects_every_mismatched_parameter() {
    let ok = || Builder::new(8, 7, 2, LEFT, RIGHT, PER).unwrap();
    let mut right2 = RIGHT;
    right2[1] += 1.0;
    let mut left2 = LEFT;
    left2[2] -= 1.0;
    let others = [
        ("order", Builder::new(9, 7, 2, LEFT, RIGHT, PER)),
        ("kernel_order", Builder::new(8, 6, 2, LEFT, RIGHT, PER)),
        ("kernel_extra", Builder::new(8, 7, 1, LEFT, RIGHT, PER)),
        ("left_edge", Builder::new(8, 7, 2, left2, RIGHT, PER)),
        ("right_edge", Builder::new(8, 7, 2, LEFT, right2, PER)),
        ("periodic", Builder::new(8, 7, 2, LEFT, RIGHT, [true; 3])),
    ];
    for (field, other) in others {
        let mut a = ok();
        let other = other.unwrap();
        match a.merge(&other) {
            Err(Error::Mismatch {
                field: f,
                expected,
                got,
            }) => {
                assert_eq!(f, field, "names the field that differs");
                assert_ne!(expected, got, "{field}");
            }
            r => panic!("{field}: expected Mismatch, got {r:?}"),
        }
        assert_eq!(a.stats().units_primary, 0, "{field}: nothing merged");
    }
}
