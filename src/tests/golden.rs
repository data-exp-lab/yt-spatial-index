//! Golden bytes: the serialized form of a tiny fixed index, checked in under
//! `src/tests/golden/`. Catches format changes nobody decided on (field order,
//! integer widths, header, a dependency serializing differently).
//!
//! If one of these tests fails:
//! - by accident: fix the code, not the files;
//! - on purpose (the format really changed): bump the format version in
//!   `index.rs`, then regenerate the files with `cargo bless` (an alias in
//!   `.cargo/config.toml` for the ignored `bless` test below) and commit them.
//!
//! The load tests also check that bytes written earlier still read back to
//! the same index, which is what keeps users' caches valid within a version.

use std::path::PathBuf;

use crate::index::{Builder, Finalized};

const HASH: &str = "golden";
const NCHUNKS: u32 = 3;

fn path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("src/tests/golden")
        .join(name)
}

/// Fixed, hand-written input: a non-cubic, partly periodic domain, three
/// chunks, a DM type and an SPH type with smoothing lengths, two chunks
/// sharing a region (so coarsening leaves points) and one alone.
fn builder() -> Builder {
    let left = [-1.0, 0.0, 2.0];
    let right = [3.0, 4.0, 6.0];
    let mut b = Builder::new(4, 4, 2, left, right, [true, true, false]).unwrap();
    let dm0 = [[-0.5, 0.5, 2.5], [-0.4, 0.6, 2.6], [0.0, 1.0, 3.0]];
    let dm1 = [[0.1, 1.1, 3.1], [0.2, 1.2, 3.2], [2.5, 3.5, 5.5]];
    let dm2 = [[2.9, 3.9, 5.9]];
    let gas0 = [[-0.5, 0.5, 2.5], [1.0, 2.0, 4.0]];
    let gas1 = [[2.0, 3.0, 5.0]];
    b.add(0, "dm".into(), &dm0, None).unwrap();
    b.add(1, "dm".into(), &dm1, None).unwrap();
    b.add(2, "dm".into(), &dm2, None).unwrap();
    b.add(0, "gas".into(), &gas0, Some(&[0.3, 0.1])).unwrap();
    b.add(1, "gas".into(), &gas1, Some(&[0.6])).unwrap();
    b
}

fn finalized() -> Finalized {
    builder().finalize(Some(2))
}

fn read(name: &str) -> Vec<u8> {
    std::fs::read(path(name)).unwrap_or_else(|e| {
        panic!("missing golden file {name} ({e}); generate it with `cargo bless` and commit it")
    })
}

fn same_bytes(name: &str, got: &[u8]) {
    let want = read(name);
    if got == want.as_slice() {
        return;
    }
    let at = got
        .iter()
        .zip(&want)
        .position(|(a, b)| a != b)
        .unwrap_or(got.len().min(want.len()));
    panic!(
        "{name}: serialized bytes changed (lengths {} now, {} golden; first \
         difference at byte {at}). If the format change is intended, bump the \
         format version and run `cargo bless`; otherwise fix the code.",
        got.len(),
        want.len()
    );
}

/// Same content: every unit's primary and kernel keys, and the counts.
fn same_index(a: &Finalized, b: &Finalized) {
    assert_eq!(a.nchunks(), b.nchunks());
    assert_eq!(a.ptypes(), b.ptypes());
    for t in a.ptypes() {
        for c in 0..NCHUNKS {
            for kernel in [false, true] {
                assert_eq!(
                    a.keys(c, &t, kernel),
                    b.keys(c, &t, kernel),
                    "{c} {t} {kernel}"
                );
            }
        }
    }
}

#[test]
fn final_bytes_match_golden() {
    same_bytes("final.ysi", &finalized().to_bytes(HASH));
}

#[test]
fn partial_bytes_match_golden() {
    same_bytes("partial.ysi", &builder().to_partial_bytes());
}

#[test]
fn golden_final_bytes_load_as_the_same_index() {
    let loaded = Finalized::from_bytes(&read("final.ysi"), HASH, NCHUNKS as usize).unwrap();
    same_index(&loaded, &finalized());
}

#[test]
fn golden_partial_bytes_load_as_the_same_index() {
    let loaded = Builder::from_partial_bytes(&read("partial.ysi")).unwrap();
    same_index(&loaded.finalize(Some(2)), &finalized());
}

/// Rewrites the golden files from the current code. Run only on purpose:
/// `cargo bless`.
#[test]
#[ignore = "rewrites the golden files; run with `cargo bless`"]
fn bless() {
    std::fs::create_dir_all(path("")).unwrap();
    std::fs::write(path("final.ysi"), finalized().to_bytes(HASH)).unwrap();
    std::fs::write(path("partial.ysi"), builder().to_partial_bytes()).unwrap();
    eprintln!("wrote {}", path("").display());
}
