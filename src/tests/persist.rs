//! Saving and loading a finalized index (TODO item 7): `to_bytes(hash)`,
//! `from_bytes(data, hash, nchunks)`, and the stale checks.

use super::{blob, Rng, MAGIC_FINAL, MAGIC_PARTIAL};
use crate::error::Error;
use crate::index::{Builder, Finalized};

const LEFT: [f64; 3] = [-10.0, 0.0, 5.0];
const RIGHT: [f64; 3] = [30.0, 20.0, 15.0];
const HASH: &str = "abc123";

fn code(u: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|ax| LEFT[ax] + u[ax] * (RIGHT[ax] - LEFT[ax]))
}

/// Four chunks with dm and gas, plus chunk 7 added with no particles.
fn add_all(ix: &mut Builder, order: &[usize]) {
    let mut rng = Rng::new(400);
    let centres = [
        [0.2, 0.2, 0.2],
        [0.7, 0.3, 0.6],
        [0.4, 0.8, 0.8],
        [0.8, 0.7, 0.3],
    ];
    let data: Vec<_> = centres
        .iter()
        .map(|c| {
            let dm: Vec<_> = blob(&mut rng, *c, 0.05, 300)
                .into_iter()
                .map(code)
                .collect();
            let gas: Vec<_> = blob(&mut rng, *c, 0.05, 300)
                .into_iter()
                .map(code)
                .collect();
            let h: Vec<f64> = (0..300).map(|_| rng.range(0.01, 0.3)).collect();
            (dm, gas, h)
        })
        .collect();
    for &c in order {
        let (dm, gas, h) = &data[c];
        ix.add(c as u32, "dm".into(), dm, None).unwrap();
        ix.add(c as u32, "gas".into(), gas, Some(h)).unwrap();
    }
    ix.add(7, "dm".into(), &[], None).unwrap();
}

fn new() -> Builder {
    Builder::new(8, 7, 2, LEFT, RIGHT, [true, false, true]).unwrap()
}

fn ready(coarsen: Option<u32>) -> Finalized {
    let mut ix = new();
    add_all(&mut ix, &[0, 1, 2, 3]);
    ix.finalize(coarsen)
}

fn expect_err<T>(r: Result<T, Error>) -> Error {
    match r {
        Ok(_) => panic!("expected an error"),
        Err(e) => e,
    }
}

#[test]
fn bytes_start_with_the_magic() {
    assert!(ready(None).to_bytes(HASH).starts_with(MAGIC_FINAL));
}

#[test]
fn round_trip_keeps_everything() {
    for coarsen in [None, Some(3)] {
        let ix = ready(coarsen);
        let n = ix.nchunks();
        let back = Finalized::from_bytes(&ix.to_bytes(HASH), HASH, n).unwrap();
        assert_eq!(
            (back.order(), back.kernel_order(), back.kernel_extra()),
            (ix.order(), ix.kernel_order(), ix.kernel_extra())
        );
        assert_eq!(back.left_edge(), LEFT);
        assert_eq!(back.right_edge(), RIGHT);
        assert_eq!(back.periodic(), [true, false, true]);
        assert_eq!(back.ptypes(), ix.ptypes());
        assert_eq!(back.nchunks(), n);
        let mut rng = Rng::new(401);
        for _ in 0..20 {
            let c = code([rng.f64(), rng.f64(), rng.f64()]);
            let r = rng.range(0.1, 5.0);
            assert_eq!(
                back.select_sphere(c, r, 65536, None),
                ix.select_sphere(c, r, 65536, None)
            );
        }
        // and re-serializing gives the same bytes
        assert_eq!(back.to_bytes(HASH), ix.to_bytes(HASH));
    }
}

#[test]
fn nchunks_counts_the_empty_chunk() {
    // chunks 0-3 plus 7 (added with no particles)
    assert_eq!(ready(None).nchunks(), 5);
    assert_eq!(ready(Some(3)).nchunks(), 5);
}

#[test]
fn wrong_hash_or_chunk_count_is_stale() {
    let ix = ready(None);
    let b = ix.to_bytes(HASH);
    let n = ix.nchunks();
    for other in ["other", "", "abc12", "abc1234"] {
        match expect_err(Finalized::from_bytes(&b, other, n)) {
            Error::StaleIndex { hash, expected } => {
                assert_eq!((hash.as_str(), expected.as_str()), (HASH, other))
            }
            e => panic!("hash {other:?}: expected StaleIndex, got {e}"),
        }
    }
    for m in [0, n - 1, n + 1] {
        match expect_err(Finalized::from_bytes(&b, HASH, m)) {
            Error::ChunkCountMismatch { expected, got } => assert_eq!((expected, got), (m, n)),
            e => panic!("nchunks {m}: expected ChunkCountMismatch, got {e}"),
        }
    }
}

/// The hash is checked before nchunks, and both before the body: a stale
/// file is reported as stale even if it's also damaged.
#[test]
fn stale_checks_come_before_the_body() {
    let ix = ready(None);
    let n = ix.nchunks();
    let mut b = ix.to_bytes(HASH);
    let last = b.len() - 1;
    b.truncate(last); // damaged body
    assert!(matches!(
        expect_err(Finalized::from_bytes(&b, "other", n + 1)),
        Error::StaleIndex { .. }
    ));
    assert!(matches!(
        expect_err(Finalized::from_bytes(&b, HASH, n + 1)),
        Error::ChunkCountMismatch { .. }
    ));
    assert!(matches!(
        expect_err(Finalized::from_bytes(&b, HASH, n)),
        Error::Truncated
    ));
}

#[test]
fn any_hash_round_trips() {
    let ix = ready(None);
    let n = ix.nchunks();
    let long = "x".repeat(1000);
    for h in ["", "a", "ünïcødé ✓", long.as_str()] {
        let b = ix.to_bytes(h);
        assert!(Finalized::from_bytes(&b, h, n).is_ok(), "{h:?}");
        // a hash that only differs at the end is still stale
        let other = format!("{h}!");
        assert!(Finalized::from_bytes(&b, &other, n).is_err(), "{h:?}");
    }
}

/// Other format versions are BadVersion; the other kind is WrongFileKind;
/// anything that isn't our header (including the pre-release string magics
/// and a set reserved byte) is BadMagic. `from_bytes` in Python returns
/// None for all of them.
#[test]
fn other_versions_kinds_and_foreign_headers_are_rejected() {
    let b = ready(None).to_bytes(HASH);
    let with = |h: &[u8; 8]| {
        let mut x = b.clone();
        x[..8].copy_from_slice(h);
        expect_err(Finalized::from_bytes(&x, HASH, 5))
    };
    for v in [0u16, 2, 0x0100, u16::MAX] {
        let mut h = *MAGIC_FINAL;
        h[4..6].copy_from_slice(&v.to_le_bytes());
        match with(&h) {
            Error::BadVersion { found, supported } => assert_eq!((found, supported), (v, 1)),
            e => panic!("version {v}: expected BadVersion, got {e}"),
        }
    }
    assert!(matches!(with(MAGIC_PARTIAL), Error::WrongFileKind { .. }));
    let mut reserved = *MAGIC_FINAL;
    reserved[7] = 1;
    for h in [
        b"YTSI0001",
        b"YTSI0002",
        b"YTSP0002",
        b"\0\0\0\0\0\0\0\0",
        &reserved,
    ] {
        assert!(matches!(with(h), Error::BadMagic { .. }), "{h:?}");
    }
}

/// Every proper prefix of a valid blob is an error, never a panic, and never
/// silently accepted as a smaller index. (A prefix that ends exactly between
/// units would parse; a stored unit count, or the nchunks check, catches it.)
#[test]
fn every_truncation_is_an_error() {
    let ix = ready(Some(3));
    let b = ix.to_bytes(HASH);
    let n = ix.nchunks();
    for len in 0..b.len() {
        assert!(
            Finalized::from_bytes(&b[..len], HASH, n).is_err(),
            "prefix of {len} of {} bytes was accepted",
            b.len()
        );
    }
}

/// Random bytes, and valid blobs with random bytes flipped, never panic.
/// (A flipped byte may still parse, e.g. inside an edge value; that's fine.)
#[test]
fn garbage_never_panics() {
    let b = ready(None).to_bytes(HASH);
    let mut rng = Rng::new(402);
    for len in [0, 1, 7, 8, 9, 64, 100, 1000] {
        let junk: Vec<u8> = (0..len).map(|_| rng.u64() as u8).collect();
        assert!(Finalized::from_bytes(&junk, HASH, 5).is_err());
        let mut with_magic = MAGIC_FINAL.to_vec();
        with_magic.extend(&junk);
        let _ = Finalized::from_bytes(&with_magic, HASH, 5);
    }
    for _ in 0..500 {
        let mut m = b.clone();
        let i = (rng.u64() as usize) % m.len();
        m[i] ^= 1 << (rng.u64() % 8);
        let _ = Finalized::from_bytes(&m, HASH, 5);
    }
}

#[test]
fn trailing_bytes_are_an_error() {
    let mut b = ready(None).to_bytes(HASH);
    b.extend_from_slice(b"extra");
    assert!(Finalized::from_bytes(&b, HASH, 5).is_err());
}

#[test]
fn bytes_do_not_depend_on_add_order() {
    let mut a = new();
    add_all(&mut a, &[0, 1, 2, 3]);
    let mut b = new();
    add_all(&mut b, &[3, 1, 0, 2]);
    assert_eq!(
        a.finalize(Some(3)).to_bytes(HASH),
        b.finalize(Some(3)).to_bytes(HASH)
    );
}

#[test]
fn long_ptype_names_are_rejected_in_add() {
    let mut ix = new();
    let ok = "p".repeat(255);
    ix.add(0, ok.clone(), &[code([0.5; 3])], None).unwrap();
    let r = ix.add(1, "p".repeat(256), &[code([0.5; 3])], None);
    assert!(matches!(r, Err(Error::NameTooLong(_))));
    // the 255-byte name round trips
    let ix = ix.finalize(None);
    let back = Finalized::from_bytes(&ix.to_bytes(HASH), HASH, ix.nchunks()).unwrap();
    assert_eq!(back.ptypes(), [ok]);
}

#[test]
fn unicode_ptype_names_round_trip() {
    let mut ix = new();
    ix.add(0, "gäs".into(), &[code([0.5; 3])], None).unwrap();
    ix.add(1, "星".into(), &[code([0.2; 3])], None).unwrap();
    let ix = ix.finalize(None);
    let back = Finalized::from_bytes(&ix.to_bytes(HASH), HASH, 2).unwrap();
    assert_eq!(back.ptypes(), ix.ptypes());
}

#[test]
fn merged_build_is_byte_identical_to_a_single_build() {
    use super::merge::{build, chunks};
    let chs = chunks();
    for coarsen in [None, Some(3), Some(6)] {
        let whole = build(&chs, 0..8).finalize(coarsen);
        let mut a = build(&chs, [5, 0, 2]);
        let b = build(&chs, [7, 1, 3, 4, 6]);
        a.merge(&b).unwrap();
        assert_eq!(
            a.finalize(coarsen).to_bytes(HASH),
            whole.to_bytes(HASH),
            "coarsen {coarsen:?}"
        );
    }
}
