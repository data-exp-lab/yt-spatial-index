//! Rust-only tests: `cargo test`. No Python involved.
//!
//! Index tests build with `Builder`, then `finalize` before querying or
//! serializing; `Finalized::from_bytes` loads a saved index.

mod coarsen;
mod coarsen_reference;
mod correctness;
mod domain;
mod format;
mod golden;
mod index;
mod kernel;
mod keys;
mod merge;
mod morton;
mod persist;
mod select;

use crate::morton::{cell, morton};

/// The 8-byte headers the library writes, from the one definition in
/// `format.rs` (tag, format version, kind); tests use these instead of
/// spelling the bytes out. `format::header_is_tag_version_kind` pins the
/// literal bytes.
pub(crate) const MAGIC_FINAL: &[u8; 8] = &crate::format::header(crate::format::FileKind::Final);
pub(crate) const MAGIC_PARTIAL: &[u8; 8] = &crate::format::header(crate::format::FileKind::Partial);

/// Small deterministic RNG (splitmix64), so the tests need no extra crates.
pub(crate) struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed)
    }
    pub fn u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [0, 1).
    pub fn f64(&mut self) -> f64 {
        (self.u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// Uniform in [lo, hi).
    pub fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.f64()
    }
    pub fn point(&mut self) -> [f64; 3] {
        [self.f64(), self.f64(), self.f64()]
    }
    /// A point uniformly inside the ball of radius r around c (not wrapped).
    pub fn in_ball(&mut self, c: [f64; 3], r: f64) -> [f64; 3] {
        loop {
            let d = [
                self.range(-1.0, 1.0),
                self.range(-1.0, 1.0),
                self.range(-1.0, 1.0),
            ];
            if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < 1.0 {
                return [c[0] + r * d[0], c[1] + r * d[1], c[2] + r * d[2]];
            }
        }
    }
}

/// Morton key of a normalized point at order n.
pub(crate) fn key(p: [f64; 3], n: u32) -> u32 {
    morton(cell(p[0], n), cell(p[1], n), cell(p[2], n)) as u32
}

/// Wrap a coordinate into [0, 1).
pub(crate) fn wrap(p: [f64; 3]) -> [f64; 3] {
    p.map(|v| v.rem_euclid(1.0))
}

pub(crate) fn in_domain(p: [f64; 3]) -> bool {
    p.iter().all(|&v| (0.0..1.0).contains(&v))
}

/// `count` points uniform in the cube of half-width `half` around `centre`,
/// clipped into the domain.
pub(crate) fn blob(rng: &mut Rng, centre: [f64; 3], half: f64, count: usize) -> Vec<[f64; 3]> {
    (0..count)
        .map(|_| {
            let mut p = [0.0; 3];
            for ax in 0..3 {
                p[ax] = (centre[ax] + rng.range(-half, half)).clamp(0.0, 1.0 - 1e-12);
            }
            p
        })
        .collect()
}
