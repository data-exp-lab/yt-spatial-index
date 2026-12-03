use rayon::prelude::*;
use roaring::RoaringBitmap;

#[inline]
pub(crate) fn spread(v: u64) -> u64 {
    let mut v = v & 0x1F_FFFF;
    v = (v | (v << 32)) & 0x1F00000000FFFF;
    v = (v | (v << 16)) & 0x1F0000FF0000FF;
    v = (v | (v << 8)) & 0x100F00F00F00F00F;
    v = (v | (v << 4)) & 0x10C30C30C30C30C3;
    v = (v | (v << 2)) & 0x1249249249249249;
    v
}

#[inline]
pub(crate) fn morton(x: u64, y: u64, z: u64) -> u64 {
    (spread(x) << 2) | (spread(y) << 1) | spread(z)
}

#[inline]
pub(crate) fn cell(p: f64, level: u32) -> u64 {
    let n = 1u64 << level;
    let c = (p * n as f64).floor();
    if c < 0.0 {
        0
    } else if c >= n as f64 {
        n - 1
    } else {
        c as u64
    }
}

/// Merge half-open intervals and insert them into a bitmap. This takes a range (like Python's
/// range) that is [start, end). This helps for situations like having adjacent cells inserted in a
/// single call, so that we can hit the bitmap itself a minimal number of times.
pub(crate) fn insert_intervals(b: &mut RoaringBitmap, mut iv: Vec<(u64, u64)>) {
    if iv.is_empty() {
        return;
    }
    iv.par_sort_unstable();
    let (mut a, mut z) = iv[0];
    for &(lo, hi) in &iv[1..] {
        if lo <= z {
            z = z.max(hi);
        } else {
            b.insert_range(a as u32..=(z - 1) as u32);
            a = lo;
            z = hi;
        }
    }
    b.insert_range(a as u32..=(z - 1) as u32);
}
