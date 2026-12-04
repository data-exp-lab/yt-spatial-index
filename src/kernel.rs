use rayon::prelude::*;

use roaring::RoaringBitmap;

use crate::morton::{cell, insert_intervals, morton};

pub(crate) const WRAP: &[f64] = &[-1.0, 0.0, 1.0];
pub(crate) const NOWRAP: &[f64] = &[0.0];
const LEFTWRAP: &[f64] = &[0.0, 1.0];
const RIGHTWRAP: &[f64] = &[0.0, -1.0];

/// Aligned-block cover of one kernel cube [p-r, p+r] (periodic): pushes the Morton codes of the
/// covering cells at level l into `codes[l]`. Level: the cube is at most one cell wide at level
/// l0, then go `extra` levels finer, capped at `gmax`.
/// This largely follows the convention and method used in yt, where we apply shifts individually
/// to the three spatial axes.  Previously it used NAN as a guard but now properly shifts.
pub(crate) fn kernel_cells(
    p: [f64; 3],
    r: [f64; 3],
    n: u32,
    gmax: u32,
    extra: u32,
    codes: &mut [Vec<u32>],
    periodic: [bool; 3],
) {
    let w = 2.0 * r.into_iter().fold(0.0, f64::max).max(1e-300);
    let l0 = (-w.log2()).floor() as i64 + extra as i64;
    let l = l0.clamp(0, gmax.min(n) as i64) as u32;
    let out = &mut codes[l as usize];
    let nc = 1u64 << l;
    let top = 1.0 - f64::EPSILON;
    let mut shifts: [&[f64]; 3] = [NOWRAP; 3];
    for ax in 0..3 {
        if !periodic[ax] {
            continue;
        }
        if p[ax] - r[ax] < 0.0 {
            shifts[ax] = LEFTWRAP;
        } else if p[ax] + r[ax] >= 1.0 {
            shifts[ax] = RIGHTWRAP;
        }
    }
    for sx in shifts[0] {
        for sy in shifts[1] {
            for sz in shifts[2] {
                let q = [p[0] + sx, p[1] + sy, p[2] + sz];
                let mut a = [0u64; 3];
                let mut b = [0u64; 3];
                let mut ok = true;
                for ax in 0..3 {
                    let lo = q[ax] - r[ax];
                    let hi = q[ax] + r[ax];
                    if hi < 0.0 || lo >= 1.0 {
                        ok = false;
                        break;
                    }
                    a[ax] = cell(lo.clamp(0.0, top), l).min(nc - 1);
                    b[ax] = cell(hi.clamp(0.0, top), l).min(nc - 1);
                }
                if !ok {
                    continue;
                }
                for x in a[0]..=b[0] {
                    for y in a[1]..=b[1] {
                        for z in a[2]..=b[2] {
                            out.push(morton(x, y, z) as u32);
                        }
                    }
                }
            }
        }
    }
}

/// Kernel cover of many particles as one bitmap at order n. Cells are
/// collected per level in batches, deduplicated into one bitmap per level
/// (memory ~ distinct cells, not particles x cells), merged in parallel, then
/// expanded to key ranges once, skipping cells inside a coarser cell.
pub(crate) fn kernel_bitmap(
    pts: &[[f64; 3]],
    h: &[[f64; 3]],
    n: u32,
    gmax: u32,
    extra: u32,
    periodic: [bool; 3],
) -> RoaringBitmap {
    let nl = gmax.min(n) as usize + 1;
    let empty = || vec![RoaringBitmap::new(); nl];
    let levels: Vec<RoaringBitmap> = pts
        .par_chunks(1 << 14)
        .zip(h.par_chunks(1 << 14))
        .map(|(pc, hc)| {
            let mut codes: Vec<Vec<u32>> = vec![Vec::new(); nl];
            for (p, r) in pc.iter().zip(hc) {
                kernel_cells(*p, *r, n, gmax, extra, &mut codes, periodic);
            }
            codes
                .into_iter()
                .map(|mut v| {
                    v.sort_unstable();
                    v.dedup();
                    RoaringBitmap::from_sorted_iter(v).unwrap()
                })
                .collect::<Vec<_>>()
        })
        .reduce(empty, |mut a, b| {
            for (x, y) in a.iter_mut().zip(b) {
                *x |= y;
            }
            a
        });
    let mut iv: Vec<(u64, u64)> = Vec::new();
    for (l, bm) in levels.iter().enumerate() {
        let sh = 3 * (n as usize - l);
        for c in bm.iter() {
            let mut a = c;
            let covered = (0..l).rev().any(|k| {
                a >>= 3;
                levels[k].contains(a)
            });
            if !covered {
                iv.push(((c as u64) << sh, ((c as u64) + 1) << sh));
            }
        }
    }
    let mut out = RoaringBitmap::new();
    insert_intervals(&mut out, iv);
    out.optimize();
    out
}
