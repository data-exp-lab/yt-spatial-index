use crate::kernel::{NOWRAP, WRAP};
use crate::morton::{insert_intervals, morton};
use rayon::prelude::*;
use roaring::RoaringBitmap;

pub(crate) enum Sel {
    Sphere {
        c: [f64; 3],
        r: [f64; 3],
        periodic: [bool; 3],
    },
    Box {
        lo: [f64; 3],
        hi: [f64; 3],
        periodic: [bool; 3],
    },
}

impl Sel {
    pub(crate) fn new_box(lo: [f64; 3], hi: [f64; 3], periodic: [bool; 3]) -> Self {
        let (mut lo, mut hi) = (lo, hi);
        for ax in 0..3 {
            if periodic[ax] {
                // the input values are always pre-normalized, so 1.0 for domain
                // width is right
                let d = lo[ax].rem_euclid(1.0) - lo[ax];
                lo[ax] += d;
                hi[ax] += d;
            }
        }

        Sel::Box { lo, hi, periodic }
    }

    /// (inside, outside) for node box [lo, hi].
    pub(crate) fn classify(&self, lo: [f64; 3], hi: [f64; 3]) -> (bool, bool) {
        match self {
            Sel::Sphere { c, r, periodic } => {
                let mut inside = false;
                let mut outside = true;
                let sh: [&[f64]; 3] = periodic.map(|p| if p { WRAP } else { NOWRAP });
                for &sx in sh[0] {
                    for &sy in sh[1] {
                        for &sz in sh[2] {
                            let cc = [c[0] + sx, c[1] + sy, c[2] + sz];
                            let (mut near, mut far) = (0.0, 0.0);
                            for ax in 0..3 {
                                let d = (cc[ax].clamp(lo[ax], hi[ax]) - cc[ax]) / r[ax];
                                near += d * d;
                                let f =
                                    ((lo[ax] - cc[ax]).abs().max((hi[ax] - cc[ax]).abs())) / r[ax];
                                far += f * f;
                            }
                            if near <= 1.0 {
                                outside = false;
                            }
                            if far <= 1.0 {
                                inside = true;
                            }
                        }
                    }
                }
                (inside, outside)
            }
            Sel::Box {
                lo: my_lo, // this is the field `lo` on our selector to check against
                hi: my_hi, // this is the field `hi` on our selector to check against
                periodic,
            } => {
                let mut inside = true;
                let mut outside = false;
                // in yt, returning 0 means outside = true.  returning 1 means
                // inside = true.  returning 2 means partial = true.
                let hishift = [0, 1, 2].map(|ax| {
                    if periodic[ax] {
                        my_hi[ax] - 1.0
                    } else {
                        f64::NEG_INFINITY
                    }
                });
                for ax in 0..3 {
                    if (hi[ax] <= my_lo[ax] && lo[ax] >= hishift[ax]) || (lo[ax] >= my_hi[ax]) {
                        outside = true;
                    }
                    if lo[ax] < hishift[ax] {
                        if hi[ax] > hishift[ax] {
                            inside = false;
                        }
                    } else if lo[ax] < my_lo[ax] || hi[ax] > my_hi[ax] {
                        inside = false;
                    }
                }
                (inside, outside)
            }
        }
    }
}

/// Implicit-octree descent: inside nodes emit their key range; partial nodes
/// recurse until level n or until the next frontier would exceed `budget`
/// nodes, then are emitted whole (conservative).
pub(crate) fn selector_bitmap<C>(classify: C, n: u32, budget: usize) -> RoaringBitmap
where
    C: Fn([f64; 3], [f64; 3]) -> (bool, bool) + Sync,
{
    let mut iv: Vec<(u64, u64)> = Vec::new();
    let mut nodes: Vec<[u64; 3]> = vec![[0, 0, 0]];
    let mut l = 0u32;
    loop {
        let s = 1.0 / (1u64 << l) as f64;
        let cls: Vec<(bool, bool)> = nodes
            .par_iter()
            .map(|ijk| {
                let lo = [ijk[0] as f64 * s, ijk[1] as f64 * s, ijk[2] as f64 * s];
                classify(lo, [lo[0] + s, lo[1] + s, lo[2] + s])
            })
            .collect();
        let npartial = cls.iter().filter(|(i, o)| !i && !o).count();
        let stop = l >= n || npartial * 8 > budget;
        let sh = 3 * (n - l);
        let mut next = Vec::with_capacity(if stop { 0 } else { npartial * 8 });
        for (ijk, &(inside, outside)) in nodes.iter().zip(&cls) {
            let partial = !inside && !outside;
            if inside || (partial && stop) {
                let m = morton(ijk[0], ijk[1], ijk[2]);
                iv.push((m << sh, (m + 1) << sh));
            } else if partial {
                for c in 0..8u64 {
                    next.push([
                        2 * ijk[0] + (c >> 2),
                        2 * ijk[1] + ((c >> 1) & 1),
                        2 * ijk[2] + (c & 1),
                    ]);
                }
            }
        }
        if stop || next.is_empty() {
            break;
        }
        nodes = next;
        l += 1;
    }
    let mut b = RoaringBitmap::new();
    insert_intervals(&mut b, iv);
    b.optimize();
    b
}
