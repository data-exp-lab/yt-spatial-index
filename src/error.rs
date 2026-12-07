#[derive(Debug)]
pub(crate) enum Error {
    BadOrder(u32),
    Truncated,
    TrailingBytes {
        got: usize,
    },
    DuplicateUnit {
        chunk: u32,
        ptype: String,
    },
    BadMagic {
        received: [u8; 8],
        expected: [u8; 8],
    },
    ParameterMismatch {
        order_expected: u32,
        order_got: u32,
        kernel_expected: u32,
        kernel_got: u32,
        extra_expected: u32,
        extra_got: u32,
        left_expected: [f64; 3],
        right_expected: [f64; 3],
        left_got: [f64; 3],
        right_got: [f64; 3],
        periodic_expected: [bool; 3],
        periodic_got: [bool; 3],
    },
    BadFlags(u32),
    BadKind(u8),
    ChunkCountMismatch {
        expected: usize,
        got: usize,
    },
    Roaring(String),
    HsmlLength {
        hsml: usize,
        pts: usize,
    },
    BadName(String),
    BadEdges {
        axis: usize,
    },
    NameTooLong(String),
    BadRange {
        lo: u64,
        hi: u64,
    },
    StaleIndex {
        hash: String,
        expected: String,
    },
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadOrder(o) => write!(f, "bad order {o} (must be <= 10)"),
            Self::Truncated => write!(f, "truncated index"),
            Self::TrailingBytes { got } => write!(
                f,
                "trailing bytes: {} bytes left over after last record",
                got
            ),
            Self::DuplicateUnit { chunk, ptype } => {
                write!(f, "duplicate unit: chunk {}, ptype {}", chunk, ptype)
            }
            Self::BadMagic { received, expected } => write!(
                f,
                "bad magic: received {:?}, expected {:?}",
                String::from_utf8_lossy(&received[..]),
                String::from_utf8_lossy(&expected[..])
            ),
            Self::BadFlags(flg) => write!(f, "bad flags {:#x}", flg),
            Self::BadKind(k) => write!(f, "bad kind {}", k),
            Self::BadRange { lo, hi } => write!(f, "bad range {lo}..{hi}"),
            Self::Roaring(s) => write!(f, "roaring error: {}", s),
            Self::HsmlLength { hsml, pts } => {
                write!(f, "hsml length {hsml} does not match points length {pts}")
            }
            Self::BadName(s) => write!(f, "bad name (not valid UTF-8): {}", s),
            Self::NameTooLong(s) => write!(
                f,
                "name too long (max 255 bytes): {} bytes ('{}...')",
                s.len(),
                s.chars().take(20).collect::<String>()
            ),
            Self::BadEdges { axis } => write!(f, "bad edges for axis {axis}"),
            Self::ParameterMismatch {
                order_expected,
                order_got,
                kernel_expected,
                kernel_got,
                extra_expected,
                extra_got,
                left_expected,
                right_expected,
                left_got,
                right_got,
                periodic_expected,
                periodic_got,
            } => write!(
                f,
                "parameter mismatch: order {} vs {}, kernel {} vs {}, extra {} vs {}, left {:?} vs {:?}, right {:?} vs {:?}, periodic {:?} vs {:?}",
                order_expected, order_got, kernel_expected, kernel_got, extra_expected, extra_got, left_expected, left_got, right_expected, right_got, periodic_expected, periodic_got
            ),
            Self::StaleIndex { hash, expected } => write!(
                f,
                "stale index: hash {} does not match expected {}",
                hash, expected
            ),
            Self::ChunkCountMismatch { expected, got } => write!(
                f,
                "chunk count mismatch: expected {} chunks, got {}",
                expected, got
            ),
        }
    }
}

impl std::error::Error for Error {}
