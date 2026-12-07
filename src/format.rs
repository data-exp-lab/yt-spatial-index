use crate::error::Error;

// ---------------------------------------------------------------- header
//
// Every serialized index starts with the same 8 bytes:
//
//   TAG "YTSI" (4) | FORMAT_VERSION u16 LE (2) | FileKind u8 (1) | reserved u8 = 0 (1)
//
// Bump FORMAT_VERSION whenever the bytes after the header change, for both
// kinds, and regenerate the golden files (`cargo bless`, see
// src/tests/golden.rs). The version is independent of the package version.

pub(crate) const TAG: &[u8; 4] = b"YTSI";
pub(crate) const FORMAT_VERSION: u16 = 1;
pub(crate) const HEADER_LEN: usize = 8;

/// What follows the header: a finalized index (`to_bytes`, with the dataset
/// hash and chunk count) or a building one (`to_partial_bytes`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum FileKind {
    Final = 0,
    Partial = 1,
}

impl FileKind {
    pub(crate) fn name(kind: u8) -> &'static str {
        match kind {
            0 => "final",
            1 => "partial",
            _ => "unknown",
        }
    }
}

/// The 8 header bytes for `kind` at the current FORMAT_VERSION.
pub(crate) const fn header(kind: FileKind) -> [u8; HEADER_LEN] {
    let v = FORMAT_VERSION.to_le_bytes();
    [TAG[0], TAG[1], TAG[2], TAG[3], v[0], v[1], kind as u8, 0]
}

/// Check the header and return the bytes after it.
/// - not ours (wrong tag, shorter than a header, reserved byte set):
///   `BadMagic`, with what was received (zero-padded) and the header wanted;
/// - ours, another format version: `BadVersion`;
/// - ours, this version, the other kind: `WrongFileKind`.
pub(crate) fn check_header(data: &[u8], kind: FileKind) -> Result<&[u8], Error> {
    let want = header(kind);
    let bad_magic = || {
        let mut received = [0u8; HEADER_LEN];
        let n = data.len().min(HEADER_LEN);
        received[..n].copy_from_slice(&data[..n]);
        Error::BadMagic {
            received,
            expected: want,
        }
    };
    let (head, rest) = data.split_at_checked(HEADER_LEN).ok_or_else(bad_magic)?;
    if &head[..4] != TAG || head[7] != 0 {
        return Err(bad_magic());
    }
    let found = u16::from_le_bytes([head[4], head[5]]);
    if found != FORMAT_VERSION {
        return Err(Error::BadVersion {
            found,
            supported: FORMAT_VERSION,
        });
    }
    if head[6] != kind as u8 {
        return Err(Error::WrongFileKind {
            found: head[6],
            expected: kind as u8,
        });
    }
    Ok(rest)
}

pub(crate) fn take<'a>(rest: &mut &'a [u8], n: usize) -> Result<&'a [u8], Error> {
    // Split off bytes from the front of a buffer, error if it's too short, and manage it mutably so
    // we can read stuff one bit at a time.
    // This gets used in our serialization.  The way I understand the lifetimes:
    //   'a is the lifetime of the underlying bytes
    let (head, tail) = rest.split_at_checked(n).ok_or(Error::Truncated)?;
    *rest = tail;
    Ok(head)
}

pub(crate) fn take_u32_le(rest: &mut &[u8]) -> Result<u32, Error> {
    Ok(u32::from_le_bytes(take(rest, 4)?.try_into().unwrap()))
}

pub(crate) fn take_u64_le(rest: &mut &[u8]) -> Result<u64, Error> {
    Ok(u64::from_le_bytes(take(rest, 8)?.try_into().unwrap()))
}

pub(crate) fn take_f64_le(rest: &mut &[u8]) -> Result<f64, Error> {
    Ok(f64::from_le_bytes(take(rest, 8)?.try_into().unwrap()))
}

pub(crate) fn take_str_u8<'a>(rest: &mut &'a [u8]) -> Result<&'a str, Error> {
    let n = take(rest, 1)?[0] as usize;
    let bytes = take(rest, n)?;
    std::str::from_utf8(bytes)
        .map_err(|_| Error::BadName(String::from_utf8_lossy(bytes).into_owned()))
}

pub(crate) fn take_str_u64<'a>(rest: &mut &'a [u8]) -> Result<&'a str, Error> {
    let n = take_u64_le(rest)? as usize;
    let bytes = take(rest, n)?;
    std::str::from_utf8(bytes)
        .map_err(|_| Error::BadName(String::from_utf8_lossy(bytes).into_owned()))
}
