use crate::error::Error;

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

pub(crate) fn take_str_usize<'a>(rest: &mut &'a [u8]) -> Result<&'a str, Error> {
    let n = take_u64_le(rest)? as usize;
    let bytes = take(rest, n)?;
    std::str::from_utf8(bytes)
        .map_err(|_| Error::BadName(String::from_utf8_lossy(bytes).into_owned()))
}
