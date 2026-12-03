use pyo3::{exceptions::PyValueError, PyResult};

pub(crate) fn take<'a>(rest: &mut &'a [u8], n: usize) -> PyResult<&'a [u8]> {
    // Split off bytes from the front of a buffer, error if it's too short, and manage it mutably so
    // we can read stuff one bit at a time.
    // This gets used in our serialization.  The way I understand the lifetimes:
    //   'a is the lifetime of the underlying bytes
    let (head, tail) = rest
        .split_at_checked(n)
        .ok_or_else(|| PyValueError::new_err("truncated index"))?;
    *rest = tail;
    Ok(head)
}

pub(crate) fn take_u32_le(rest: &mut &[u8]) -> PyResult<u32> {
    Ok(u32::from_le_bytes(take(rest, 4)?.try_into().unwrap()))
}

pub(crate) fn take_u64_le(rest: &mut &[u8]) -> PyResult<u64> {
    Ok(u64::from_le_bytes(take(rest, 8)?.try_into().unwrap()))
}

pub(crate) fn take_f64_le(rest: &mut &[u8]) -> PyResult<f64> {
    Ok(f64::from_le_bytes(take(rest, 8)?.try_into().unwrap()))
}
