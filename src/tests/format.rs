use crate::error::Error;
use crate::format::{
    check_header, header, take, take_f64_le, take_str_u64, take_str_u8, take_u32_le, take_u64_le,
    FileKind, FORMAT_VERSION,
};

#[test]
fn take_splits_and_advances() {
    let data = [1u8, 2, 3, 4, 5];
    let mut rest = &data[..];
    assert_eq!(take(&mut rest, 2).unwrap(), &[1, 2]);
    assert_eq!(rest, &[3, 4, 5]);
    assert_eq!(take(&mut rest, 3).unwrap(), &[3, 4, 5]);
    assert!(rest.is_empty());
}

#[test]
fn take_zero_bytes_is_empty() {
    let data = [9u8];
    let mut rest = &data[..];
    assert!(take(&mut rest, 0).unwrap().is_empty());
    assert_eq!(rest, &[9]);
}

#[test]
fn take_too_much_is_truncated_and_leaves_cursor() {
    let data = [1u8, 2, 3];
    let mut rest = &data[..];
    assert!(matches!(take(&mut rest, 4), Err(Error::Truncated)));
    assert_eq!(rest, &[1, 2, 3]);
}

/// The returned slice borrows the data, not the cursor, so it outlives it.
#[test]
fn take_result_outlives_cursor() {
    let data = [7u8, 8, 9];
    let head;
    {
        let mut rest = &data[..];
        head = take(&mut rest, 2).unwrap();
    }
    assert_eq!(head, &[7, 8]);
}

#[test]
fn take_numbers_are_little_endian() {
    let mut buf = Vec::new();
    buf.extend_from_slice(&0x0102_0304u32.to_le_bytes());
    buf.extend_from_slice(&0x0102_0304_0506_0708u64.to_le_bytes());
    buf.extend_from_slice(&(-2.5f64).to_le_bytes());
    assert_eq!(&buf[..4], &[4, 3, 2, 1]);
    let mut rest = &buf[..];
    assert_eq!(take_u32_le(&mut rest).unwrap(), 0x0102_0304);
    assert_eq!(take_u64_le(&mut rest).unwrap(), 0x0102_0304_0506_0708);
    assert_eq!(take_f64_le(&mut rest).unwrap(), -2.5);
    assert!(rest.is_empty());
}

#[test]
fn take_numbers_on_short_input_are_truncated() {
    let data = [0u8; 7];
    assert!(matches!(
        take_u32_le(&mut &data[..3]),
        Err(Error::Truncated)
    ));
    assert!(matches!(take_u64_le(&mut &data[..]), Err(Error::Truncated)));
    assert!(matches!(take_f64_le(&mut &data[..]), Err(Error::Truncated)));
}

#[test]
fn take_str_reads_length_prefixed_utf8() {
    let data = [3, b'g', b'a', b's', 9];
    let mut rest = &data[..];
    assert_eq!(take_str_u8(&mut rest).unwrap(), "gas");
    assert_eq!(rest, &[9]);
}

#[test]
fn take_str_empty_and_non_ascii() {
    let mut rest = &[0u8][..];
    assert_eq!(take_str_u8(&mut rest).unwrap(), "");
    assert!(rest.is_empty());
    let name = "gaz_é";
    let mut data = vec![name.len() as u8];
    data.extend_from_slice(name.as_bytes());
    assert_eq!(take_str_u8(&mut &data[..]).unwrap(), name);
}

#[test]
fn take_str_truncated() {
    assert!(matches!(take_str_u8(&mut &[][..]), Err(Error::Truncated)));
    assert!(matches!(
        take_str_u8(&mut &[5, b'a'][..]),
        Err(Error::Truncated)
    ));
}

#[test]
fn take_str_rejects_invalid_utf8() {
    assert!(matches!(
        take_str_u8(&mut &[1, 0xFF][..]),
        Err(Error::BadName(_))
    ));
}

/// The dataset hash's length is 8 bytes, little-endian, on every platform.
#[test]
fn take_str_u64_reads_an_eight_byte_length() {
    let mut data = 3u64.to_le_bytes().to_vec();
    data.extend_from_slice(b"abcrest");
    let mut rest = &data[..];
    assert_eq!(take_str_u64(&mut rest).unwrap(), "abc");
    assert_eq!(rest, b"rest");
}

#[test]
fn take_str_u64_holds_more_than_255_bytes() {
    let long = "h".repeat(1000);
    let mut data = (long.len() as u64).to_le_bytes().to_vec();
    data.extend_from_slice(long.as_bytes());
    assert_eq!(take_str_u64(&mut &data[..]).unwrap(), long);
}

#[test]
fn take_str_u64_truncated_and_bad_utf8() {
    // length field itself cut short
    assert!(matches!(
        take_str_u64(&mut &[1, 0, 0, 0][..]),
        Err(Error::Truncated)
    ));
    // fewer bytes than the length says
    assert!(matches!(
        take_str_u64(&mut &[5, 0, 0, 0, 0, 0, 0, 0, b'a'][..]),
        Err(Error::Truncated)
    ));
    // a huge length from a corrupt file is Truncated, not an allocation
    assert!(matches!(
        take_str_u64(&mut &[0xFF; 9][..]),
        Err(Error::Truncated)
    ));
    assert!(matches!(
        take_str_u64(&mut &[1, 0, 0, 0, 0, 0, 0, 0, 0xFF][..]),
        Err(Error::BadName(_))
    ));
}

// ---------------------------------------------------------------- header

/// The literal bytes, so a change to the tag, the version or the kind codes
/// can't slip through by changing `header` and the tests together.
#[test]
fn header_is_tag_version_kind() {
    assert_eq!(FORMAT_VERSION, 1);
    assert_eq!(&header(FileKind::Final), b"YTSI\x01\x00\x00\x00");
    assert_eq!(&header(FileKind::Partial), b"YTSI\x01\x00\x01\x00");
}

#[test]
fn check_header_returns_the_rest() {
    let mut b = header(FileKind::Final).to_vec();
    b.extend_from_slice(b"rest");
    assert_eq!(check_header(&b, FileKind::Final).unwrap(), b"rest");
    assert_eq!(
        check_header(&header(FileKind::Partial), FileKind::Partial).unwrap(),
        b""
    );
}

#[test]
fn check_header_errors_and_messages() {
    let mut v2 = header(FileKind::Final);
    v2[4] = 2;
    let e = check_header(&v2, FileKind::Final).unwrap_err();
    assert!(
        matches!(
            e,
            Error::BadVersion {
                found: 2,
                supported: 1
            }
        ),
        "{e}"
    );
    assert_eq!(
        e.to_string(),
        "unsupported format version 2 (this build reads version 1)"
    );

    let e = check_header(&header(FileKind::Partial), FileKind::Final).unwrap_err();
    assert!(
        matches!(
            e,
            Error::WrongFileKind {
                found: 1,
                expected: 0
            }
        ),
        "{e}"
    );
    assert_eq!(e.to_string(), "expected a final index, got a partial one");

    // version is checked before kind: a future partial file is BadVersion
    let mut p2 = header(FileKind::Partial);
    p2[4] = 2;
    assert!(matches!(
        check_header(&p2, FileKind::Final).unwrap_err(),
        Error::BadVersion { .. }
    ));

    for bad in [
        &b""[..],
        b"YTSI",
        b"YTSI\x01\x00\x00",
        b"XTSI\x01\x00\x00\x00",
        b"YTSI\x01\x00\x00\x07",
    ] {
        match check_header(bad, FileKind::Final).unwrap_err() {
            Error::BadMagic { received, expected } => {
                let n = bad.len().min(8);
                assert_eq!(&received[..n], &bad[..n], "{bad:?}");
                assert!(received[n..].iter().all(|&x| x == 0), "{bad:?}");
                assert_eq!(expected, header(FileKind::Final));
            }
            e => panic!("{bad:?}: expected BadMagic, got {e}"),
        }
    }
}
