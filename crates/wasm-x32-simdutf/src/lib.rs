//! Safe Rust + C ABI bridge over vendored `simdutf` (v9.5.1) optimized for Linux x32 (ILP32)
//! and x86_64 LP64.
//!
//! Includes a branchless SWAR ASCII fast path for short strings (< 32 bytes) to avoid FFI
//! overhead on short Wasm export/import names, plus a `SimdUtfHelperTable` of raw C-ABI
//! function pointers for direct `call rel32` invocation from JIT-compiled Wasm code.

use std::ffi::{c_char, c_void, CStr};

#[cfg(all(target_arch = "x86_64", target_pointer_width = "32"))]
const _: () = assert!(
    core::mem::size_of::<usize>() == 4,
    "Linux x32 requires 4-byte usize"
);

/// Result returned by `simdutf` error-reporting C ABI functions.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UtfResult {
    /// `0` means success (`simdutf::SUCCESS`); non-zero is `simdutf::error_code`.
    pub error_code: u32,
    /// On success: number of output code units/bytes written.
    /// On error: input offset where the first error occurred.
    pub count: usize,
}

impl UtfResult {
    #[inline]
    pub fn is_ok(self) -> bool {
        self.error_code == 0
    }
}

extern "C" {
    pub fn x32_simdutf_active_impl() -> *const c_void;
    pub fn x32_simdutf_active_impl_name() -> *const c_char;
    pub fn x32_simdutf_validate_utf8(buf: *const c_char, len: usize) -> bool;
    pub fn x32_simdutf_validate_utf8_with_errors(buf: *const c_char, len: usize) -> UtfResult;
    pub fn x32_simdutf_utf16_len_from_utf8(buf: *const c_char, len: usize) -> usize;
    pub fn x32_simdutf_utf8_len_from_utf16le(buf: *const u16, len: usize) -> usize;
    pub fn x32_simdutf_utf8_to_utf16le(src: *const c_char, len: usize, dst: *mut u16) -> UtfResult;
    pub fn x32_simdutf_utf16le_to_utf8(src: *const u16, len: usize, dst: *mut c_char) -> UtfResult;
    pub fn x32_simdutf_utf8_len_from_latin1(src: *const c_char, len: usize) -> usize;
    pub fn x32_simdutf_latin1_to_utf8(src: *const c_char, len: usize, dst: *mut c_char) -> usize;
    pub fn x32_simdutf_latin1_len_from_utf8(src: *const c_char, len: usize) -> usize;
    pub fn x32_simdutf_utf8_to_latin1(src: *const c_char, len: usize, dst: *mut c_char) -> UtfResult;
    pub fn x32_simdutf_base64_len_from_binary(len: usize) -> usize;
    pub fn x32_simdutf_binary_to_base64(src: *const c_char, len: usize, dst: *mut c_char) -> usize;
    pub fn x32_simdutf_maximal_binary_len_from_base64(src: *const c_char, len: usize) -> usize;
    pub fn x32_simdutf_base64_to_binary(src: *const c_char, len: usize, dst: *mut c_char) -> UtfResult;
}

/// Raw function pointer table registered in `VMContext.simdutf_table_ptr` for direct JIT calls.
/// On Linux x32, every field is a 4-byte `usize` pointer.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SimdUtfHelperTable {
    pub active_impl: usize,
    pub validate_utf8: usize,
    pub validate_utf8_with_errors: usize,
    pub utf16_len_from_utf8: usize,
    pub utf8_to_utf16le: usize,
    pub utf16le_to_utf8: usize,
    pub latin1_to_utf8: usize,
    pub utf8_to_latin1: usize,
    pub binary_to_base64: usize,
    pub base64_to_binary: usize,
}

impl SimdUtfHelperTable {
    pub fn resolve() -> Self {
        Self {
            active_impl: unsafe { x32_simdutf_active_impl() as usize },
            validate_utf8: x32_simdutf_validate_utf8 as *const () as usize,
            validate_utf8_with_errors: x32_simdutf_validate_utf8_with_errors as *const () as usize,
            utf16_len_from_utf8: x32_simdutf_utf16_len_from_utf8 as *const () as usize,
            utf8_to_utf16le: x32_simdutf_utf8_to_utf16le as *const () as usize,
            utf16le_to_utf8: x32_simdutf_utf16le_to_utf8 as *const () as usize,
            latin1_to_utf8: x32_simdutf_latin1_to_utf8 as *const () as usize,
            utf8_to_latin1: x32_simdutf_utf8_to_latin1 as *const () as usize,
            binary_to_base64: x32_simdutf_binary_to_base64 as *const () as usize,
            base64_to_binary: x32_simdutf_base64_to_binary as *const () as usize,
        }
    }
}

/// Returns the name of the active runtime-dispatched `simdutf` kernel
/// (e.g. `"westmere"`, `"haswell"`, `"icelake"`).
pub fn active_implementation_name() -> &'static str {
    unsafe {
        let ptr = x32_simdutf_active_impl_name();
        if ptr.is_null() {
            "unknown"
        } else {
            CStr::from_ptr(ptr).to_str().unwrap_or("unknown")
        }
    }
}

/// Branchless SWAR ASCII check for short slices (< 32 bytes).
#[inline]
fn is_ascii_swar(bytes: &[u8]) -> bool {
    const HIGH_BITS: u64 = 0x8080_8080_8080_8080;
    let mut chunks = bytes.chunks_exact(8);
    for c in &mut chunks {
        let w = u64::from_ne_bytes(c.try_into().unwrap());
        if (w & HIGH_BITS) != 0 {
            return false;
        }
    }
    let mut acc = 0u8;
    for &b in chunks.remainder() {
        acc |= b;
    }
    (acc & 0x80) == 0
}

/// Validate UTF-8 bytes with a branchless SWAR ASCII fast path for slices < 32 bytes
/// and `simdutf` SIMD validation for longer or non-ASCII slices.
#[inline]
pub fn validate_utf8(bytes: &[u8]) -> bool {
    if bytes.len() < 32 && is_ascii_swar(bytes) {
        return true;
    }
    unsafe { x32_simdutf_validate_utf8(bytes.as_ptr() as *const c_char, bytes.len()) }
}

/// Validate UTF-8 and return either success or the exact error code and byte offset.
#[inline]
pub fn validate_utf8_with_errors(bytes: &[u8]) -> UtfResult {
    if bytes.len() < 32 && is_ascii_swar(bytes) {
        return UtfResult {
            error_code: 0,
            count: bytes.len(),
        };
    }
    unsafe { x32_simdutf_validate_utf8_with_errors(bytes.as_ptr() as *const c_char, bytes.len()) }
}

/// Compute exact UTF-16 code-unit length for a valid UTF-8 byte slice.
#[inline]
pub fn utf16_len_from_utf8(src: &[u8]) -> usize {
    unsafe { x32_simdutf_utf16_len_from_utf8(src.as_ptr() as *const c_char, src.len()) }
}

/// Compute exact UTF-8 byte length for a valid UTF-16LE code-unit slice.
#[inline]
pub fn utf8_len_from_utf16le(src: &[u16]) -> usize {
    unsafe { x32_simdutf_utf8_len_from_utf16le(src.as_ptr(), src.len()) }
}

/// Convert UTF-8 bytes into UTF-16LE code units, returning `Ok(units_written)` or `Err(UtfResult)`.
pub fn utf8_to_utf16le(src: &[u8]) -> Result<Vec<u16>, UtfResult> {
    let cap = utf16_len_from_utf8(src);
    let mut out = vec![0u16; cap];
    let res = unsafe {
        x32_simdutf_utf8_to_utf16le(src.as_ptr() as *const c_char, src.len(), out.as_mut_ptr())
    };
    if res.is_ok() {
        out.truncate(res.count);
        Ok(out)
    } else {
        Err(res)
    }
}

/// Convert UTF-8 into a caller-supplied UTF-16LE buffer (must have capacity >= `utf16_len_from_utf8(src)`).
pub fn utf8_to_utf16le_into(src: &[u8], dst: &mut [u16]) -> Result<usize, UtfResult> {
    let needed = utf16_len_from_utf8(src);
    if dst.len() < needed {
        return Err(UtfResult {
            error_code: 9, // OUTPUT_BUFFER_TOO_SMALL
            count: needed,
        });
    }
    let res = unsafe {
        x32_simdutf_utf8_to_utf16le(src.as_ptr() as *const c_char, src.len(), dst.as_mut_ptr())
    };
    if res.is_ok() {
        Ok(res.count)
    } else {
        Err(res)
    }
}

/// Convert UTF-16LE code units into UTF-8 bytes.
pub fn utf16le_to_utf8(src: &[u16]) -> Result<Vec<u8>, UtfResult> {
    let cap = utf8_len_from_utf16le(src);
    let mut out = vec![0u8; cap];
    let res = unsafe {
        x32_simdutf_utf16le_to_utf8(src.as_ptr(), src.len(), out.as_mut_ptr() as *mut c_char)
    };
    if res.is_ok() {
        out.truncate(res.count);
        Ok(out)
    } else {
        Err(res)
    }
}

/// Convert Latin-1 bytes into UTF-8 bytes.
pub fn latin1_to_utf8(src: &[u8]) -> Vec<u8> {
    let cap = unsafe { x32_simdutf_utf8_len_from_latin1(src.as_ptr() as *const c_char, src.len()) };
    let mut out = vec![0u8; cap];
    let written = unsafe {
        x32_simdutf_latin1_to_utf8(
            src.as_ptr() as *const c_char,
            src.len(),
            out.as_mut_ptr() as *mut c_char,
        )
    };
    out.truncate(written);
    out
}

/// Convert UTF-8 bytes into Latin-1 bytes (fails if any codepoint > U+00FF).
pub fn utf8_to_latin1(src: &[u8]) -> Result<Vec<u8>, UtfResult> {
    let cap = unsafe { x32_simdutf_latin1_len_from_utf8(src.as_ptr() as *const c_char, src.len()) };
    let mut out = vec![0u8; cap];
    let res = unsafe {
        x32_simdutf_utf8_to_latin1(
            src.as_ptr() as *const c_char,
            src.len(),
            out.as_mut_ptr() as *mut c_char,
        )
    };
    if res.is_ok() {
        out.truncate(res.count);
        Ok(out)
    } else {
        Err(res)
    }
}

/// Encode binary bytes as standard Base64.
pub fn base64_encode(src: &[u8]) -> String {
    let cap = unsafe { x32_simdutf_base64_len_from_binary(src.len()) };
    let mut out = vec![0u8; cap];
    let written = unsafe {
        x32_simdutf_binary_to_base64(
            src.as_ptr() as *const c_char,
            src.len(),
            out.as_mut_ptr() as *mut c_char,
        )
    };
    out.truncate(written);
    unsafe { String::from_utf8_unchecked(out) }
}

/// Decode standard Base64 bytes into binary.
pub fn base64_decode(src: &[u8]) -> Result<Vec<u8>, UtfResult> {
    let cap = unsafe {
        x32_simdutf_maximal_binary_len_from_base64(src.as_ptr() as *const c_char, src.len())
    };
    let mut out = vec![0u8; cap];
    let res = unsafe {
        x32_simdutf_base64_to_binary(
            src.as_ptr() as *const c_char,
            src.len(),
            out.as_mut_ptr() as *mut c_char,
        )
    };
    if res.is_ok() {
        out.truncate(res.count);
        Ok(out)
    } else {
        Err(res)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_impl_is_detected() {
        let name = active_implementation_name();
        assert!(!name.is_empty() && name != "unknown", "impl={}", name);
        let tbl = SimdUtfHelperTable::resolve();
        assert_ne!(tbl.active_impl, 0);
        assert_ne!(tbl.validate_utf8, 0);
    }

    #[test]
    fn utf8_differential_against_std() {
        let cases: &[&[u8]] = &[
            b"",
            b"a",
            b"memory",
            b"hello_world_short_ascii_31bytes",
            b"hello_world_32bytes_exactly_here",
            "Hello 世界 🌍 café naïve".as_bytes(),
            // Overlong encodings
            &[0xC0, 0xAF],
            &[0xE0, 0x80, 0xAF],
            // UTF-16 surrogates (U+D800..U+DFFF)
            &[0xED, 0xA0, 0x80],
            &[0xED, 0xBF, 0xBF],
            // Out of range (> U+10FFFF)
            &[0xF4, 0x90, 0x80, 0x80],
            // Truncated multi-byte sequences
            &[0xC2],
            &[0xE2, 0x82],
            &[0xF0, 0x9F, 0x98],
            // Stray continuation byte
            &[0x80],
        ];
        for c in cases {
            let expected = core::str::from_utf8(c).is_ok();
            assert_eq!(validate_utf8(c), expected, "mismatch on {:?}", c);
            assert_eq!(validate_utf8_with_errors(c).is_ok(), expected);
        }

        // Large 1 MiB buffer + injected bad byte at end
        let mut big = "The quick brown fox jumps over 🦊 こんにちは! ".repeat(20_000).into_bytes();
        assert!(validate_utf8(&big));
        let bad_pos = big.len();
        big.push(0xFF);
        assert!(!validate_utf8(&big));
        let err = validate_utf8_with_errors(&big);
        assert!(!err.is_ok());
        assert_eq!(err.count, bad_pos);
    }

    #[test]
    fn utf16le_latin1_base64_roundtrips() {
        let text = "Cork x32 Wasm JIT 🚀 日本語 naïve café";
        let u16s = utf8_to_utf16le(text.as_bytes()).unwrap();
        let expected_u16: Vec<u16> = text.encode_utf16().collect();
        assert_eq!(u16s, expected_u16);
        let back = utf16le_to_utf8(&u16s).unwrap();
        assert_eq!(back, text.as_bytes());

        let latin1: Vec<u8> = (0u8..=255u8).collect();
        let u8s = latin1_to_utf8(&latin1);
        let back_l1 = utf8_to_latin1(&u8s).unwrap();
        assert_eq!(back_l1, latin1);

        let payload: Vec<u8> = (0..1024).map(|i| (i * 31) as u8).collect();
        let b64 = base64_encode(&payload);
        let decoded = base64_decode(b64.as_bytes()).unwrap();
        assert_eq!(decoded, payload);
    }
}
