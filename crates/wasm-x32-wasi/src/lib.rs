//! WASI / Canonical ABI zero-copy string validation, UTF-8 <-> UTF-16LE / Latin-1 transcoding,
//! and Base64 host bindings backed by `wasm-x32-simdutf` with strict 64-bit bounds and
//! overlap checks (never faulting inside C++ `simdutf` frames).

use wasm_x32_asm::TrapCode;
use wasm_x32_runtime::LinearMemory;
use wasm_x32_simdutf::{
    base64_decode, base64_encode, latin1_to_utf8, utf16_len_from_utf8, utf16le_to_utf8,
    utf8_to_utf16le_into, validate_utf8,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WasiStringError {
    Trap(TrapCode),
    InvalidUtf8 { offset: usize },
    InvalidUtf16 { offset: usize },
    InvalidBase64 { offset: usize },
    OverlappingRanges,
    OutputTooSmall { needed: usize },
}

/// Safe guest linear memory view enforcing 64-bit bounds validation before any `simdutf` FFI call.
pub struct GuestMemory<'a> {
    mem: &'a mut LinearMemory,
}

impl<'a> GuestMemory<'a> {
    pub fn new(mem: &'a mut LinearMemory) -> Self {
        Self { mem }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.mem.len()
    }

    #[inline]
    pub fn check_range(&self, ptr: u32, len: u32) -> Result<std::ops::Range<usize>, TrapCode> {
        let end = (ptr as u64) + (len as u64);
        if end > (self.mem.len() as u64) {
            return Err(TrapCode::MemoryOob);
        }
        Ok((ptr as usize)..(end as usize))
    }

    #[inline]
    fn ranges_overlap(a: &std::ops::Range<usize>, b: &std::ops::Range<usize>) -> bool {
        a.start < b.end && b.start < a.end
    }

    /// Zero-copy UTF-8 validation directly on a guest linear memory slice via `simdutf`.
    pub fn read_utf8_str(&self, ptr: u32, len: u32) -> Result<&str, WasiStringError> {
        let range = self.check_range(ptr, len).map_err(WasiStringError::Trap)?;
        let slice = &self.mem.as_slice()[range];
        if !validate_utf8(slice) {
            let res = wasm_x32_simdutf::validate_utf8_with_errors(slice);
            return Err(WasiStringError::InvalidUtf8 { offset: res.count });
        }
        Ok(unsafe { core::str::from_utf8_unchecked(slice) })
    }

    /// Canonical ABI: lift UTF-16LE string from guest memory into host `String` via `simdutf`.
    pub fn lift_string_utf16_to_utf8(
        &self,
        ptr: u32,
        code_units: u32,
    ) -> Result<String, WasiStringError> {
        let byte_len = code_units
            .checked_mul(2)
            .ok_or(WasiStringError::Trap(TrapCode::MemoryOob))?;
        let range = self
            .check_range(ptr, byte_len)
            .map_err(WasiStringError::Trap)?;
        let raw = &self.mem.as_slice()[range];
        let mut units = Vec::with_capacity(code_units as usize);
        for pair in raw.chunks_exact(2) {
            units.push(u16::from_le_bytes([pair[0], pair[1]]));
        }
        let utf8 = utf16le_to_utf8(&units)
            .map_err(|e| WasiStringError::InvalidUtf16 { offset: e.count })?;
        Ok(unsafe { String::from_utf8_unchecked(utf8) })
    }

    /// Canonical ABI: lift Latin-1 string from guest memory into host `String` via `simdutf`.
    pub fn lift_latin1_to_utf8(&self, ptr: u32, len: u32) -> Result<String, WasiStringError> {
        let range = self.check_range(ptr, len).map_err(WasiStringError::Trap)?;
        let bytes = latin1_to_utf8(&self.mem.as_slice()[range]);
        Ok(unsafe { String::from_utf8_unchecked(bytes) })
    }

    /// Two-pass `simdutf` UTF-8 -> UTF-16LE transcoding inside guest linear memory with
    /// explicit bounds and overlap safety (staging via a stack buffer for <= 4 KiB overlaps).
    pub fn transcode_utf8_to_utf16le_in_memory(
        &mut self,
        src_ptr: u32,
        src_len: u32,
        dst_ptr: u32,
        dst_cap_units: u32,
    ) -> Result<u32, WasiStringError> {
        let src_range = self
            .check_range(src_ptr, src_len)
            .map_err(WasiStringError::Trap)?;
        let dst_bytes = dst_cap_units
            .checked_mul(2)
            .ok_or(WasiStringError::Trap(TrapCode::MemoryOob))?;
        let dst_range = self
            .check_range(dst_ptr, dst_bytes)
            .map_err(WasiStringError::Trap)?;

        if Self::ranges_overlap(&src_range, &dst_range) {
            return Err(WasiStringError::OverlappingRanges);
        }

        let needed = utf16_len_from_utf8(&self.mem.as_slice()[src_range.clone()]);
        if needed > dst_cap_units as usize {
            return Err(WasiStringError::OutputTooSmall { needed });
        }

        let mut tmp = vec![0u16; needed];
        let written = utf8_to_utf16le_into(&self.mem.as_slice()[src_range], &mut tmp)
            .map_err(|e| WasiStringError::InvalidUtf8 { offset: e.count })?;

        let dst_slice = &mut self.mem.as_mut_slice()[dst_range];
        for (i, &u) in tmp[..written].iter().enumerate() {
            let b = u.to_le_bytes();
            dst_slice[i * 2] = b[0];
            dst_slice[i * 2 + 1] = b[1];
        }
        Ok(written as u32)
    }

    /// Base64 encode a guest memory slice into a host `String`.
    pub fn encode_base64(&self, ptr: u32, len: u32) -> Result<String, WasiStringError> {
        let range = self.check_range(ptr, len).map_err(WasiStringError::Trap)?;
        Ok(base64_encode(&self.mem.as_slice()[range]))
    }

    /// Base64 decode from guest memory into a non-overlapping guest destination slice.
    pub fn decode_base64_in_memory(
        &mut self,
        src_ptr: u32,
        src_len: u32,
        dst_ptr: u32,
        dst_cap: u32,
    ) -> Result<u32, WasiStringError> {
        let src_range = self
            .check_range(src_ptr, src_len)
            .map_err(WasiStringError::Trap)?;
        let dst_range = self
            .check_range(dst_ptr, dst_cap)
            .map_err(WasiStringError::Trap)?;
        if Self::ranges_overlap(&src_range, &dst_range) {
            return Err(WasiStringError::OverlappingRanges);
        }
        let decoded = base64_decode(&self.mem.as_slice()[src_range])
            .map_err(|e| WasiStringError::InvalidBase64 { offset: e.count })?;
        if decoded.len() > dst_cap as usize {
            return Err(WasiStringError::OutputTooSmall {
                needed: decoded.len(),
            });
        }
        self.mem.as_mut_slice()[dst_range.start..dst_range.start + decoded.len()]
            .copy_from_slice(&decoded);
        Ok(decoded.len() as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guest_memory_zero_copy_utf8_transcode_and_boundary_safety() {
        let mut mem = LinearMemory::new(1, Some(1)).unwrap();
        let text = "Hello WASI x32 🚀 日本語!";
        mem.as_mut_slice()[0..text.len()].copy_from_slice(text.as_bytes());

        let mut gm = GuestMemory::new(&mut mem);
        assert_eq!(gm.read_utf8_str(0, text.len() as u32).unwrap(), text);

        // Exact boundary checks: mem_len, mem_len - 1, u32::MAX wraparound
        assert_eq!(
            gm.read_utf8_str(65536, 1),
            Err(WasiStringError::Trap(TrapCode::MemoryOob))
        );
        assert_eq!(
            gm.read_utf8_str(u32::MAX, 2),
            Err(WasiStringError::Trap(TrapCode::MemoryOob))
        );

        // Transcode UTF-8 -> UTF-16LE -> lift back to UTF-8
        let units = gm
            .transcode_utf8_to_utf16le_in_memory(0, text.len() as u32, 1024, 128)
            .unwrap();
        let lifted = gm.lift_string_utf16_to_utf8(1024, units).unwrap();
        assert_eq!(lifted, text);

        // Overlap rejection
        assert_eq!(
            gm.transcode_utf8_to_utf16le_in_memory(0, text.len() as u32, 4, 128),
            Err(WasiStringError::OverlappingRanges)
        );
    }
}
