//! Spec-compliant WebAssembly SIMD128 (`v128`) runtime helpers called by the baseline JIT.
//!
//! All `v128` operands are passed as pointers to 16-byte little-endian `[u8; 16]` values
//! on the Wasm operand stack (so `lo` = bytes `0..8` at `[rsp]`, `hi` = bytes `8..16` at `[rsp+8]`).

#[inline]
unsafe fn read16(p: *const u8) -> [u8; 16] {
    let mut b = [0u8; 16];
    core::ptr::copy_nonoverlapping(p, b.as_mut_ptr(), 16);
    b
}

#[inline]
unsafe fn write16(p: *mut u8, b: [u8; 16]) {
    core::ptr::copy_nonoverlapping(b.as_ptr(), p, 16);
}

#[inline]
fn f32_canon_nan(v: f32) -> f32 {
    if v.is_nan() { f32::from_bits(0x7FC0_0000) } else { v }
}

#[inline]
fn f64_canon_nan(v: f64) -> f64 {
    if v.is_nan() { f64::from_bits(0x7FF8_0000_0000_0000) } else { v }
}

#[inline]
fn f32_nearest_val(f: f32) -> f32 {
    if f.is_nan() { return f32::from_bits(0x7FC0_0000); }
    if f.is_infinite() || f == 0.0 { return f; }
    let t = f.trunc();
    let diff = (f - t).abs();
    let r = if diff > 0.5 {
        if f.is_sign_positive() { t + 1.0 } else { t - 1.0 }
    } else if diff < 0.5 {
        t
    } else if t % 2.0 == 0.0 {
        t
    } else if f.is_sign_positive() {
        t + 1.0
    } else {
        t - 1.0
    };
    if r == 0.0 && f.is_sign_negative() { -0.0f32 } else { r }
}

#[inline]
fn f64_nearest_val(f: f64) -> f64 {
    if f.is_nan() { return f64::from_bits(0x7FF8_0000_0000_0000); }
    if f.is_infinite() || f == 0.0 { return f; }
    let t = f.trunc();
    let diff = (f - t).abs();
    let r = if diff > 0.5 {
        if f.is_sign_positive() { t + 1.0 } else { t - 1.0 }
    } else if diff < 0.5 {
        t
    } else if t % 2.0 == 0.0 {
        t
    } else if f.is_sign_positive() {
        t + 1.0
    } else {
        t - 1.0
    };
    if r == 0.0 && f.is_sign_negative() { -0.0f64 } else { r }
}

#[inline]
fn wasm_f32_min_val(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() { return f32::from_bits(0x7FC0_0000); }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_negative() || b.is_sign_negative() { -0.0 } else { 0.0 };
    }
    if a < b { a } else { b }
}

#[inline]
fn wasm_f32_max_val(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() { return f32::from_bits(0x7FC0_0000); }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_positive() || b.is_sign_positive() { 0.0 } else { -0.0 };
    }
    if a > b { a } else { b }
}

#[inline]
fn wasm_f64_min_val(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { return f64::from_bits(0x7FF8_0000_0000_0000); }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_negative() || b.is_sign_negative() { -0.0 } else { 0.0 };
    }
    if a < b { a } else { b }
}

#[inline]
fn wasm_f64_max_val(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { return f64::from_bits(0x7FF8_0000_0000_0000); }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_positive() || b.is_sign_positive() { 0.0 } else { -0.0 };
    }
    if a > b { a } else { b }
}

#[inline]
fn trunc_sat_f32_s(f: f32) -> i32 {
    if f.is_nan() { 0 } else if f <= -2147483648.0f32 { i32::MIN } else if f >= 2147483648.0f32 { i32::MAX } else { f as i32 }
}

#[inline]
fn trunc_sat_f32_u(f: f32) -> u32 {
    if f.is_nan() || f <= 0.0f32 { 0 } else if f >= 4294967296.0f32 { u32::MAX } else { f as u32 }
}

#[inline]
fn trunc_sat_f64_s(f: f64) -> i32 {
    if f.is_nan() { 0 } else if f <= -2147483648.0f64 { i32::MIN } else if f >= 2147483648.0f64 { i32::MAX } else { f as i32 }
}

#[inline]
fn trunc_sat_f64_u(f: f64) -> u32 {
    if f.is_nan() || f <= 0.0f64 { 0 } else if f >= 4294967296.0f64 { u32::MAX } else { f as u32 }
}

// --- Dispatchers by SIMD opcode (0xFD <op>) ---

pub extern "C" fn simd_unop(op: u32, a_ptr: *const u8, out_ptr: *mut u8) {
    let op = match op {
        257 => 248,
        258 => 249,
        259 => 252,
        260 => 253,
        other => other,
    };
    let a = unsafe { read16(a_ptr) };
    let mut out = [0u8; 16];
    match op {
        // v128.not
        77 => { for i in 0..16 { out[i] = !a[i]; } }
        // f32x4.demote_f64x2_zero / f64x2.promote_low_f32x4
        94 => {
            for i in 0..2 {
                let d = f64::from_bits(u64::from_le_bytes(a[8*i..8*i+8].try_into().unwrap()));
                let f = f32_canon_nan(d as f32).to_bits();
                out[4*i..4*i+4].copy_from_slice(&f.to_le_bytes());
            }
        }
        95 => {
            for i in 0..2 {
                let f = f32::from_bits(u32::from_le_bytes(a[4*i..4*i+4].try_into().unwrap()));
                let d = f64_canon_nan(f as f64).to_bits();
                out[8*i..8*i+8].copy_from_slice(&d.to_le_bytes());
            }
        }
        // i8x16.abs / neg / popcnt
        96 => { for i in 0..16 { out[i] = (a[i] as i8).wrapping_abs() as u8; } }
        97 => { for i in 0..16 { out[i] = (a[i] as i8).wrapping_neg() as u8; } }
        98 => { for i in 0..16 { out[i] = a[i].count_ones() as u8; } }
        // extadd_pairwise
        124 => {
            for i in 0..8 {
                let r = (a[2*i] as i8 as i16).wrapping_add(a[2*i+1] as i8 as i16);
                out[2*i..2*i+2].copy_from_slice(&r.to_le_bytes());
            }
        }
        125 => {
            for i in 0..8 {
                let r = (a[2*i] as u16).wrapping_add(a[2*i+1] as u16);
                out[2*i..2*i+2].copy_from_slice(&r.to_le_bytes());
            }
        }
        126 => {
            for i in 0..4 {
                let x = i16::from_le_bytes([a[4*i], a[4*i+1]]) as i32;
                let y = i16::from_le_bytes([a[4*i+2], a[4*i+3]]) as i32;
                out[4*i..4*i+4].copy_from_slice(&x.wrapping_add(y).to_le_bytes());
            }
        }
        127 => {
            for i in 0..4 {
                let x = u16::from_le_bytes([a[4*i], a[4*i+1]]) as u32;
                let y = u16::from_le_bytes([a[4*i+2], a[4*i+3]]) as u32;
                out[4*i..4*i+4].copy_from_slice(&x.wrapping_add(y).to_le_bytes());
            }
        }
        // i16x8.abs / neg / extend_low/high_i8x16_s/u
        128 => {
            for i in 0..8 {
                let v = i16::from_le_bytes([a[2*i], a[2*i+1]]).wrapping_abs();
                out[2*i..2*i+2].copy_from_slice(&v.to_le_bytes());
            }
        }
        129 => {
            for i in 0..8 {
                let v = i16::from_le_bytes([a[2*i], a[2*i+1]]).wrapping_neg();
                out[2*i..2*i+2].copy_from_slice(&v.to_le_bytes());
            }
        }
        135 => { for i in 0..8 { out[2*i..2*i+2].copy_from_slice(&(a[i] as i8 as i16).to_le_bytes()); } }
        136 => { for i in 0..8 { out[2*i..2*i+2].copy_from_slice(&(a[i+8] as i8 as i16).to_le_bytes()); } }
        137 => { for i in 0..8 { out[2*i..2*i+2].copy_from_slice(&(a[i] as u16).to_le_bytes()); } }
        138 => { for i in 0..8 { out[2*i..2*i+2].copy_from_slice(&(a[i+8] as u16).to_le_bytes()); } }
        // i32x4.abs / neg / extend_low/high_i16x8_s/u
        160 => {
            for i in 0..4 {
                let v = i32::from_le_bytes(a[4*i..4*i+4].try_into().unwrap()).wrapping_abs();
                out[4*i..4*i+4].copy_from_slice(&v.to_le_bytes());
            }
        }
        161 => {
            for i in 0..4 {
                let v = i32::from_le_bytes(a[4*i..4*i+4].try_into().unwrap()).wrapping_neg();
                out[4*i..4*i+4].copy_from_slice(&v.to_le_bytes());
            }
        }
        167 => { for i in 0..4 { let v = i16::from_le_bytes([a[2*i], a[2*i+1]]) as i32; out[4*i..4*i+4].copy_from_slice(&v.to_le_bytes()); } }
        168 => { for i in 0..4 { let v = i16::from_le_bytes([a[2*(i+4)], a[2*(i+4)+1]]) as i32; out[4*i..4*i+4].copy_from_slice(&v.to_le_bytes()); } }
        169 => { for i in 0..4 { let v = u16::from_le_bytes([a[2*i], a[2*i+1]]) as u32; out[4*i..4*i+4].copy_from_slice(&v.to_le_bytes()); } }
        170 => { for i in 0..4 { let v = u16::from_le_bytes([a[2*(i+4)], a[2*(i+4)+1]]) as u32; out[4*i..4*i+4].copy_from_slice(&v.to_le_bytes()); } }
        // i64x2.abs / neg / extend_low/high_i32x4_s/u
        192 => {
            for i in 0..2 {
                let v = i64::from_le_bytes(a[8*i..8*i+8].try_into().unwrap()).wrapping_abs();
                out[8*i..8*i+8].copy_from_slice(&v.to_le_bytes());
            }
        }
        193 => {
            for i in 0..2 {
                let v = i64::from_le_bytes(a[8*i..8*i+8].try_into().unwrap()).wrapping_neg();
                out[8*i..8*i+8].copy_from_slice(&v.to_le_bytes());
            }
        }
        199 => { for i in 0..2 { let v = i32::from_le_bytes(a[4*i..4*i+4].try_into().unwrap()) as i64; out[8*i..8*i+8].copy_from_slice(&v.to_le_bytes()); } }
        200 => { for i in 0..2 { let v = i32::from_le_bytes(a[4*(i+2)..4*(i+2)+4].try_into().unwrap()) as i64; out[8*i..8*i+8].copy_from_slice(&v.to_le_bytes()); } }
        201 => { for i in 0..2 { let v = u32::from_le_bytes(a[4*i..4*i+4].try_into().unwrap()) as u64; out[8*i..8*i+8].copy_from_slice(&v.to_le_bytes()); } }
        202 => { for i in 0..2 { let v = u32::from_le_bytes(a[4*(i+2)..4*(i+2)+4].try_into().unwrap()) as u64; out[8*i..8*i+8].copy_from_slice(&v.to_le_bytes()); } }
        // f32x4.ceil / floor / trunc / nearest / abs / neg / sqrt
        103 | 104 | 105 | 106 | 224 | 225 | 227 => {
            for i in 0..4 {
                let bits = u32::from_le_bytes(a[4*i..4*i+4].try_into().unwrap());
                let f = f32::from_bits(bits);
                let res_bits = match op {
                    103 => { let r = f.ceil(); if f.is_nan() { 0x7FC0_0000 } else if r == 0.0 && f.is_sign_negative() { (-0.0f32).to_bits() } else { r.to_bits() } }
                    104 => { let r = f.floor(); if f.is_nan() { 0x7FC0_0000 } else if r == 0.0 && f.is_sign_negative() { (-0.0f32).to_bits() } else { r.to_bits() } }
                    105 => { let r = f.trunc(); if f.is_nan() { 0x7FC0_0000 } else if r == 0.0 && f.is_sign_negative() { (-0.0f32).to_bits() } else { r.to_bits() } }
                    106 => f32_nearest_val(f).to_bits(),
                    224 => bits & 0x7FFF_FFFF,
                    225 => bits ^ 0x8000_0000,
                    227 => f32_canon_nan(f.sqrt()).to_bits(),
                    _ => unreachable!(),
                };
                out[4*i..4*i+4].copy_from_slice(&res_bits.to_le_bytes());
            }
        }
        // f64x2.ceil / floor / trunc / nearest / abs / neg / sqrt
        116 | 117 | 122 | 148 | 236 | 237 | 239 => {
            for i in 0..2 {
                let bits = u64::from_le_bytes(a[8*i..8*i+8].try_into().unwrap());
                let f = f64::from_bits(bits);
                let res_bits = match op {
                    116 => { let r = f.ceil(); if f.is_nan() { 0x7FF8_0000_0000_0000 } else if r == 0.0 && f.is_sign_negative() { (-0.0f64).to_bits() } else { r.to_bits() } }
                    117 => { let r = f.floor(); if f.is_nan() { 0x7FF8_0000_0000_0000 } else if r == 0.0 && f.is_sign_negative() { (-0.0f64).to_bits() } else { r.to_bits() } }
                    122 => { let r = f.trunc(); if f.is_nan() { 0x7FF8_0000_0000_0000 } else if r == 0.0 && f.is_sign_negative() { (-0.0f64).to_bits() } else { r.to_bits() } }
                    148 => f64_nearest_val(f).to_bits(),
                    236 => bits & 0x7FFF_FFFF_FFFF_FFFF,
                    237 => bits ^ 0x8000_0000_0000_0000,
                    239 => f64_canon_nan(f.sqrt()).to_bits(),
                    _ => unreachable!(),
                };
                out[8*i..8*i+8].copy_from_slice(&res_bits.to_le_bytes());
            }
        }
        // i32x4.trunc_sat_f32x4_s/u, f32x4.convert_i32x4_s/u, i32x4.trunc_sat_f64x2_s/u_zero, f64x2.convert_low_i32x4_s/u
        248 => { for i in 0..4 { let f = f32::from_bits(u32::from_le_bytes(a[4*i..4*i+4].try_into().unwrap())); out[4*i..4*i+4].copy_from_slice(&trunc_sat_f32_s(f).to_le_bytes()); } }
        249 => { for i in 0..4 { let f = f32::from_bits(u32::from_le_bytes(a[4*i..4*i+4].try_into().unwrap())); out[4*i..4*i+4].copy_from_slice(&trunc_sat_f32_u(f).to_le_bytes()); } }
        250 => { for i in 0..4 { let v = i32::from_le_bytes(a[4*i..4*i+4].try_into().unwrap()); out[4*i..4*i+4].copy_from_slice(&(v as f32).to_bits().to_le_bytes()); } }
        251 => { for i in 0..4 { let v = u32::from_le_bytes(a[4*i..4*i+4].try_into().unwrap()); out[4*i..4*i+4].copy_from_slice(&(v as f32).to_bits().to_le_bytes()); } }
        252 => { for i in 0..2 { let f = f64::from_bits(u64::from_le_bytes(a[8*i..8*i+8].try_into().unwrap())); out[4*i..4*i+4].copy_from_slice(&trunc_sat_f64_s(f).to_le_bytes()); } }
        253 => { for i in 0..2 { let f = f64::from_bits(u64::from_le_bytes(a[8*i..8*i+8].try_into().unwrap())); out[4*i..4*i+4].copy_from_slice(&trunc_sat_f64_u(f).to_le_bytes()); } }
        254 => { for i in 0..2 { let v = i32::from_le_bytes(a[4*i..4*i+4].try_into().unwrap()); out[8*i..8*i+8].copy_from_slice(&(v as f64).to_bits().to_le_bytes()); } }
        255 => { for i in 0..2 { let v = u32::from_le_bytes(a[4*i..4*i+4].try_into().unwrap()); out[8*i..8*i+8].copy_from_slice(&(v as f64).to_bits().to_le_bytes()); } }
        _ => {}
    }
    unsafe { write16(out_ptr, out); }
}

pub extern "C" fn simd_binop(op: u32, a_ptr: *const u8, b_ptr: *const u8, out_ptr: *mut u8) {
    let op = match op {
        256 => 14,
        269 => 234,
        270 => 235,
        271 => 246,
        272 => 247,
        273 => 130,
        other => other,
    };
    let a = unsafe { read16(a_ptr) };
    let b = unsafe { read16(b_ptr) };
    let mut out = [0u8; 16];
    match op {
        // i16x8.relaxed_dot_i8x16_i7x16_s (274)
        274 => {
            for i in 0..8 {
                let p0 = (a[2 * i] as i8 as i16) * (b[2 * i] as i8 as i16);
                let p1 = (a[2 * i + 1] as i8 as i16) * (b[2 * i + 1] as i8 as i16);
                let sum = p0.saturating_add(p1);
                out[2 * i..2 * i + 2].copy_from_slice(&sum.to_le_bytes());
            }
        }
        // i8x16.swizzle
        14 => {
            for i in 0..16 {
                let idx = b[i] as usize;
                out[i] = if idx < 16 { a[idx] } else { 0 };
            }
        }
        // i8x16 comparisons (35..=44)
        35..=44 => {
            for i in 0..16 {
                let (as_, bs_) = (a[i] as i8, b[i] as i8);
                let (au, bu) = (a[i], b[i]);
                let c = match op {
                    35 => au == bu, 36 => au != bu, 37 => as_ < bs_, 38 => au < bu,
                    39 => as_ > bs_, 40 => au > bu, 41 => as_ <= bs_, 42 => au <= bu,
                    43 => as_ >= bs_, 44 => au >= bu, _ => false,
                };
                out[i] = if c { 0xFF } else { 0 };
            }
        }
        // i16x8 comparisons (45..=54)
        45..=54 => {
            for i in 0..8 {
                let au = u16::from_le_bytes([a[2*i], a[2*i+1]]);
                let bu = u16::from_le_bytes([b[2*i], b[2*i+1]]);
                let (as_, bs_) = (au as i16, bu as i16);
                let c = match op {
                    45 => au == bu, 46 => au != bu, 47 => as_ < bs_, 48 => au < bu,
                    49 => as_ > bs_, 50 => au > bu, 51 => as_ <= bs_, 52 => au <= bu,
                    53 => as_ >= bs_, 54 => au >= bu, _ => false,
                };
                out[2*i..2*i+2].copy_from_slice(&(if c { 0xFFFFu16 } else { 0 }).to_le_bytes());
            }
        }
        // i32x4 comparisons (55..=64)
        55..=64 => {
            for i in 0..4 {
                let au = u32::from_le_bytes(a[4*i..4*i+4].try_into().unwrap());
                let bu = u32::from_le_bytes(b[4*i..4*i+4].try_into().unwrap());
                let (as_, bs_) = (au as i32, bu as i32);
                let c = match op {
                    55 => au == bu, 56 => au != bu, 57 => as_ < bs_, 58 => au < bu,
                    59 => as_ > bs_, 60 => au > bu, 61 => as_ <= bs_, 62 => au <= bu,
                    63 => as_ >= bs_, 64 => au >= bu, _ => false,
                };
                out[4*i..4*i+4].copy_from_slice(&(if c { 0xFFFF_FFFFu32 } else { 0 }).to_le_bytes());
            }
        }
        // f32x4 comparisons (65..=70)
        65..=70 => {
            for i in 0..4 {
                let fa = f32::from_bits(u32::from_le_bytes(a[4*i..4*i+4].try_into().unwrap()));
                let fb = f32::from_bits(u32::from_le_bytes(b[4*i..4*i+4].try_into().unwrap()));
                let c = match op {
                    65 => fa == fb, 66 => fa != fb, 67 => fa < fb,
                    68 => fa > fb, 69 => fa <= fb, 70 => fa >= fb, _ => false,
                };
                out[4*i..4*i+4].copy_from_slice(&(if c { 0xFFFF_FFFFu32 } else { 0 }).to_le_bytes());
            }
        }
        // f64x2 comparisons (71..=76)
        71..=76 => {
            for i in 0..2 {
                let fa = f64::from_bits(u64::from_le_bytes(a[8*i..8*i+8].try_into().unwrap()));
                let fb = f64::from_bits(u64::from_le_bytes(b[8*i..8*i+8].try_into().unwrap()));
                let c = match op {
                    71 => fa == fb, 72 => fa != fb, 73 => fa < fb,
                    74 => fa > fb, 75 => fa <= fb, 76 => fa >= fb, _ => false,
                };
                out[8*i..8*i+8].copy_from_slice(&(if c { u64::MAX } else { 0 }).to_le_bytes());
            }
        }
        // v128 bitwise (and, andnot, or, xor)
        78 => { for i in 0..16 { out[i] = a[i] & b[i]; } }
        79 => { for i in 0..16 { out[i] = a[i] & !b[i]; } }
        80 => { for i in 0..16 { out[i] = a[i] | b[i]; } }
        81 => { for i in 0..16 { out[i] = a[i] ^ b[i]; } }
        // i8x16.narrow_i16x8_s/u
        101 => {
            for i in 0..8 {
                let va = i16::from_le_bytes([a[2*i], a[2*i+1]]).clamp(-128, 127) as i8 as u8;
                let vb = i16::from_le_bytes([b[2*i], b[2*i+1]]).clamp(-128, 127) as i8 as u8;
                out[i] = va;
                out[i + 8] = vb;
            }
        }
        102 => {
            for i in 0..8 {
                let va = i16::from_le_bytes([a[2*i], a[2*i+1]]).clamp(0, 255) as u8;
                let vb = i16::from_le_bytes([b[2*i], b[2*i+1]]).clamp(0, 255) as u8;
                out[i] = va;
                out[i + 8] = vb;
            }
        }
        // i8x16 binary arithmetic
        110..=123 => {
            for i in 0..16 {
                let (as_, bs_) = (a[i] as i8, b[i] as i8);
                let (au, bu) = (a[i], b[i]);
                out[i] = match op {
                    110 => au.wrapping_add(bu),
                    111 => as_.saturating_add(bs_) as u8,
                    112 => au.saturating_add(bu),
                    113 => au.wrapping_sub(bu),
                    114 => as_.saturating_sub(bs_) as u8,
                    115 => au.saturating_sub(bu),
                    118 => as_.min(bs_) as u8,
                    119 => au.min(bu),
                    120 => as_.max(bs_) as u8,
                    121 => au.max(bu),
                    123 => (((au as u16) + (bu as u16) + 1) >> 1) as u8,
                    _ => 0,
                };
            }
        }
        // i16x8.q15mulr_sat_s
        130 => {
            for i in 0..8 {
                let x = i16::from_le_bytes([a[2*i], a[2*i+1]]) as i32;
                let y = i16::from_le_bytes([b[2*i], b[2*i+1]]) as i32;
                let r = ((x * y + 0x4000) >> 15).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                out[2*i..2*i+2].copy_from_slice(&r.to_le_bytes());
            }
        }
        // i16x8.narrow_i32x4_s/u
        133 => {
            for i in 0..4 {
                let va = i32::from_le_bytes(a[4*i..4*i+4].try_into().unwrap()).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                let vb = i32::from_le_bytes(b[4*i..4*i+4].try_into().unwrap()).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                out[2*i..2*i+2].copy_from_slice(&va.to_le_bytes());
                out[2*(i+4)..2*(i+4)+2].copy_from_slice(&vb.to_le_bytes());
            }
        }
        134 => {
            for i in 0..4 {
                let va = i32::from_le_bytes(a[4*i..4*i+4].try_into().unwrap()).clamp(0, u16::MAX as i32) as u16;
                let vb = i32::from_le_bytes(b[4*i..4*i+4].try_into().unwrap()).clamp(0, u16::MAX as i32) as u16;
                out[2*i..2*i+2].copy_from_slice(&va.to_le_bytes());
                out[2*(i+4)..2*(i+4)+2].copy_from_slice(&vb.to_le_bytes());
            }
        }
        // i16x8 binary arithmetic
        142..=155 => {
            for i in 0..8 {
                let au = u16::from_le_bytes([a[2*i], a[2*i+1]]);
                let bu = u16::from_le_bytes([b[2*i], b[2*i+1]]);
                let (as_, bs_) = (au as i16, bu as i16);
                let r = match op {
                    142 => au.wrapping_add(bu),
                    143 => as_.saturating_add(bs_) as u16,
                    144 => au.saturating_add(bu),
                    145 => au.wrapping_sub(bu),
                    146 => as_.saturating_sub(bs_) as u16,
                    147 => au.saturating_sub(bu),
                    149 => au.wrapping_mul(bu),
                    150 => as_.min(bs_) as u16,
                    151 => au.min(bu),
                    152 => as_.max(bs_) as u16,
                    153 => au.max(bu),
                    155 => (((au as u32) + (bu as u32) + 1) >> 1) as u16,
                    _ => 0,
                };
                out[2*i..2*i+2].copy_from_slice(&r.to_le_bytes());
            }
        }
        // i16x8.extmul_low/high_i8x16_s/u (156..=159)
        156 => { for i in 0..8 { let r = (a[i] as i8 as i16).wrapping_mul(b[i] as i8 as i16); out[2*i..2*i+2].copy_from_slice(&r.to_le_bytes()); } }
        157 => { for i in 0..8 { let r = (a[i+8] as i8 as i16).wrapping_mul(b[i+8] as i8 as i16); out[2*i..2*i+2].copy_from_slice(&r.to_le_bytes()); } }
        158 => { for i in 0..8 { let r = (a[i] as u16).wrapping_mul(b[i] as u16); out[2*i..2*i+2].copy_from_slice(&r.to_le_bytes()); } }
        159 => { for i in 0..8 { let r = (a[i+8] as u16).wrapping_mul(b[i+8] as u16); out[2*i..2*i+2].copy_from_slice(&r.to_le_bytes()); } }
        // i32x4 binary arithmetic + dot + extmul
        174 | 177 | 181..=185 => {
            for i in 0..4 {
                let au = u32::from_le_bytes(a[4*i..4*i+4].try_into().unwrap());
                let bu = u32::from_le_bytes(b[4*i..4*i+4].try_into().unwrap());
                let (as_, bs_) = (au as i32, bu as i32);
                let r = match op {
                    174 => au.wrapping_add(bu),
                    177 => au.wrapping_sub(bu),
                    181 => au.wrapping_mul(bu),
                    182 => as_.min(bs_) as u32,
                    183 => au.min(bu),
                    184 => as_.max(bs_) as u32,
                    185 => au.max(bu),
                    _ => 0,
                };
                out[4*i..4*i+4].copy_from_slice(&r.to_le_bytes());
            }
        }
        186 => {
            for i in 0..4 {
                let a0 = i16::from_le_bytes([a[4*i], a[4*i+1]]) as i32;
                let b0 = i16::from_le_bytes([b[4*i], b[4*i+1]]) as i32;
                let a1 = i16::from_le_bytes([a[4*i+2], a[4*i+3]]) as i32;
                let b1 = i16::from_le_bytes([b[4*i+2], b[4*i+3]]) as i32;
                out[4*i..4*i+4].copy_from_slice(&(a0.wrapping_mul(b0).wrapping_add(a1.wrapping_mul(b1))).to_le_bytes());
            }
        }
        188 => { for i in 0..4 { let r = (i16::from_le_bytes([a[2*i], a[2*i+1]]) as i32).wrapping_mul(i16::from_le_bytes([b[2*i], b[2*i+1]]) as i32); out[4*i..4*i+4].copy_from_slice(&r.to_le_bytes()); } }
        189 => { for i in 0..4 { let r = (i16::from_le_bytes([a[2*(i+4)], a[2*(i+4)+1]]) as i32).wrapping_mul(i16::from_le_bytes([b[2*(i+4)], b[2*(i+4)+1]]) as i32); out[4*i..4*i+4].copy_from_slice(&r.to_le_bytes()); } }
        190 => { for i in 0..4 { let r = (u16::from_le_bytes([a[2*i], a[2*i+1]]) as u32).wrapping_mul(u16::from_le_bytes([b[2*i], b[2*i+1]]) as u32); out[4*i..4*i+4].copy_from_slice(&r.to_le_bytes()); } }
        191 => { for i in 0..4 { let r = (u16::from_le_bytes([a[2*(i+4)], a[2*(i+4)+1]]) as u32).wrapping_mul(u16::from_le_bytes([b[2*(i+4)], b[2*(i+4)+1]]) as u32); out[4*i..4*i+4].copy_from_slice(&r.to_le_bytes()); } }
        // i64x2 binary arithmetic, comparisons, & extmul
        206 | 209 | 213..=219 => {
            for i in 0..2 {
                let au = u64::from_le_bytes(a[8*i..8*i+8].try_into().unwrap());
                let bu = u64::from_le_bytes(b[8*i..8*i+8].try_into().unwrap());
                let (as_, bs_) = (au as i64, bu as i64);
                let r = match op {
                    206 => au.wrapping_add(bu),
                    209 => au.wrapping_sub(bu),
                    213 => au.wrapping_mul(bu),
                    214 => if au == bu { u64::MAX } else { 0 },
                    215 => if au != bu { u64::MAX } else { 0 },
                    216 => if as_ < bs_ { u64::MAX } else { 0 },
                    217 => if as_ > bs_ { u64::MAX } else { 0 },
                    218 => if as_ <= bs_ { u64::MAX } else { 0 },
                    219 => if as_ >= bs_ { u64::MAX } else { 0 },
                    _ => 0,
                };
                out[8*i..8*i+8].copy_from_slice(&r.to_le_bytes());
            }
        }
        220 => { for i in 0..2 { let r = (i32::from_le_bytes(a[4*i..4*i+4].try_into().unwrap()) as i64).wrapping_mul(i32::from_le_bytes(b[4*i..4*i+4].try_into().unwrap()) as i64); out[8*i..8*i+8].copy_from_slice(&r.to_le_bytes()); } }
        221 => { for i in 0..2 { let r = (i32::from_le_bytes(a[4*(i+2)..4*(i+2)+4].try_into().unwrap()) as i64).wrapping_mul(i32::from_le_bytes(b[4*(i+2)..4*(i+2)+4].try_into().unwrap()) as i64); out[8*i..8*i+8].copy_from_slice(&r.to_le_bytes()); } }
        222 => { for i in 0..2 { let r = (u32::from_le_bytes(a[4*i..4*i+4].try_into().unwrap()) as u64).wrapping_mul(u32::from_le_bytes(b[4*i..4*i+4].try_into().unwrap()) as u64); out[8*i..8*i+8].copy_from_slice(&r.to_le_bytes()); } }
        223 => { for i in 0..2 { let r = (u32::from_le_bytes(a[4*(i+2)..4*(i+2)+4].try_into().unwrap()) as u64).wrapping_mul(u32::from_le_bytes(b[4*(i+2)..4*(i+2)+4].try_into().unwrap()) as u64); out[8*i..8*i+8].copy_from_slice(&r.to_le_bytes()); } }
        // f32x4 binary arithmetic + min/max/pmin/pmax
        228..=235 => {
            for i in 0..4 {
                let ab = u32::from_le_bytes(a[4*i..4*i+4].try_into().unwrap());
                let bb = u32::from_le_bytes(b[4*i..4*i+4].try_into().unwrap());
                let fa = f32::from_bits(ab);
                let fb = f32::from_bits(bb);
                let r = match op {
                    228 => f32_canon_nan(fa + fb).to_bits(),
                    229 => f32_canon_nan(fa - fb).to_bits(),
                    230 => f32_canon_nan(fa * fb).to_bits(),
                    231 => f32_canon_nan(fa / fb).to_bits(),
                    232 => wasm_f32_min_val(fa, fb).to_bits(),
                    233 => wasm_f32_max_val(fa, fb).to_bits(),
                    234 => if fb < fa { bb } else { ab },
                    235 => if fa < fb { bb } else { ab },
                    _ => 0,
                };
                out[4*i..4*i+4].copy_from_slice(&r.to_le_bytes());
            }
        }
        // f64x2 binary arithmetic + min/max/pmin/pmax
        240..=247 => {
            for i in 0..2 {
                let ab = u64::from_le_bytes(a[8*i..8*i+8].try_into().unwrap());
                let bb = u64::from_le_bytes(b[8*i..8*i+8].try_into().unwrap());
                let fa = f64::from_bits(ab);
                let fb = f64::from_bits(bb);
                let r = match op {
                    240 => f64_canon_nan(fa + fb).to_bits(),
                    241 => f64_canon_nan(fa - fb).to_bits(),
                    242 => f64_canon_nan(fa * fb).to_bits(),
                    243 => f64_canon_nan(fa / fb).to_bits(),
                    244 => wasm_f64_min_val(fa, fb).to_bits(),
                    245 => wasm_f64_max_val(fa, fb).to_bits(),
                    246 => if fb < fa { bb } else { ab },
                    247 => if fa < fb { bb } else { ab },
                    _ => 0,
                };
                out[8*i..8*i+8].copy_from_slice(&r.to_le_bytes());
            }
        }
        _ => {}
    }
    unsafe { write16(out_ptr, out); }
}

pub extern "C" fn simd_shift(op: u32, shift: u32, ptr: *mut u8) {
    let a = unsafe { read16(ptr) };
    let mut out = [0u8; 16];
    match op {
        107 => { let s = shift & 7; for i in 0..16 { out[i] = a[i].wrapping_shl(s); } }
        108 => { let s = shift & 7; for i in 0..16 { out[i] = (a[i] as i8).wrapping_shr(s) as u8; } }
        109 => { let s = shift & 7; for i in 0..16 { out[i] = a[i].wrapping_shr(s); } }
        139 => { let s = shift & 15; for i in 0..8 { let v = u16::from_le_bytes([a[2*i], a[2*i+1]]).wrapping_shl(s); out[2*i..2*i+2].copy_from_slice(&v.to_le_bytes()); } }
        140 => { let s = shift & 15; for i in 0..8 { let v = (i16::from_le_bytes([a[2*i], a[2*i+1]]).wrapping_shr(s)) as u16; out[2*i..2*i+2].copy_from_slice(&v.to_le_bytes()); } }
        141 => { let s = shift & 15; for i in 0..8 { let v = u16::from_le_bytes([a[2*i], a[2*i+1]]).wrapping_shr(s); out[2*i..2*i+2].copy_from_slice(&v.to_le_bytes()); } }
        171 => { let s = shift & 31; for i in 0..4 { let v = u32::from_le_bytes(a[4*i..4*i+4].try_into().unwrap()).wrapping_shl(s); out[4*i..4*i+4].copy_from_slice(&v.to_le_bytes()); } }
        172 => { let s = shift & 31; for i in 0..4 { let v = (i32::from_le_bytes(a[4*i..4*i+4].try_into().unwrap()).wrapping_shr(s)) as u32; out[4*i..4*i+4].copy_from_slice(&v.to_le_bytes()); } }
        173 => { let s = shift & 31; for i in 0..4 { let v = u32::from_le_bytes(a[4*i..4*i+4].try_into().unwrap()).wrapping_shr(s); out[4*i..4*i+4].copy_from_slice(&v.to_le_bytes()); } }
        203 => { let s = shift & 63; for i in 0..2 { let v = u64::from_le_bytes(a[8*i..8*i+8].try_into().unwrap()).wrapping_shl(s); out[8*i..8*i+8].copy_from_slice(&v.to_le_bytes()); } }
        204 => { let s = shift & 63; for i in 0..2 { let v = (i64::from_le_bytes(a[8*i..8*i+8].try_into().unwrap()).wrapping_shr(s)) as u64; out[8*i..8*i+8].copy_from_slice(&v.to_le_bytes()); } }
        205 => { let s = shift & 63; for i in 0..2 { let v = u64::from_le_bytes(a[8*i..8*i+8].try_into().unwrap()).wrapping_shr(s); out[8*i..8*i+8].copy_from_slice(&v.to_le_bytes()); } }
        _ => {}
    }
    unsafe { write16(ptr, out); }
}

pub extern "C" fn simd_replace_lane(op: u32, lane: u32, val: u64, ptr: *mut u8) {
    let mut a = unsafe { read16(ptr) };
    let l = lane as usize;
    match op {
        23 => { a[l] = val as u8; }
        26 => { a[2*l..2*l+2].copy_from_slice(&(val as u16).to_le_bytes()); }
        28 | 32 => { a[4*l..4*l+4].copy_from_slice(&(val as u32).to_le_bytes()); }
        30 | 34 => { a[8*l..8*l+8].copy_from_slice(&val.to_le_bytes()); }
        _ => {}
    }
    unsafe { write16(ptr, a); }
}

pub extern "C" fn simd_ternary(op: u32, a_ptr: *mut u8, b_ptr: *const u8, c_ptr: *const u8) {
    let a = unsafe { read16(a_ptr) };
    let b = unsafe { read16(b_ptr) };
    let c = unsafe { read16(c_ptr) };
    let mut out = [0u8; 16];
    match op {
        261 | 262 => {
            for i in 0..4 {
                let af = f32::from_bits(u32::from_le_bytes(a[4*i..4*i+4].try_into().unwrap()));
                let bf = f32::from_bits(u32::from_le_bytes(b[4*i..4*i+4].try_into().unwrap()));
                let cf = f32::from_bits(u32::from_le_bytes(c[4*i..4*i+4].try_into().unwrap()));
                let r = if op == 261 { af * bf + cf } else { -(af * bf) + cf };
                out[4*i..4*i+4].copy_from_slice(&f32_canon_nan(r).to_bits().to_le_bytes());
            }
        }
        263 | 264 => {
            for i in 0..2 {
                let af = f64::from_bits(u64::from_le_bytes(a[8*i..8*i+8].try_into().unwrap()));
                let bf = f64::from_bits(u64::from_le_bytes(b[8*i..8*i+8].try_into().unwrap()));
                let cf = f64::from_bits(u64::from_le_bytes(c[8*i..8*i+8].try_into().unwrap()));
                let r = if op == 263 { af * bf + cf } else { -(af * bf) + cf };
                out[8*i..8*i+8].copy_from_slice(&f64_canon_nan(r).to_bits().to_le_bytes());
            }
        }
        275 => {
            for i in 0..4 {
                let mut acc = i32::from_le_bytes(c[4*i..4*i+4].try_into().unwrap());
                for k in 0..4 {
                    let prod = (a[4*i + k] as i8 as i32) * (b[4*i + k] as i8 as i32);
                    acc = acc.wrapping_add(prod);
                }
                out[4*i..4*i+4].copy_from_slice(&acc.to_le_bytes());
            }
        }
        _ => {}
    }
    unsafe { write16(a_ptr, out); }
}

pub extern "C" fn simd_bitselect(a_ptr: *mut u8, b_ptr: *const u8, c_ptr: *const u8) {
    let a = unsafe { read16(a_ptr) };
    let b = unsafe { read16(b_ptr) };
    let c = unsafe { read16(c_ptr) };
    let mut out = [0u8; 16];
    for i in 0..16 {
        out[i] = (a[i] & c[i]) | (b[i] & !c[i]);
    }
    unsafe { write16(a_ptr, out); }
}

pub extern "C" fn simd_shuffle(a_ptr: *mut u8, b_ptr: *const u8, lanes_lo: u64, lanes_hi: u64) {
    let a = unsafe { read16(a_ptr) };
    let b = unsafe { read16(b_ptr) };
    let mut lanes = [0u8; 16];
    lanes[0..8].copy_from_slice(&lanes_lo.to_le_bytes());
    lanes[8..16].copy_from_slice(&lanes_hi.to_le_bytes());
    let mut out = [0u8; 16];
    for i in 0..16 {
        let idx = lanes[i] as usize;
        out[i] = if idx < 16 { a[idx] } else { b[idx - 16] };
    }
    unsafe { write16(a_ptr, out); }
}

pub extern "C" fn simd_load_transform(op: u32, raw_u64: u64, out_ptr: *mut u8) {
    let src = raw_u64.to_le_bytes();
    let mut out = [0u8; 16];
    match op {
        1 => { for i in 0..8 { out[2*i..2*i+2].copy_from_slice(&(src[i] as i8 as i16).to_le_bytes()); } } // load8x8_s
        2 => { for i in 0..8 { out[2*i..2*i+2].copy_from_slice(&(src[i] as u16).to_le_bytes()); } }       // load8x8_u
        3 => { for i in 0..4 { let v = i16::from_le_bytes([src[2*i], src[2*i+1]]) as i32; out[4*i..4*i+4].copy_from_slice(&v.to_le_bytes()); } }
        4 => { for i in 0..4 { let v = u16::from_le_bytes([src[2*i], src[2*i+1]]) as u32; out[4*i..4*i+4].copy_from_slice(&v.to_le_bytes()); } }
        5 => { for i in 0..2 { let v = i32::from_le_bytes(src[4*i..4*i+4].try_into().unwrap()) as i64; out[8*i..8*i+8].copy_from_slice(&v.to_le_bytes()); } }
        6 => { for i in 0..2 { let v = u32::from_le_bytes(src[4*i..4*i+4].try_into().unwrap()) as u64; out[8*i..8*i+8].copy_from_slice(&v.to_le_bytes()); } }
        7 => { out.fill(src[0]); }                                                                         // load8_splat
        8 => { for i in 0..8 { out[2*i..2*i+2].copy_from_slice(&src[0..2]); } }                            // load16_splat
        9 => { for i in 0..4 { out[4*i..4*i+4].copy_from_slice(&src[0..4]); } }                            // load32_splat
        10 => { out[0..8].copy_from_slice(&src); out[8..16].copy_from_slice(&src); }                       // load64_splat
        92 => { out[0..4].copy_from_slice(&src[0..4]); }                                                   // load32_zero
        93 => { out[0..8].copy_from_slice(&src); }                                                         // load64_zero
        _ => {}
    }
    unsafe { write16(out_ptr, out); }
}

pub extern "C" fn simd_v128_to_i32(op: u32, a_ptr: *const u8) -> u32 {
    let a = unsafe { read16(a_ptr) };
    match op {
        83 => a.iter().any(|&x| x != 0) as u32,
        99 => a.iter().all(|&x| x != 0) as u32,
        100 => { let mut m = 0u32; for i in 0..16 { if (a[i] & 0x80) != 0 { m |= 1 << i; } } m }
        131 => (0..8).all(|i| a[2*i] != 0 || a[2*i+1] != 0) as u32,
        132 => { let mut m = 0u32; for i in 0..8 { if (a[2*i+1] & 0x80) != 0 { m |= 1 << i; } } m }
        163 => (0..4).all(|i| u32::from_le_bytes(a[4*i..4*i+4].try_into().unwrap()) != 0) as u32,
        164 => { let mut m = 0u32; for i in 0..4 { if (a[4*i+3] & 0x80) != 0 { m |= 1 << i; } } m }
        195 => (0..2).all(|i| u64::from_le_bytes(a[8*i..8*i+8].try_into().unwrap()) != 0) as u32,
        196 => { let mut m = 0u32; for i in 0..2 { if (a[8*i+7] & 0x80) != 0 { m |= 1 << i; } } m }
        _ => 0,
    }
}

pub extern "C" fn simd_splat(op: u32, val: u64, out_ptr: *mut u8) {
    let mut out = [0u8; 16];
    match op {
        15 => { out.fill(val as u8); }
        16 => { let b = (val as u16).to_le_bytes(); for i in 0..8 { out[2*i..2*i+2].copy_from_slice(&b); } }
        17 | 19 => { let b = (val as u32).to_le_bytes(); for i in 0..4 { out[4*i..4*i+4].copy_from_slice(&b); } }
        18 | 20 => { let b = val.to_le_bytes(); out[0..8].copy_from_slice(&b); out[8..16].copy_from_slice(&b); }
        _ => {}
    }
    unsafe { write16(out_ptr, out); }
}

pub extern "C" fn simd_extract_lane(op: u32, lane: u32, a_ptr: *const u8) -> u64 {
    let a = unsafe { read16(a_ptr) };
    let l = lane as usize;
    match op {
        21 => (a[l] as i8 as i32 as u32) as u64,
        22 => a[l] as u64,
        24 => (i16::from_le_bytes([a[2*l], a[2*l+1]]) as i32 as u32) as u64,
        25 => u16::from_le_bytes([a[2*l], a[2*l+1]]) as u64,
        27 | 31 => u32::from_le_bytes(a[4*l..4*l+4].try_into().unwrap()) as u64,
        29 | 33 => u64::from_le_bytes(a[8*l..8*l+8].try_into().unwrap()),
        _ => 0,
    }
}

pub fn is_supported_unop(op: u32) -> bool {
    matches!(
        op,
        77 | 94 | 95 | 96 | 97 | 98
        | 103..=106 | 116 | 117 | 122 | 124..=129 | 135..=138 | 148
        | 160 | 161 | 167..=170 | 192 | 193 | 199..=202
        | 224 | 225 | 227 | 236 | 237 | 239 | 248..=255 | 257..=260
    )
}

pub fn is_supported_binop(op: u32) -> bool {
    matches!(
        op,
        14 | 35..=76 | 78..=81
        | 101 | 102 | 110..=115 | 118..=121 | 123
        | 130 | 133 | 134 | 142..=147 | 149..=153 | 155..=159
        | 174 | 177 | 181..=186 | 188..=191
        | 206 | 209 | 213..=223
        | 228..=235 | 240..=247 | 256 | 269..=274
    )
}

pub fn is_supported_shift(op: u32) -> bool {
    matches!(op, 107..=109 | 139..=141 | 171..=173 | 203..=205)
}

pub fn is_supported_v128_to_i32(op: u32) -> bool {
    matches!(op, 83 | 99 | 100 | 131 | 132 | 163 | 164 | 195 | 196)
}
