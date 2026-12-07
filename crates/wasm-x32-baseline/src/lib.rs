//! Tier-1 single-pass streaming baseline JIT compiler targeting Linux x32 / x86_64.
//!
//! Register conventions (matching `enter_wasm_trampoline` in `wasm-x32-runtime`):
//! - `r12`: pinned `VMContext*`
//! - `r14`: pinned `mem0.base` (zero-extended on x32)
//! - `r15`: pinned `mem0.len`
//! - `rbp`: frame pointer (locals & spill slots live at `[rbp - offset]`)
//! - `r11`: assembler scratch register
//! - `xmm15`: vector shuffle / mask scratch register
//!
//! Includes:
//! - Scalar `i32`/`i64` arithmetic, comparisons, divisions (with `SIGFPE` trap entries),
//!   locals, globals, structured control flow (`block`/`loop`/`if`/`else`/`br`/`br_if`/`return`).
//! - 0x67-free linear memory load/store with fast-path bounds check + 64 KiB micro-guard.
//! - `simd128` (`v128.const`, `v128.load`, `v128.store`, `i32x4.add`/`sub`/`mul`,
//!   `i8x16.swizzle`, `f32x4.add`/`mul`, `i32x4.extract_lane 0`).
//! - Direct JIT intrinsic lowering for `env::utf8_validate(ptr, len) -> i32` calling
//!   `x32_simdutf_validate_utf8` with explicit 64-bit bounds check and zero VMContext reload.
//! - Optional upper-bit poisoning (`0xDEAD_BEEF_0000_0000`) in debug/fuzz mode to verify
//!   that every 32-bit guest index is zero-extended before `[r14 + r11]` addressing.

use wasm_x32_asm::{Assembler, Cond, Gpr, Label, TrapCode, Xmm};
use wasm_x32_frontend::{FuncIdx, ImportKind, ModuleInfo, ValType};
use wasm_x32_frontend::{GcTypeDef, StorageType};
use wasm_x32_runtime::{wasm_x32_data_drop, wasm_x32_memory_copy, wasm_x32_memory_fill, wasm_x32_memory_base_len, wasm_x32_memory_grow, wasm_x32_memory_init, wasm_x32_memory_size_n, wasm_x32_elem_drop, wasm_x32_resolve_call_indirect, wasm_x32_multi_ret_store, wasm_x32_multi_ret_load, wasm_x32_table_copy, wasm_x32_table_fill, wasm_x32_table_get, wasm_x32_table_grow, wasm_x32_table_init, wasm_x32_table_set, wasm_x32_table_size, wasm_x32_struct_new, wasm_x32_struct_new_default, wasm_x32_struct_get, wasm_x32_struct_set, wasm_x32_array_new, wasm_x32_array_new_fixed, wasm_x32_array_get, wasm_x32_array_set, wasm_x32_array_len, wasm_x32_array_fill, wasm_x32_array_copy, wasm_x32_array_new_data, wasm_x32_array_new_elem, wasm_x32_array_init_data, wasm_x32_array_init_elem, wasm_x32_ref_test, wasm_x32_exn_push, wasm_x32_exn_pop_n, wasm_x32_exn_copy_payload, wasm_x32_exn_get_ref, wasm_x32_throw, wasm_x32_throw_ref, ExecutableCode, VMContext};
use wasm_x32_simdutf::x32_simdutf_validate_utf8;

mod simd;

#[derive(Debug, Clone, Copy, Default)]
pub struct CompileOptions {
    /// Inject `0xDEAD_BEEF_0000_0000` into upper 32 bits of caller-saved integer args
    /// in the prologue to catch missing zero-extensions before 64-bit addressing.
    pub poison_upper_bits: bool,
}

thread_local! {
    static BENCH_START_HOOK: core::cell::Cell<Option<extern "C" fn()>> = const { core::cell::Cell::new(None) };
    static BENCH_END_HOOK: core::cell::Cell<Option<extern "C" fn()>> = const { core::cell::Cell::new(None) };
}

/// Register thread-local callbacks invoked by Wasm `bench::start` and `bench::end` imports
/// (used by the Sightglass `BenchApi` engine).
pub fn set_bench_hooks(start: Option<extern "C" fn()>, end: Option<extern "C" fn()>) {
    BENCH_START_HOOK.with(|h| h.set(start));
    BENCH_END_HOOK.with(|h| h.set(end));
}

extern "C" fn wasm_x32_bench_start_trampoline() {
    BENCH_START_HOOK.with(|h| {
        if let Some(f) = h.get() {
            f();
        }
    });
}

extern "C" fn wasm_x32_bench_end_trampoline() {
    BENCH_END_HOOK.with(|h| {
        if let Some(f) = h.get() {
            f();
        }
    });
}

pub fn bench_start_trampoline_ptr() -> usize {
    wasm_x32_bench_start_trampoline as *const () as usize
}

pub fn bench_end_trampoline_ptr() -> usize {
    wasm_x32_bench_end_trampoline as *const () as usize
}

extern "C" fn wasm_f32_min(a_bits: u32, b_bits: u32) -> u32 {
    let a = f32::from_bits(a_bits);
    let b = f32::from_bits(b_bits);
    if a.is_nan() || b.is_nan() {
        return 0x7FC0_0000;
    }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_negative() || b.is_sign_negative() {
            (-0.0f32).to_bits()
        } else {
            0.0f32.to_bits()
        };
    }
    if a < b { a_bits } else { b_bits }
}

extern "C" fn wasm_f32_max(a_bits: u32, b_bits: u32) -> u32 {
    let a = f32::from_bits(a_bits);
    let b = f32::from_bits(b_bits);
    if a.is_nan() || b.is_nan() {
        return 0x7FC0_0000;
    }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_positive() || b.is_sign_positive() {
            0.0f32.to_bits()
        } else {
            (-0.0f32).to_bits()
        };
    }
    if a > b { a_bits } else { b_bits }
}

extern "C" fn wasm_f64_min(a_bits: u64, b_bits: u64) -> u64 {
    let a = f64::from_bits(a_bits);
    let b = f64::from_bits(b_bits);
    if a.is_nan() || b.is_nan() {
        return 0x7FF8_0000_0000_0000;
    }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_negative() || b.is_sign_negative() {
            (-0.0f64).to_bits()
        } else {
            0.0f64.to_bits()
        };
    }
    if a < b { a_bits } else { b_bits }
}

extern "C" fn wasm_f64_max(a_bits: u64, b_bits: u64) -> u64 {
    let a = f64::from_bits(a_bits);
    let b = f64::from_bits(b_bits);
    if a.is_nan() || b.is_nan() {
        return 0x7FF8_0000_0000_0000;
    }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_positive() || b.is_sign_positive() {
            0.0f64.to_bits()
        } else {
            (-0.0f64).to_bits()
        };
    }
    if a > b { a_bits } else { b_bits }
}

extern "C" fn wasm_check_i32_trunc_f32_s(bits: u32) -> u32 {
    let f = f32::from_bits(bits);
    (!f.is_nan() && f >= -2147483648.0f32 && f < 2147483648.0f32) as u32
}

extern "C" fn wasm_check_i32_trunc_f64_s(bits: u64) -> u32 {
    let f = f64::from_bits(bits);
    (!f.is_nan() && f > -2147483649.0f64 && f < 2147483648.0f64) as u32
}

extern "C" fn wasm_check_i64_trunc_f32_s(bits: u32) -> u32 {
    let f = f32::from_bits(bits);
    (!f.is_nan() && f >= -9223372036854775808.0f32 && f < 9223372036854775808.0f32) as u32
}

extern "C" fn wasm_check_i64_trunc_f64_s(bits: u64) -> u32 {
    let f = f64::from_bits(bits);
    (!f.is_nan() && f >= -9223372036854775808.0f64 && f < 9223372036854775808.0f64) as u32
}


extern "C" fn wasm_f32_ceil(bits: u32) -> u32 {
    let f = f32::from_bits(bits);
    if f.is_nan() { return 0x7FC0_0000; }
    let r = f.ceil();
    if r == 0.0 && f.is_sign_negative() { (-0.0f32).to_bits() } else { r.to_bits() }
}
extern "C" fn wasm_f32_floor(bits: u32) -> u32 {
    let f = f32::from_bits(bits);
    if f.is_nan() { return 0x7FC0_0000; }
    let r = f.floor();
    if r == 0.0 && f.is_sign_negative() { (-0.0f32).to_bits() } else { r.to_bits() }
}
extern "C" fn wasm_f32_trunc(bits: u32) -> u32 {
    let f = f32::from_bits(bits);
    if f.is_nan() { return 0x7FC0_0000; }
    let r = f.trunc();
    if r == 0.0 && f.is_sign_negative() { (-0.0f32).to_bits() } else { r.to_bits() }
}
extern "C" fn wasm_f32_nearest(bits: u32) -> u32 {
    let f = f32::from_bits(bits);
    if f.is_nan() { return 0x7FC0_0000; }
    if f.is_infinite() || f == 0.0 { return bits; }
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
    if r == 0.0 && f.is_sign_negative() { (-0.0f32).to_bits() } else { r.to_bits() }
}

extern "C" fn wasm_f64_ceil(bits: u64) -> u64 {
    let f = f64::from_bits(bits);
    if f.is_nan() { return 0x7FF8_0000_0000_0000; }
    let r = f.ceil();
    if r == 0.0 && f.is_sign_negative() { (-0.0f64).to_bits() } else { r.to_bits() }
}
extern "C" fn wasm_f64_floor(bits: u64) -> u64 {
    let f = f64::from_bits(bits);
    if f.is_nan() { return 0x7FF8_0000_0000_0000; }
    let r = f.floor();
    if r == 0.0 && f.is_sign_negative() { (-0.0f64).to_bits() } else { r.to_bits() }
}
extern "C" fn wasm_f64_trunc(bits: u64) -> u64 {
    let f = f64::from_bits(bits);
    if f.is_nan() { return 0x7FF8_0000_0000_0000; }
    let r = f.trunc();
    if r == 0.0 && f.is_sign_negative() { (-0.0f64).to_bits() } else { r.to_bits() }
}
extern "C" fn wasm_f64_nearest(bits: u64) -> u64 {
    let f = f64::from_bits(bits);
    if f.is_nan() { return 0x7FF8_0000_0000_0000; }
    if f.is_infinite() || f == 0.0 { return bits; }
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
    if r == 0.0 && f.is_sign_negative() { (-0.0f64).to_bits() } else { r.to_bits() }
}

extern "C" fn wasm_check_i32_trunc_f32_u(bits: u32) -> u32 {
    let f = f32::from_bits(bits);
    (!f.is_nan() && f > -1.0f32 && f < 4294967296.0f32) as u32
}
extern "C" fn wasm_do_i32_trunc_f32_u(bits: u32) -> u32 {
    f32::from_bits(bits) as u32
}
extern "C" fn wasm_check_i32_trunc_f64_u(bits: u64) -> u32 {
    let f = f64::from_bits(bits);
    (!f.is_nan() && f > -1.0f64 && f < 4294967296.0f64) as u32
}
extern "C" fn wasm_do_i32_trunc_f64_u(bits: u64) -> u32 {
    f64::from_bits(bits) as u32
}
extern "C" fn wasm_check_i64_trunc_f32_u(bits: u32) -> u32 {
    let f = f32::from_bits(bits);
    (!f.is_nan() && f > -1.0f32 && f < 18446744073709551616.0f32) as u32
}
extern "C" fn wasm_do_i64_trunc_f32_u(bits: u32) -> u64 {
    f32::from_bits(bits) as u64
}
extern "C" fn wasm_check_i64_trunc_f64_u(bits: u64) -> u32 {
    let f = f64::from_bits(bits);
    (!f.is_nan() && f > -1.0f64 && f < 18446744073709551616.0f64) as u32
}
extern "C" fn wasm_do_i64_trunc_f64_u(bits: u64) -> u64 {
    f64::from_bits(bits) as u64
}

extern "C" fn wasm_f32_convert_i32_u(v: u32) -> u32 { (v as f32).to_bits() }
extern "C" fn wasm_f32_convert_i64_u(v: u64) -> u32 { (v as f32).to_bits() }
extern "C" fn wasm_f64_convert_i32_u(v: u32) -> u64 { (v as f64).to_bits() }
extern "C" fn wasm_f64_convert_i64_u(v: u64) -> u64 { (v as f64).to_bits() }

extern "C" fn wasm_i32_trunc_sat_f32_s(bits: u32) -> u32 {
    let f = f32::from_bits(bits);
    let r = if f.is_nan() { 0 } else if f <= -2147483648.0f32 { i32::MIN } else if f >= 2147483648.0f32 { i32::MAX } else { f as i32 };
    r as u32
}
extern "C" fn wasm_i32_trunc_sat_f32_u(bits: u32) -> u32 {
    let f = f32::from_bits(bits);
    if f.is_nan() || f <= 0.0f32 { 0 } else if f >= 4294967296.0f32 { u32::MAX } else { f as u32 }
}
extern "C" fn wasm_i32_trunc_sat_f64_s(bits: u64) -> u32 {
    let f = f64::from_bits(bits);
    let r = if f.is_nan() { 0 } else if f <= -2147483648.0f64 { i32::MIN } else if f >= 2147483648.0f64 { i32::MAX } else { f as i32 };
    r as u32
}
extern "C" fn wasm_i32_trunc_sat_f64_u(bits: u64) -> u32 {
    let f = f64::from_bits(bits);
    if f.is_nan() || f <= 0.0f64 { 0 } else if f >= 4294967296.0f64 { u32::MAX } else { f as u32 }
}
extern "C" fn wasm_i64_trunc_sat_f32_s(bits: u32) -> u64 {
    let f = f32::from_bits(bits);
    let r = if f.is_nan() { 0 } else if f <= -9223372036854775808.0f32 { i64::MIN } else if f >= 9223372036854775808.0f32 { i64::MAX } else { f as i64 };
    r as u64
}
extern "C" fn wasm_i64_trunc_sat_f32_u(bits: u32) -> u64 {
    let f = f32::from_bits(bits);
    if f.is_nan() || f <= 0.0f32 { 0 } else if f >= 18446744073709551616.0f32 { u64::MAX } else { f as u64 }
}
extern "C" fn wasm_i64_trunc_sat_f64_s(bits: u64) -> u64 {
    let f = f64::from_bits(bits);
    let r = if f.is_nan() { 0 } else if f <= -9223372036854775808.0f64 { i64::MIN } else if f >= 9223372036854775808.0f64 { i64::MAX } else { f as i64 };
    r as u64
}
extern "C" fn wasm_i64_trunc_sat_f64_u(bits: u64) -> u64 {
    let f = f64::from_bits(bits);
    if f.is_nan() || f <= 0.0f64 { 0 } else if f >= 18446744073709551616.0f64 { u64::MAX } else { f as u64 }
}

pub struct CompiledFunction {
    pub code: ExecutableCode,
    pub machine_code_len: usize,
    pub trap_count: usize,
    pub callees: Vec<u32>,
    pub indirect_type_hashes: Vec<u64>,
}

struct BodyReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> BodyReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }
    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }
    fn read_u8(&mut self) -> Result<u8, String> {
        if self.pos >= self.bytes.len() {
            return Err("unexpected EOF in function body".into());
        }
        let b = self.bytes[self.pos];
        self.pos += 1;
        Ok(b)
    }
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.bytes.len() {
            return Err("unexpected EOF reading bytes".into());
        }
        let s = &self.bytes[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn read_u32_leb(&mut self) -> Result<u32, String> {
        let mut res = 0u32;
        let mut shift = 0u32;
        for _ in 0..5 {
            let b = self.read_u8()?;
            res |= ((b & 0x7F) as u32) << shift;
            if (b & 0x80) == 0 {
                return Ok(res);
            }
            shift += 7;
        }
        Err("invalid u32 LEB128".into())
    }
    fn read_i32_leb(&mut self) -> Result<i32, String> {
        let mut res = 0i32;
        let mut shift = 0u32;
        for _ in 0..5 {
            let b = self.read_u8()?;
            res |= ((b & 0x7F) as i32) << shift;
            shift += 7;
            if (b & 0x80) == 0 {
                if shift < 32 && (b & 0x40) != 0 {
                    res |= !0i32 << shift;
                }
                return Ok(res);
            }
        }
        Err("invalid i32 LEB128".into())
    }
    fn read_u64_leb(&mut self) -> Result<u64, String> {
        let mut res = 0u64;
        let mut shift = 0u32;
        for _ in 0..10 {
            let b = self.read_u8()?;
            res |= ((b & 0x7F) as u64) << shift;
            if (b & 0x80) == 0 {
                return Ok(res);
            }
            shift += 7;
        }
        Err("invalid u64 LEB128".into())
    }
        fn read_i64_leb(&mut self) -> Result<i64, String> {
        let mut res = 0i64;
        let mut shift = 0u32;
        for _ in 0..10 {
            let b = self.read_u8()?;
            res |= ((b & 0x7F) as i64) << shift;
            shift += 7;
            if (b & 0x80) == 0 {
                if shift < 64 && (b & 0x40) != 0 {
                    res |= !0i64 << shift;
                }
                return Ok(res);
            }
        }
        Err("invalid i64 LEB128".into())
    }
}

#[derive(Debug, Clone, Copy)]
enum BlockKind {
    Function,
    Block,
    Loop,
    If { else_label: Option<Label> },
}

#[derive(Debug, Clone, Copy)]
struct ControlFrame {
    kind: BlockKind,
    start_label: Label,
    end_label: Label,
    stack_height: usize,
    param_count: usize,
    result_count: usize,
    parent_unreachable: bool,
    try_depth: usize,
    is_try_table: bool,
}

struct ExnPadInfo {
    pad_label: Label,
    kind: u8,
    tag_idx: u32,
    target_frame: ControlFrame,
    outer_try_depth: usize,
}

impl ControlFrame {
    fn branch_arity(&self) -> usize {
        match self.kind {
            BlockKind::Loop => self.param_count,
            _ => self.result_count,
        }
    }
}

/// Compile a single function in `module` using the Tier-1 single-pass baseline JIT.
pub fn make_vmctx_wrapper(target_ptr: usize, vmctx_ptr: usize) -> Result<ExecutableCode, String> {
    let mut a = Assembler::new();
    a.push(Gpr::R12);
    a.push(Gpr::R14);
    a.push(Gpr::R15);
    a.mov_ri64(Gpr::R12, vmctx_ptr as u64);
    #[cfg(target_pointer_width = "32")]
    {
        a.mov_rm32(Gpr::R14, Gpr::R12, VMContext::OFF_MEM0_BASE);
        a.mov_rm32(Gpr::R15, Gpr::R12, VMContext::OFF_MEM0_LEN);
    }
    #[cfg(target_pointer_width = "64")]
    {
        a.mov_rm64(Gpr::R14, Gpr::R12, VMContext::OFF_MEM0_BASE);
        a.mov_rm64(Gpr::R15, Gpr::R12, VMContext::OFF_MEM0_LEN);
    }
    a.call_external(target_ptr);
    a.pop(Gpr::R15);
    a.pop(Gpr::R14);
    a.pop(Gpr::R12);
    a.ret();
    a.finalize();
    ExecutableCode::allocate_and_seal(&a.code, &a.traps, &a.relocs)
}

pub fn compile_function(
    wasm: &[u8],
    module: &ModuleInfo,
    func_idx: FuncIdx,
    opts: CompileOptions,
) -> Result<CompiledFunction, String> {
    let local_func_idx = func_idx
        .0
        .checked_sub(module.num_imported_funcs)
        .ok_or_else(|| "cannot compile imported function directly".to_string())?
        as usize;
    let body_span = module
        .bodies
        .get(local_func_idx)
        .ok_or_else(|| format!("missing body for func {}", func_idx.0))?;
    let ftype = module
        .func_type_of(func_idx)
        .ok_or_else(|| format!("missing type for func {}", func_idx.0))?;

    let body_bytes = &wasm[body_span.offset as usize..(body_span.offset + body_span.len) as usize];
    let mut r = BodyReader::new(body_bytes);

    // Parse local declarations
    let mut locals: Vec<ValType> = ftype.params.clone();
    let local_groups = r.read_u32_leb()?;
    for _ in 0..local_groups {
        let count = r.read_u32_leb()?;
        let vt_byte = r.read_u8()?;
        let vt = match vt_byte {
            0x7F => ValType::I32,
            0x7E => ValType::I64,
            0x7D => ValType::F32,
            0x7C => ValType::F64,
            0x7B => ValType::V128,
            0x70 | 0x72 => ValType::FuncRef,
            0x6F | 0x6E | 0x6D | 0x6C | 0x6B | 0x6A | 0x69 | 0x71 | 0x73 | 0x74 => ValType::ExternRef,
            0x63 | 0x64 => {
                let _ = r.read_i64_leb()?;
                ValType::FuncRef
            }
            other => return Err(format!("unsupported local valtype 0x{:02X}", other)),
        };
        for _ in 0..count {
            locals.push(vt);
        }
    }

    // Resolve direct JIT intrinsic imports (`env::utf8_validate`, `bench::start`, `bench::end`)
    let mut utf8_validate_import: Option<u32> = None;
    let mut bench_start_import: Option<u32> = None;
    let mut bench_end_import: Option<u32> = None;
    let mut imp_fi = 0u32;
    for imp in &module.imports {
        if let ImportKind::Func(_) = imp.kind {
            let mname = module.name(imp.module);
            let fname = module.name(imp.field);
            if mname == "env" && fname == "utf8_validate" {
                utf8_validate_import = Some(imp_fi);
            } else if mname == "bench" && fname == "start" {
                bench_start_import = Some(imp_fi);
            } else if mname == "bench" && fname == "end" {
                bench_end_import = Some(imp_fi);
            }
            imp_fi += 1;
        }
    }

    let mut a = Assembler::new();
    let mut callees: Vec<u32> = Vec::new();
    let mut indirect_type_hashes: Vec<u64> = Vec::new();
    let num_locals = locals.len();
    let mut local_offs: Vec<i32> = Vec::with_capacity(num_locals);
    let mut cur_off: i32 = 8;
    for &vt in &locals {
        if vt == ValType::V128 {
            cur_off += 16;
            local_offs.push(-cur_off);
        } else {
            cur_off += 8;
            local_offs.push(-cur_off);
        }
    }
    let frame_size = ((cur_off + 15) & !15) as i32;
    let local_off = |idx: u32| -> i32 { local_offs[idx as usize] };

    // Prologue
    a.push(Gpr::Rbp);
    a.mov_rr64(Gpr::Rbp, Gpr::Rsp);
    a.push(Gpr::Rbx);
    if frame_size > 8 {
        a.sub_ri64(Gpr::Rsp, frame_size - 8);
    }

    if opts.poison_upper_bits {
        a.mov_ri64(Gpr::R11, 0xDEAD_BEEF_0000_0000u64);
    }

    let mut arg_slot: usize = 0;
    for (k, &pt) in ftype.params.iter().enumerate() {
        let off = local_off(k as u32);
        let load_slot = |a: &mut Assembler, slot: usize, poison_i32: bool| {
            match slot {
                0 => a.mov_rr64(Gpr::Rax, Gpr::Rdi),
                1 => a.mov_rr64(Gpr::Rax, Gpr::Rsi),
                s => a.mov_rm64(Gpr::Rax, Gpr::Rbp, 16 + ((s - 2) as i32) * 8),
            }
            if poison_i32 {
                a.or_rr64(Gpr::Rax, Gpr::R11);
            }
        };
        if pt == ValType::V128 {
            load_slot(&mut a, arg_slot, false);
            a.mov_mr64(Gpr::Rbp, off, Gpr::Rax);
            load_slot(&mut a, arg_slot + 1, false);
            a.mov_mr64(Gpr::Rbp, off + 8, Gpr::Rax);
            arg_slot += 2;
        } else {
            load_slot(&mut a, arg_slot, opts.poison_upper_bits && pt == ValType::I32);
            a.mov_mr64(Gpr::Rbp, off, Gpr::Rax);
            arg_slot += 1;
        }
    }
    if num_locals > ftype.params.len() {
        a.xor_rr32(Gpr::Rax, Gpr::Rax);
        for i in ftype.params.len()..num_locals {
            let off = local_off(i as u32);
            if matches!(locals[i], ValType::FuncRef | ValType::ExternRef) {
                a.mov_ri64(Gpr::Rcx, u64::MAX);
                a.mov_mr64(Gpr::Rbp, off, Gpr::Rcx);
            } else {
                a.mov_mr64(Gpr::Rbp, off, Gpr::Rax);
                if locals[i] == ValType::V128 {
                    a.mov_mr64(Gpr::Rbp, off + 8, Gpr::Rax);
                }
            }
        }
    }

    let fn_end = a.create_label();
    let fn_start = a.create_label();
    a.bind_label(fn_start);
    if ftype.results.len() >= 2 && ftype.results.iter().any(|v| *v == ValType::V128) {
        return Err("multi-value function results >2 not supported".into());
    }
    let mut ctrl: Vec<ControlFrame> = vec![ControlFrame {
        kind: BlockKind::Function,
        start_label: fn_start,
        end_label: fn_end,
        stack_height: 0,
        param_count: 0,
        result_count: ftype.results.iter().map(|v| if *v == ValType::V128 { 2 } else { 1 }).sum(),
        parent_unreachable: false,
        try_depth: 0,
        is_try_table: false,
    }];
    let mut stack_height: usize = 0;
    let mut unreachable_code = false;
    let mut try_depth: usize = 0;
    let mut exn_pads: Vec<ExnPadInfo> = Vec::new();

    let parse_block_sig = |r: &mut BodyReader<'_>, module: &ModuleInfo| -> Result<(usize, usize), String> {
        let bt = r.read_i64_leb()?;
        if bt == -64 {
            Ok((0, 0))
        } else if matches!(bt, -1 | -2 | -3 | -4 | -22..=-13) {
            Ok((0, 1))
        } else if bt == -23 || bt == -12 {
            Ok((0, 1))
        } else if bt == -28 || bt == -29 {
            let _ht = r.read_i64_leb()?;
            Ok((0, 1))
        } else if bt == -5 {
            Ok((0, 2))
        } else if bt >= 0 {
            let t = module
                .types
                .get(bt as usize)
                .ok_or_else(|| format!("invalid block type index {}", bt))?;
            let pc: usize = t.params.iter().map(|v| if *v == ValType::V128 { 2 } else { 1 }).sum();
            let rc: usize = t.results.iter().map(|v| if *v == ValType::V128 { 2 } else { 1 }).sum();
            Ok((pc, rc))
        } else {
            Err(format!("unsupported block type {}", bt))
        }
    };

    let emit_unwind_and_jmp = |a: &mut Assembler, target_frame: &ControlFrame, cur_try_depth: usize| {
        if cur_try_depth > target_frame.try_depth {
            a.mov_ri32(Gpr::Rdi, (cur_try_depth - target_frame.try_depth) as i32);
            a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
            a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
            a.call_external(wasm_x32_exn_pop_n as *const () as usize);
            a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
        }
        let target_label = match target_frame.kind {
            BlockKind::Loop => target_frame.start_label,
            _ => target_frame.end_label,
        };
        let arity = target_frame.branch_arity();
        let target_off = frame_size + (target_frame.stack_height as i32) * 8;
        if arity == 0 {
            a.mov_rr64(Gpr::Rsp, Gpr::Rbp);
            if target_off > 0 {
                a.sub_ri64(Gpr::Rsp, target_off);
            }
        } else if arity == 1 {
            a.pop(Gpr::Rax);
            a.mov_rr64(Gpr::Rsp, Gpr::Rbp);
            if target_off > 0 {
                a.sub_ri64(Gpr::Rsp, target_off);
            }
            a.push(Gpr::Rax);
        } else {
            let new_off = target_off + (arity as i32) * 8;
            a.mov_rr64(Gpr::R11, Gpr::Rbp);
            if new_off > 0 {
                a.sub_ri64(Gpr::R11, new_off);
            }
            for i in (0..arity).rev() {
                a.mov_rm64(Gpr::Rax, Gpr::Rsp, (i as i32) * 8);
                a.mov_mr64(Gpr::R11, (i as i32) * 8, Gpr::Rax);
            }
            a.mov_rr64(Gpr::Rsp, Gpr::R11);
        }
        a.jmp(target_label);
    };
    let trap_oob = a.create_label();
    let mut need_oob_stub = false;
    let trap_overflow = a.create_label();
    let mut need_overflow_stub = false;
    let trap_indirect = a.create_label();
    let mut need_indirect_stub = false;
    // Helper: 64-bit exact bounds check for [r11 (zero-extended) + offset .. + size] <= r15.
    // Returns effective disp32 (0 if offset > i32::MAX, having added offset into r11).
    let is_mem64 = module.memories.first().map(|m| m.is_memory64).unwrap_or(false);
    let mem_is_64 = |midx: u32| -> bool {
        module.memories.get(midx as usize).map(|m| m.is_memory64).unwrap_or(false)
    };
    let read_mem_offset = |r: &mut BodyReader<'_>| -> Result<u64, String> {
        if is_mem64 {
            r.read_u64_leb()
        } else {
            Ok(r.read_u32_leb()? as u64)
        }
    };
    let read_memarg = |r: &mut BodyReader<'_>| -> Result<(u32, u64), String> {
        let align = r.read_u32_leb()?;
        let midx = if (align & 0x40) != 0 { r.read_u32_leb()? } else { 0 };
        let off = if mem_is_64(midx) { r.read_u64_leb()? } else { r.read_u32_leb()? as u64 };
        Ok((midx, off))
    };
    let emit_select_mem = |a: &mut Assembler, midx: u32| {
        if midx != 0 {
            a.sub_ri64(Gpr::Rsp, 8);
            a.mov_rr64(Gpr::Rdx, Gpr::Rsp);
            a.mov_ri32(Gpr::Rsi, midx as i32);
            a.mov_rr64(Gpr::Rdi, Gpr::R12);
            a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
            a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
            a.call_external(wasm_x32_memory_base_len as *const () as usize);
            a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
            a.mov_rr64(Gpr::R14, Gpr::Rax);
            a.pop(Gpr::R15);
            #[cfg(target_pointer_width = "32")]
            {
                a.mov_rr32(Gpr::R14, Gpr::R14);
                a.mov_rr32(Gpr::R15, Gpr::R15);
            }
        }
    };
    let emit_restore_mem0 = |a: &mut Assembler, midx: u32| {
        if midx != 0 {
            #[cfg(target_pointer_width = "32")]
            {
                a.mov_rm32(Gpr::R14, Gpr::R12, VMContext::OFF_MEM0_BASE);
                a.mov_rm32(Gpr::R15, Gpr::R12, VMContext::OFF_MEM0_LEN);
            }
            #[cfg(target_pointer_width = "64")]
            {
                a.mov_rm64(Gpr::R14, Gpr::R12, VMContext::OFF_MEM0_BASE);
                a.mov_rm64(Gpr::R15, Gpr::R12, VMContext::OFF_MEM0_LEN);
            }
        }
    };
    let emit_mem_check = |a: &mut Assembler, offset: u64, size: u64, need_oob: &mut bool| -> i32 {
        if !is_mem64 {
            a.mov_rr32(Gpr::R11, Gpr::R11);
        }
        let Some(end_off) = offset.checked_add(size) else {
            a.jmp(trap_oob);
            *need_oob = true;
            return 0;
        };
        a.mov_ri64(Gpr::Rdx, end_off);
        a.add_rr64(Gpr::Rdx, Gpr::R11);
        if is_mem64 {
            a.jcc(Cond::B, trap_oob);
        }
        a.cmp_rr64(Gpr::Rdx, Gpr::R15);
        a.jcc(Cond::A, trap_oob);
        *need_oob = true;
        if offset <= (i32::MAX as u64) - 16 {
            offset as i32
        } else {
            a.mov_ri64(Gpr::Rdx, offset);
            a.add_rr64(Gpr::R11, Gpr::Rdx);
            0
        }
    };
    
    let emit_unary_helper = |a: &mut Assembler, helper: usize| {
        a.pop(Gpr::Rdi);
        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0); // and rsp, -16
        a.call_external(helper);
        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
        a.push(Gpr::Rax);
    };
    let emit_checked_trunc_u = |a: &mut Assembler, check_fn: usize, do_fn: usize, need_ovf: &mut bool| {
        a.pop(Gpr::Rdi);
        a.push(Gpr::Rdi);
        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
        a.call_external(check_fn);
        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
        a.test_rr32(Gpr::Rax, Gpr::Rax);
        a.jcc(Cond::E, trap_overflow);
        *need_ovf = true;
        a.pop(Gpr::Rdi);
        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
        a.call_external(do_fn);
        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
        a.push(Gpr::Rax);
    };

    let mut last_was_v128 = false;
    let mut prev_was_v128 = false;

    while r.remaining() > 0 {
        let op = r.read_u8()?;
        if unreachable_code {
            match op {
                0x02 | 0x03 | 0x04 => {
                    let (pc, rc) = parse_block_sig(&mut r, module)?;
                    let s = a.create_label();
                    let e = a.create_label();
                    let kind = match op {
                        0x02 => BlockKind::Block,
                        0x03 => BlockKind::Loop,
                        _ => BlockKind::If { else_label: None },
                    };
                    ctrl.push(ControlFrame {
                        kind,
                        start_label: s,
                        end_label: e,
                        stack_height,
                        param_count: pc,
                        result_count: rc,
                        parent_unreachable: true,
                        try_depth,
                        is_try_table: false,
                    });
                }
                0x1F => {
                    let (pc, rc) = parse_block_sig(&mut r, module)?;
                    let n_clauses = r.read_u32_leb()?;
                    for _ in 0..n_clauses {
                        let kind = r.read_u8()?;
                        match kind {
                            0 | 1 => { let _ = r.read_u32_leb()?; let _ = r.read_u32_leb()?; }
                            2 | 3 => { let _ = r.read_u32_leb()?; }
                            other => return Err(format!("invalid try_table catch kind {}", other)),
                        }
                    }
                    let s = a.create_label();
                    let e = a.create_label();
                    ctrl.push(ControlFrame {
                        kind: BlockKind::Block,
                        start_label: s,
                        end_label: e,
                        stack_height,
                        param_count: pc,
                        result_count: rc,
                        parent_unreachable: true,
                        try_depth,
                        is_try_table: false,
                    });
                }
                0x05 => {
                    if let Some(frame) = ctrl.last_mut() {
                        if !frame.parent_unreachable {
                            if let BlockKind::If { else_label } = &mut frame.kind {
                                if let Some(el) = else_label.take() {
                                    a.bind_label(el);
                                }
                            }
                            stack_height = frame.stack_height + frame.param_count;
                            unreachable_code = false;
                        }
                    }
                }
                0x0B => {
                    if let Some(frame) = ctrl.pop() {
                        if !frame.parent_unreachable {
                            if frame.is_try_table {
                                a.mov_ri32(Gpr::Rdi, 1);
                                a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                                a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                                a.call_external(wasm_x32_exn_pop_n as *const () as usize);
                                a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                                try_depth = try_depth.saturating_sub(1);
                            }
                            if let BlockKind::If { else_label: Some(el) } = frame.kind {
                                a.bind_label(el);
                            }
                            a.bind_label(frame.end_label);
                            stack_height = frame.stack_height + frame.result_count;
                            unreachable_code = false;
                        }
                    }
                }
                0x0C | 0x0D | 0x10 | 0x12 | 0x14 | 0x15 | 0x20..=0x26 | 0x3F | 0x40 => { let _ = r.read_u32_leb()?; }
                0x11 | 0x13 => { let _ = r.read_u32_leb()?; let _ = r.read_u32_leb()?; }
                0x0E => {
                    let count = r.read_u32_leb()?;
                    for _ in 0..=count { let _ = r.read_u32_leb()?; }
                }
                0x1C => {
                    let n = r.read_u32_leb()?;
                    for _ in 0..n { let _ = r.read_u8()?; }
                }
                0xD0 => { let _ = r.read_i64_leb()?; }
                0xD1 | 0xD3 | 0xD4 => {}
                0xD5 | 0xD6 => { let _ = r.read_u32_leb()?; }
                0xD2 => { let _ = r.read_u32_leb()?; }
                0x28..=0x3E => {
                    let _ = read_memarg(&mut r)?;
                }
            0x41 => { let _ = r.read_i32_leb()?; }
                0x42 => { let _ = r.read_i64_leb()?; }
                0x43 => { let _ = r.read_bytes(4)?; }
                0x44 => { let _ = r.read_bytes(8)?; }
                0x00 | 0x01 | 0x0A | 0x0F | 0x1A | 0x1B | 0x45..=0xC4 => {}
                0x08 => { let _ = r.read_u32_leb()?; }
                0xFB => {
                    let sub = r.read_u32_leb()?;
                    match sub {
                        0 | 1 | 6 | 7 | 11 | 12 | 13 | 14 | 16 => { let _ = r.read_u32_leb()?; }
                        2 | 3 | 4 | 5 | 8 | 9 | 10 | 17 | 18 | 19 => { let _ = r.read_u32_leb()?; let _ = r.read_u32_leb()?; }
                        15 | 26..=30 => {}
                        20..=23 => { let _ = r.read_i64_leb()?; }
                        24 | 25 => {
                            let _flags = r.read_u8()?;
                            let _depth = r.read_u32_leb()?;
                            let _src_ht = r.read_i64_leb()?;
                            let _dst_ht = r.read_i64_leb()?;
                        }
                        _ => return Err(format!("unsupported 0xFB GC sub-opcode {}", sub)),
                    }
                }
                0xFC => {
                    let sub = r.read_u32_leb()?;
                    match sub {
                        0..=7 => {}
                        8 | 10 | 12 | 14 => { let _ = r.read_u32_leb()?; let _ = r.read_u32_leb()?; }
                        9 | 11 | 13 | 15 | 16 | 17 => { let _ = r.read_u32_leb()?; }
                        _ => return Err(format!("unsupported 0xFC sub-opcode {}", sub)),
                    }
                }
                0xFD => {
                    let simd_op = r.read_u32_leb()?;
                    match simd_op {
                        0..=11 | 92 | 93 => { let _ = r.read_u32_leb()?; let _ = read_mem_offset(&mut r)?; }
                        84..=91 => { let _ = r.read_u32_leb()?; let _ = read_mem_offset(&mut r)?; let _ = r.read_u8()?; }
                        12 | 13 => { let _ = r.read_bytes(16)?; }
                        15..=20 | 82 | 261..=268 | 275 => {}
                        21..=34 => { let _ = r.read_u8()?; }
                        op if simd::is_supported_unop(op) || simd::is_supported_binop(op) || simd::is_supported_shift(op) || simd::is_supported_v128_to_i32(op) => {}
                        other => return Err(format!("unsupported simd128 opcode 0xFD {}", other)),
                    }
                }
                other => return Err(format!("unsupported Wasm opcode 0x{:02X}", other)),
            }
            continue;
        }
        match op {
            0x00 => {
                // unreachable
                a.ud2(TrapCode::Unreachable);
                unreachable_code = true;
            }
            0x01 => {
                // nop
            }
            0x02 => {
                // block
                let (pc, rc) = parse_block_sig(&mut r, module)?;
                let s = a.create_label();
                let e = a.create_label();
                a.bind_label(s);
                ctrl.push(ControlFrame {
                    kind: BlockKind::Block,
                    start_label: s,
                    end_label: e,
                    stack_height: stack_height.saturating_sub(pc),
                    param_count: pc,
                    result_count: rc,
                    parent_unreachable: false,
                    try_depth,
                    is_try_table: false,
                });
            }
            0x03 => {
                // loop
                let (pc, rc) = parse_block_sig(&mut r, module)?;
                let s = a.create_label();
                let e = a.create_label();
                a.bind_label(s);
                ctrl.push(ControlFrame {
                    kind: BlockKind::Loop,
                    start_label: s,
                    end_label: e,
                    stack_height: stack_height.saturating_sub(pc),
                    param_count: pc,
                    result_count: rc,
                    parent_unreachable: false,
                    try_depth,
                    is_try_table: false,
                });
            }
            0x04 => {
                // if
                let (pc, rc) = parse_block_sig(&mut r, module)?;
                let s = a.create_label();
                let else_l = a.create_label();
                let e = a.create_label();
                a.pop(Gpr::Rax);
                stack_height = stack_height.saturating_sub(1);
                a.test_rr32(Gpr::Rax, Gpr::Rax);
                a.jcc(Cond::E, else_l);
                a.bind_label(s);
                ctrl.push(ControlFrame {
                    kind: BlockKind::If {
                        else_label: Some(else_l),
                    },
                    start_label: s,
                    end_label: e,
                    stack_height: stack_height.saturating_sub(pc),
                    param_count: pc,
                    result_count: rc,
                    parent_unreachable: false,
                    try_depth,
                    is_try_table: false,
                });
            }
            0x05 => {
                // else
                if let Some(frame) = ctrl.last_mut() {
                    a.jmp(frame.end_label);
                    if let BlockKind::If { else_label } = &mut frame.kind {
                        if let Some(el) = else_label.take() {
                            a.bind_label(el);
                        }
                    }
                    stack_height = frame.stack_height + frame.param_count;
                }
            }
            0x0B => {
                // end
                if let Some(frame) = ctrl.pop() {
                    if frame.is_try_table {
                        a.mov_ri32(Gpr::Rdi, 1);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(wasm_x32_exn_pop_n as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        try_depth = try_depth.saturating_sub(1);
                    }
                    if let BlockKind::If {
                        else_label: Some(el),
                    } = frame.kind
                    {
                        a.bind_label(el);
                    }
                    a.bind_label(frame.end_label);
                    stack_height = frame.stack_height + frame.result_count;
                }
            }
            0x0C => {
                // br depth
                let depth = r.read_u32_leb()? as usize;
                let idx = ctrl.len().saturating_sub(1 + depth);
                let target_frame = ctrl[idx];
                emit_unwind_and_jmp(&mut a, &target_frame, try_depth);
                unreachable_code = true;
            }
            0x0D => {
                // br_if depth
                let depth = r.read_u32_leb()? as usize;
                let idx = ctrl.len().saturating_sub(1 + depth);
                let target_frame = ctrl[idx];
                let skip_l = a.create_label();
                a.pop(Gpr::Rdx);
                stack_height = stack_height.saturating_sub(1);
                a.test_rr32(Gpr::Rdx, Gpr::Rdx);
                a.jcc(Cond::E, skip_l);
                emit_unwind_and_jmp(&mut a, &target_frame, try_depth);
                a.bind_label(skip_l);
            }
            0x08 => {
                // throw tag_idx
                let tag_idx = r.read_u32_leb()?;
                let n_words: usize = module.tag_type_of(tag_idx)
                    .map(|ft| ft.params.iter().map(|v| if *v == ValType::V128 { 2 } else { 1 }).sum())
                    .unwrap_or(0);
                a.mov_rr64(Gpr::Rdx, Gpr::Rsp); // vals_ptr
                a.mov_ri32(Gpr::Rcx, n_words as i32);
                a.mov_ri32(Gpr::Rsi, tag_idx as i32);
                a.mov_rr64(Gpr::Rdi, Gpr::R12);
                a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                a.call_external(wasm_x32_throw as *const () as usize);
                a.ud2(TrapCode::Unreachable);
                stack_height = stack_height.saturating_sub(n_words);
                unreachable_code = true;
            }
            0x0A => {
                // throw_ref
                a.pop(Gpr::Rdi);
                stack_height = stack_height.saturating_sub(1);
                a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                a.call_external(wasm_x32_throw_ref as *const () as usize);
                a.ud2(TrapCode::Unreachable);
                unreachable_code = true;
            }
            0x1F => {
                // try_table blocktype vec(catch) ... end
                let (pc, rc) = parse_block_sig(&mut r, module)?;
                let n_clauses = r.read_u32_leb()? as usize;
                let mut clauses_meta: Vec<(u8, u32, Label)> = Vec::with_capacity(n_clauses);
                for _ in 0..n_clauses {
                    let kind = r.read_u8()?;
                    let (tag_idx, label_idx) = match kind {
                        0 | 1 => (r.read_u32_leb()?, r.read_u32_leb()? as usize),
                        2 | 3 => (0u32, r.read_u32_leb()? as usize),
                        other => return Err(format!("invalid try_table catch kind {}", other)),
                    };
                    let tidx = ctrl.len().saturating_sub(1 + label_idx);
                    let target_frame = ctrl[tidx];
                    let pad_label = a.create_label();
                    exn_pads.push(ExnPadInfo {
                        pad_label,
                        kind,
                        tag_idx,
                        target_frame,
                        outer_try_depth: try_depth,
                    });
                    clauses_meta.push((kind, tag_idx, pad_label));
                }
                if n_clauses > 0 {
                    a.mov_rr64(Gpr::R11, Gpr::Rsp); // rsp_at_try
                    a.push(Gpr::R11);
                    a.push(Gpr::R15);
                    a.push(Gpr::R14);
                    a.push(Gpr::R13);
                    a.push(Gpr::R12);
                    a.push(Gpr::Rbp);
                    a.mov_rm64(Gpr::Rax, Gpr::Rbp, -8);
                    a.push(Gpr::Rax);
                    a.mov_rr64(Gpr::Rcx, Gpr::Rsp); // saved_regs_ptr
                    for &(kind, tag_idx, pad_label) in clauses_meta.iter().rev() {
                        a.lea_label(Gpr::Rax, pad_label);
                        a.push(Gpr::Rax);
                        let meta: u64 = (kind as u64) | ((tag_idx as u64) << 32);
                        a.mov_ri64(Gpr::Rax, meta);
                        a.push(Gpr::Rax);
                    }
                    a.mov_rr64(Gpr::Rsi, Gpr::Rsp); // clauses_ptr
                    a.mov_ri32(Gpr::Rdx, n_clauses as i32);
                    a.mov_rr64(Gpr::Rdi, Gpr::R12);
                    a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                    a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                    a.call_external(wasm_x32_exn_push as *const () as usize);
                    a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                    a.add_ri64(Gpr::Rsp, ((7 + n_clauses * 2) * 8) as i32);
                    try_depth += 1;
                }
                let s = a.create_label();
                let e = a.create_label();
                a.bind_label(s);
                ctrl.push(ControlFrame {
                    kind: BlockKind::Block,
                    start_label: s,
                    end_label: e,
                    stack_height: stack_height.saturating_sub(pc),
                    param_count: pc,
                    result_count: rc,
                    parent_unreachable: false,
                    try_depth,
                    is_try_table: n_clauses > 0,
                });
            }
            0x0F => {
                if try_depth > 0 && ftype.results.first() == Some(&ValType::V128) {
                    a.mov_ri32(Gpr::Rdi, try_depth as i32);
                    a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                    a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                    a.call_external(wasm_x32_exn_pop_n as *const () as usize);
                    a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                }
                if ftype.results.first() == Some(&ValType::V128) {
                    a.pop(Gpr::Rax);
                    a.pop(Gpr::Rdx);
                    a.mov_rr64(Gpr::Rsp, Gpr::Rbp);
                    if frame_size > 0 { a.sub_ri64(Gpr::Rsp, frame_size); }
                    a.push(Gpr::Rdx);
                    a.push(Gpr::Rax);
                    a.jmp(fn_end);
                } else {
                    let fn_frame = ctrl[0];
                    emit_unwind_and_jmp(&mut a, &fn_frame, try_depth);
                }
                unreachable_code = true;
            }
            0x10 => {
                // call func_idx — direct JIT intrinsic fast path for env::utf8_validate!
                let target_fn = r.read_u32_leb()?;
                if Some(target_fn) == utf8_validate_import {
                    // Pop (len, ptr) from Wasm stack
                    a.pop(Gpr::Rsi); // len
                    a.pop(Gpr::Rdi); // ptr
                    // Explicit 64-bit bounds check BEFORE entering C++ simdutf:
                    //   eax = zero_ext(ptr), edx = zero_ext(len), rdx = rax + rdx
                    //   cmp rdx, r15; ja .trap_oob
                    a.mov_rr32(Gpr::Rax, Gpr::Rdi);
                    a.mov_rr32(Gpr::Rdx, Gpr::Rsi);
                    a.add_rr64(Gpr::Rdx, Gpr::Rax);
                    a.cmp_rr64(Gpr::Rdx, Gpr::R15);
                    a.jcc(Cond::A, trap_oob);
                    need_oob_stub = true;
                    // arg0: rdi = [r14 + rax], arg1: esi = zero_ext(len)
                    a.lea_idx(Gpr::Rdi, Gpr::R14, Gpr::Rax, 0);
                    a.mov_rr32(Gpr::Rsi, Gpr::Rsi);
                    if a.used_vex {
                        a.vzeroupper();
                    }
                    // Direct call to x32_simdutf_validate_utf8 (r12/r14/r15 callee-saved!)
                    a.call_external(x32_simdutf_validate_utf8 as *const () as usize);
                    // Zero-extend bool in al -> eax and push result
                    a.mov_ri32(Gpr::R11, 1);
                    a.and_rr32(Gpr::Rax, Gpr::R11);
                    a.push(Gpr::Rax);
                    stack_height = stack_height.saturating_sub(1);
                } else if Some(target_fn) == bench_start_import {
                    if a.used_vex {
                        a.vzeroupper();
                    }
                    a.call_external(wasm_x32_bench_start_trampoline as *const () as usize);
                } else if Some(target_fn) == bench_end_import {
                    if a.used_vex {
                        a.vzeroupper();
                    }
                    a.call_external(wasm_x32_bench_end_trampoline as *const () as usize);
                } else if module.func_type_of(FuncIdx(target_fn)).is_some() {
                    let callee_ty = module
                        .func_type_of(FuncIdx(target_fn))
                        .ok_or_else(|| format!("missing callee type for func {}", target_fn))?;
                    if callee_ty.results.len() >= 2 && callee_ty.results.iter().any(|v| matches!(v, ValType::V128)) {
                        return Err(format!("unsupported callee signature for func {}", target_fn));
                    }
                    callees.push(target_fn);
                    let n_slots: usize = callee_ty.params.iter().map(|v| if *v == ValType::V128 { 2 } else { 1 }).sum();
                    let mut slot_offs = vec![0i32; n_slots];
                    let mut si = n_slots;
                    let mut rsp_off = 0i32;
                    for &pt in callee_ty.params.iter().rev() {
                        if pt == ValType::V128 {
                            si -= 2;
                            slot_offs[si] = rsp_off;
                            slot_offs[si + 1] = rsp_off + 8;
                            rsp_off += 16;
                        } else {
                            si -= 1;
                            slot_offs[si] = rsp_off;
                            rsp_off += 8;
                        }
                    }
                    if n_slots == 1 {
                        a.mov_rm64(Gpr::Rdi, Gpr::Rsp, slot_offs[0]);
                    } else if n_slots >= 2 {
                        let extra = n_slots - 2;
                        for (pushed, j) in (2..n_slots).rev().enumerate() {
                            a.mov_rm64(Gpr::Rax, Gpr::Rsp, slot_offs[j] + (pushed as i32) * 8);
                            a.push(Gpr::Rax);
                        }
                        a.mov_rm64(Gpr::Rdi, Gpr::Rsp, slot_offs[0] + (extra as i32) * 8);
                        a.mov_rm64(Gpr::Rsi, Gpr::Rsp, slot_offs[1] + (extra as i32) * 8);
                    }
                    #[cfg(target_pointer_width = "32")]
                    {
                        a.mov_rm32(Gpr::R11, Gpr::R12, VMContext::OFF_FUNC_REFS_PTR);
                        a.mov_rm32(Gpr::R11, Gpr::R11, (target_fn as i32) * 4);
                    }
                    #[cfg(target_pointer_width = "64")]
                    {
                        a.mov_rm64(Gpr::R11, Gpr::R12, VMContext::OFF_FUNC_REFS_PTR);
                        a.mov_rm64(Gpr::R11, Gpr::R11, (target_fn as i32) * 8);
                    }
                    a.call_reg(Gpr::R11);
                    if n_slots > 0 {
                        let pop_words = n_slots + n_slots.saturating_sub(2);
                        a.add_ri64(Gpr::Rsp, (pop_words * 8) as i32);
                    }
                    let n_ret_slots: usize = if callee_ty.results.first() == Some(&ValType::V128) {
                        a.push(Gpr::Rdx);
                        a.push(Gpr::Rax);
                        2
                    } else if callee_ty.results.len() > 4 {
                        let nr = callee_ty.results.len();
                        a.sub_ri64(Gpr::Rsp, (nr * 8) as i32);
                        a.mov_rr64(Gpr::Rdi, Gpr::Rsp);
                        a.mov_ri32(Gpr::Rsi, nr as i32);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(wasm_x32_multi_ret_load as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        nr
                    } else {
                        let ret_regs = [Gpr::Rax, Gpr::Rdx, Gpr::Rcx, Gpr::R8];
                        for &reg in &ret_regs[..callee_ty.results.len()] {
                            a.push(reg);
                        }
                        callee_ty.results.len()
                    };
                    stack_height = stack_height.saturating_sub(n_slots) + n_ret_slots;
                } else {
                    return Err(format!("unsupported direct call target {}", target_fn));
                }
            }
            0x12 => {
                // return_call func_idx
                if try_depth > 0 {
                    a.mov_ri32(Gpr::Rdi, try_depth as i32);
                    a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                    a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                    a.call_external(wasm_x32_exn_pop_n as *const () as usize);
                    a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                }
                // (tail-call proposal)
                let target_fn = r.read_u32_leb()?;
                let callee_ty = module
                    .func_type_of(FuncIdx(target_fn))
                    .ok_or_else(|| format!("missing callee type for return_call {}", target_fn))?;
                if callee_ty.results.len() > 4
                    || callee_ty.params.iter().any(|v| matches!(v, ValType::V128))
                    || callee_ty.results.iter().any(|v| matches!(v, ValType::V128))
                {
                    return Err(format!("unsupported return_call signature for func {}", target_fn));
                }
                callees.push(target_fn);
                let n = callee_ty.params.len();
                if n == 1 {
                    a.pop(Gpr::Rdi);
                } else if n == 2 {
                    a.pop(Gpr::Rsi);
                    a.pop(Gpr::Rdi);
                } else if n > 2 {
                    a.mov_rm64(Gpr::Rdi, Gpr::Rsp, ((n - 1) * 8) as i32);
                    a.mov_rm64(Gpr::Rsi, Gpr::Rsp, ((n - 2) * 8) as i32);
                    for j in 0..(n - 2) {
                        a.mov_rm64(Gpr::Rax, Gpr::Rsp, (2 * j * 8) as i32);
                        a.push(Gpr::Rax);
                    }
                }
                #[cfg(target_pointer_width = "32")]
                {
                    a.mov_rm32(Gpr::R11, Gpr::R12, VMContext::OFF_FUNC_REFS_PTR);
                    a.mov_rm32(Gpr::R11, Gpr::R11, (target_fn as i32) * 4);
                }
                #[cfg(target_pointer_width = "64")]
                {
                    a.mov_rm64(Gpr::R11, Gpr::R12, VMContext::OFF_FUNC_REFS_PTR);
                    a.mov_rm64(Gpr::R11, Gpr::R11, (target_fn as i32) * 8);
                }
                if n <= 2 {
                    a.mov_rm64(Gpr::Rbx, Gpr::Rbp, -8);
                    a.mov_rr64(Gpr::Rsp, Gpr::Rbp);
                    a.pop(Gpr::Rbp);
                    a.jmp_reg(Gpr::R11);
                } else {
                    a.call_reg(Gpr::R11);
                    a.add_ri64(Gpr::Rsp, ((2 * n - 2) * 8) as i32);
                    let ret_regs = [Gpr::Rax, Gpr::Rdx, Gpr::Rcx, Gpr::R8];
                    for &reg in &ret_regs[..callee_ty.results.len()] {
                        a.push(reg);
                    }
                    let fn_frame = ctrl[0];
                    emit_unwind_and_jmp(&mut a, &fn_frame, try_depth);
                }
                unreachable_code = true;
            }
            0x0E => {
                // br_table vec(labelidx) default_labelidx
                let count = r.read_u32_leb()?;
                let mut targets = Vec::with_capacity(count as usize);
                for _ in 0..count {
                    targets.push(r.read_u32_leb()? as usize);
                }
                let default_depth = r.read_u32_leb()? as usize;
                a.pop(Gpr::Rcx);
                stack_height = stack_height.saturating_sub(1);
                for (i, &d) in targets.iter().enumerate() {
                    let next_chk = a.create_label();
                    a.cmp_ri32(Gpr::Rcx, i as i32);
                    a.jcc(Cond::Ne, next_chk);
                    let idx = ctrl.len().saturating_sub(1 + d);
                    let tf = ctrl[idx];
                    emit_unwind_and_jmp(&mut a, &tf, try_depth);
                    a.bind_label(next_chk);
                }
                let def_idx = ctrl.len().saturating_sub(1 + default_depth);
                let def_tf = ctrl[def_idx];
                emit_unwind_and_jmp(&mut a, &def_tf, try_depth);
                unreachable_code = true;
            }
            0x11 => {
                let type_idx = r.read_u32_leb()?;
                let table_idx = r.read_u32_leb()?;
                let callee_ty = module
                    .types
                    .get(type_idx as usize)
                    .ok_or_else(|| format!("invalid call_indirect type {}", type_idx))?;
                if callee_ty.results.len() >= 2 && callee_ty.results.iter().any(|v| matches!(v, ValType::V128)) {
                    return Err(format!("unsupported call_indirect signature type {}", type_idx));
                }
                let type_hash = module.type_hashes.get(type_idx as usize).copied().unwrap_or_else(|| callee_ty.canonical_hash());
                indirect_type_hashes.push(type_hash);
                a.pop(Gpr::Rcx); // elem_idx
                a.mov_ri64(Gpr::Rdx, type_hash);
                a.mov_ri32(Gpr::Rsi, table_idx as i32);
                a.mov_rr64(Gpr::Rdi, Gpr::R12);
                a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                a.call_external(wasm_x32_resolve_call_indirect as *const () as usize);
                a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                a.xor_rr32(Gpr::R11, Gpr::R11);
                a.cmp_rr64(Gpr::Rax, Gpr::R11);
                a.jcc(Cond::E, trap_indirect);
                need_indirect_stub = true;
                a.mov_rr64(Gpr::R10, Gpr::Rax);
                let n_slots: usize = callee_ty.params.iter().map(|v| if *v == ValType::V128 { 2 } else { 1 }).sum();
                let mut slot_offs = vec![0i32; n_slots];
                let mut si = n_slots;
                let mut rsp_off = 0i32;
                for &pt in callee_ty.params.iter().rev() {
                    if pt == ValType::V128 {
                        si -= 2;
                        slot_offs[si] = rsp_off;
                        slot_offs[si + 1] = rsp_off + 8;
                        rsp_off += 16;
                    } else {
                        si -= 1;
                        slot_offs[si] = rsp_off;
                        rsp_off += 8;
                    }
                }
                if n_slots == 1 {
                    a.mov_rm64(Gpr::Rdi, Gpr::Rsp, slot_offs[0]);
                } else if n_slots >= 2 {
                    let extra = n_slots - 2;
                    for (pushed, j) in (2..n_slots).rev().enumerate() {
                        a.mov_rm64(Gpr::Rax, Gpr::Rsp, slot_offs[j] + (pushed as i32) * 8);
                        a.push(Gpr::Rax);
                    }
                    a.mov_rm64(Gpr::Rdi, Gpr::Rsp, slot_offs[0] + (extra as i32) * 8);
                    a.mov_rm64(Gpr::Rsi, Gpr::Rsp, slot_offs[1] + (extra as i32) * 8);
                }
                a.call_reg(Gpr::R10);
                if n_slots > 0 {
                    let pop_words = n_slots + n_slots.saturating_sub(2);
                    a.add_ri64(Gpr::Rsp, (pop_words * 8) as i32);
                }
                let n_ret_slots: usize = if callee_ty.results.first() == Some(&ValType::V128) {
                    a.push(Gpr::Rdx);
                    a.push(Gpr::Rax);
                    2
                } else if callee_ty.results.len() > 4 {
                    let nr = callee_ty.results.len();
                    a.sub_ri64(Gpr::Rsp, (nr * 8) as i32);
                    a.mov_rr64(Gpr::Rdi, Gpr::Rsp);
                    a.mov_ri32(Gpr::Rsi, nr as i32);
                    a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                    a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                    a.call_external(wasm_x32_multi_ret_load as *const () as usize);
                    a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                    nr
                } else {
                    let ret_regs = [Gpr::Rax, Gpr::Rdx, Gpr::Rcx, Gpr::R8];
                    for &reg in &ret_regs[..callee_ty.results.len()] {
                        a.push(reg);
                    }
                    callee_ty.results.len()
                };
                stack_height = stack_height.saturating_sub(n_slots + 1) + n_ret_slots;
            }
            0x13 => {
                // return_call_indirect type_idx table_idx
                if try_depth > 0 {
                    a.mov_ri32(Gpr::Rdi, try_depth as i32);
                    a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                    a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                    a.call_external(wasm_x32_exn_pop_n as *const () as usize);
                    a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                }
                // (tail-call proposal)
                let type_idx = r.read_u32_leb()?;
                let table_idx = r.read_u32_leb()?;
                let callee_ty = module
                    .types
                    .get(type_idx as usize)
                    .ok_or_else(|| format!("invalid return_call_indirect type {}", type_idx))?;
                if callee_ty.results.len() > 4
                    || callee_ty.params.iter().any(|v| matches!(v, ValType::V128))
                    || callee_ty.results.iter().any(|v| matches!(v, ValType::V128))
                {
                    return Err(format!("unsupported return_call_indirect signature type {}", type_idx));
                }
                let type_hash = module.type_hashes.get(type_idx as usize).copied().unwrap_or_else(|| callee_ty.canonical_hash());
                indirect_type_hashes.push(type_hash);
                a.pop(Gpr::Rcx); // elem_idx
                a.mov_ri64(Gpr::Rdx, type_hash);
                a.mov_ri32(Gpr::Rsi, table_idx as i32);
                a.mov_rr64(Gpr::Rdi, Gpr::R12);
                a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                a.call_external(wasm_x32_resolve_call_indirect as *const () as usize);
                a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                a.xor_rr32(Gpr::R11, Gpr::R11);
                a.cmp_rr64(Gpr::Rax, Gpr::R11);
                a.jcc(Cond::E, trap_indirect);
                need_indirect_stub = true;
                a.mov_rr64(Gpr::R10, Gpr::Rax);
                let n = callee_ty.params.len();
                if n == 1 {
                    a.pop(Gpr::Rdi);
                } else if n == 2 {
                    a.pop(Gpr::Rsi);
                    a.pop(Gpr::Rdi);
                } else if n > 2 {
                    a.mov_rm64(Gpr::Rdi, Gpr::Rsp, ((n - 1) * 8) as i32);
                    a.mov_rm64(Gpr::Rsi, Gpr::Rsp, ((n - 2) * 8) as i32);
                    for j in 0..(n - 2) {
                        a.mov_rm64(Gpr::Rax, Gpr::Rsp, (2 * j * 8) as i32);
                        a.push(Gpr::Rax);
                    }
                }
                if n <= 2 {
                    a.mov_rm64(Gpr::Rbx, Gpr::Rbp, -8);
                    a.mov_rr64(Gpr::Rsp, Gpr::Rbp);
                    a.pop(Gpr::Rbp);
                    a.jmp_reg(Gpr::R10);
                } else {
                    a.call_reg(Gpr::R10);
                    a.add_ri64(Gpr::Rsp, ((2 * n - 2) * 8) as i32);
                    let ret_regs = [Gpr::Rax, Gpr::Rdx, Gpr::Rcx, Gpr::R8];
                    for &reg in &ret_regs[..callee_ty.results.len()] {
                        a.push(reg);
                    }
                    let fn_frame = ctrl[0];
                    emit_unwind_and_jmp(&mut a, &fn_frame, try_depth);
                }
                unreachable_code = true;
            }
            0x14 | 0x15 => {
                // call_ref (0x14) / return_call_ref (0x15)
                if op == 0x15 && try_depth > 0 {
                    a.mov_ri32(Gpr::Rdi, try_depth as i32);
                    a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                    a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                    a.call_external(wasm_x32_exn_pop_n as *const () as usize);
                    a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                }
                let type_idx = r.read_u32_leb()?;
                let callee_ty = module
                    .types
                    .get(type_idx as usize)
                    .ok_or_else(|| format!("invalid call_ref type {}", type_idx))?;
                if callee_ty.results.len() > 4
                    || callee_ty.params.iter().any(|v| matches!(v, ValType::V128))
                    || callee_ty.results.iter().any(|v| matches!(v, ValType::V128))
                {
                    return Err(format!("unsupported call_ref signature type {}", type_idx));
                }
                let type_hash = module.type_hashes.get(type_idx as usize).copied().unwrap_or_else(|| callee_ty.canonical_hash());
                indirect_type_hashes.push(type_hash);
                a.pop(Gpr::R10); // func_idx (-1 if null)
                a.cmp_ri32(Gpr::R10, -1);
                a.jcc(Cond::E, trap_indirect);
                need_indirect_stub = true;
                #[cfg(target_pointer_width = "32")]
                {
                    a.mov_rm32(Gpr::R11, Gpr::R12, VMContext::OFF_FUNC_REFS_PTR);
                    a.shl_ri64(Gpr::R10, 2);
                    a.add_rr64(Gpr::R11, Gpr::R10);
                    a.mov_rm32(Gpr::R10, Gpr::R11, 0);
                }
                #[cfg(target_pointer_width = "64")]
                {
                    a.mov_rm64(Gpr::R11, Gpr::R12, VMContext::OFF_FUNC_REFS_PTR);
                    a.shl_ri64(Gpr::R10, 3);
                    a.add_rr64(Gpr::R11, Gpr::R10);
                    a.mov_rm64(Gpr::R10, Gpr::R11, 0);
                }
                let n = callee_ty.params.len();
                if n == 1 {
                    a.pop(Gpr::Rdi);
                } else if n == 2 {
                    a.pop(Gpr::Rsi);
                    a.pop(Gpr::Rdi);
                } else if n > 2 {
                    a.mov_rm64(Gpr::Rdi, Gpr::Rsp, ((n - 1) * 8) as i32);
                    a.mov_rm64(Gpr::Rsi, Gpr::Rsp, ((n - 2) * 8) as i32);
                    for j in 0..(n - 2) {
                        a.mov_rm64(Gpr::Rax, Gpr::Rsp, (2 * j * 8) as i32);
                        a.push(Gpr::Rax);
                    }
                }
                if op == 0x15 {
                    if n <= 2 {
                        a.mov_rm64(Gpr::Rbx, Gpr::Rbp, -8);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbp);
                        a.pop(Gpr::Rbp);
                        a.jmp_reg(Gpr::R10);
                    } else {
                        a.call_reg(Gpr::R10);
                        a.add_ri64(Gpr::Rsp, ((2 * n - 2) * 8) as i32);
                        let ret_regs = [Gpr::Rax, Gpr::Rdx, Gpr::Rcx, Gpr::R8];
                        for &reg in &ret_regs[..callee_ty.results.len()] {
                            a.push(reg);
                        }
                        let fn_frame = ctrl[0];
                        emit_unwind_and_jmp(&mut a, &fn_frame, try_depth);
                    }
                    unreachable_code = true;
                } else {
                    a.call_reg(Gpr::R10);
                    if n > 2 {
                        a.add_ri64(Gpr::Rsp, ((2 * n - 2) * 8) as i32);
                    }
                    let ret_regs = [Gpr::Rax, Gpr::Rdx, Gpr::Rcx, Gpr::R8];
                    for &reg in &ret_regs[..callee_ty.results.len()] {
                        a.push(reg);
                    }
                    stack_height = stack_height.saturating_sub(n + 1) + callee_ty.results.len();
                }
            }
            0x1A => {
                if last_was_v128 {
                    a.add_ri64(Gpr::Rsp, 16);
                    stack_height = stack_height.saturating_sub(2);
                    last_was_v128 = false;
                } else {
                    a.pop(Gpr::Rax);
                    stack_height = stack_height.saturating_sub(1);
                }
            }
            0x1B | 0x1C => {
                let mut is_v128_sel = false;
                if op == 0x1C {
                    let n = r.read_u32_leb()?;
                    for _ in 0..n {
                        let t = r.read_u8()?;
                        if t == 0x7B {
                            is_v128_sel = true;
                        }
                    }
                } else if prev_was_v128 {
                    is_v128_sel = true;
                }
                if is_v128_sel {
                    a.pop(Gpr::Rdx);
                    a.pop(Gpr::Rcx);
                    a.pop(Gpr::R8);
                    a.pop(Gpr::Rax);
                    a.pop(Gpr::R9);
                    a.test_rr32(Gpr::Rdx, Gpr::Rdx);
                    a.cmovcc64(Cond::E, Gpr::Rax, Gpr::Rcx);
                    a.cmovcc64(Cond::E, Gpr::R9, Gpr::R8);
                    a.push(Gpr::R9);
                    a.push(Gpr::Rax);
                    stack_height = stack_height.saturating_sub(3);
                    prev_was_v128 = false;
                    last_was_v128 = true;
                } else {
                    a.pop(Gpr::Rdx);
                    a.pop(Gpr::Rcx);
                    a.pop(Gpr::Rax);
                    a.test_rr32(Gpr::Rdx, Gpr::Rdx);
                    a.cmovcc64(Cond::E, Gpr::Rax, Gpr::Rcx);
                    a.push(Gpr::Rax);
                    stack_height = stack_height.saturating_sub(2);
                    prev_was_v128 = false;
                    last_was_v128 = false;
                }
            }
            0x20 => {
                let idx = r.read_u32_leb()?;
                let off = local_off(idx);
                if locals[idx as usize] == ValType::V128 {
                    a.mov_rm64(Gpr::Rax, Gpr::Rbp, off + 8);
                    a.push(Gpr::Rax);
                    a.mov_rm64(Gpr::Rax, Gpr::Rbp, off);
                    a.push(Gpr::Rax);
                    stack_height += 2;
                    prev_was_v128 = last_was_v128;
                    last_was_v128 = true;
                } else {
                    a.mov_rm64(Gpr::Rax, Gpr::Rbp, off);
                    a.push(Gpr::Rax);
                    stack_height += 1;
                    prev_was_v128 = last_was_v128;
                    last_was_v128 = false;
                }
            }
            0x21 => {
                let idx = r.read_u32_leb()?;
                let off = local_off(idx);
                if locals[idx as usize] == ValType::V128 {
                    a.pop(Gpr::Rax);
                    a.mov_mr64(Gpr::Rbp, off, Gpr::Rax);
                    a.pop(Gpr::Rax);
                    a.mov_mr64(Gpr::Rbp, off + 8, Gpr::Rax);
                    stack_height = stack_height.saturating_sub(2);
                } else {
                    a.pop(Gpr::Rax);
                    a.mov_mr64(Gpr::Rbp, off, Gpr::Rax);
                    stack_height = stack_height.saturating_sub(1);
                }
                last_was_v128 = false;
            }
            0x22 => {
                let idx = r.read_u32_leb()?;
                let off = local_off(idx);
                if locals[idx as usize] == ValType::V128 {
                    a.mov_rm64(Gpr::Rax, Gpr::Rsp, 0);
                    a.mov_mr64(Gpr::Rbp, off, Gpr::Rax);
                    a.mov_rm64(Gpr::Rax, Gpr::Rsp, 8);
                    a.mov_mr64(Gpr::Rbp, off + 8, Gpr::Rax);
                    last_was_v128 = true;
                } else {
                    a.mov_rm64(Gpr::Rax, Gpr::Rsp, 0);
                    a.mov_mr64(Gpr::Rbp, off, Gpr::Rax);
                    last_was_v128 = false;
                }
            }
            0x23 => {
                // global.get (stride 16 bytes per global to support v128 + scalar + imported globals)
                let idx = r.read_u32_leb()?;
                let vt = module.global_type_of(idx).ok_or("global index out of bounds")?;
                let idx = module.global_alias.get(idx as usize).copied().unwrap_or(idx);
                #[cfg(target_pointer_width = "32")]
                a.mov_rm32(Gpr::R11, Gpr::R12, VMContext::OFF_GLOBALS_PTR);
                #[cfg(target_pointer_width = "64")]
                a.mov_rm64(Gpr::R11, Gpr::R12, VMContext::OFF_GLOBALS_PTR);
                if vt == ValType::V128 {
                    a.mov_rm64(Gpr::Rdx, Gpr::R11, (idx * 16 + 8) as i32);
                    a.mov_rm64(Gpr::Rax, Gpr::R11, (idx * 16) as i32);
                    a.push(Gpr::Rdx);
                    a.push(Gpr::Rax);
                    stack_height += 2;
                    prev_was_v128 = last_was_v128;
                    last_was_v128 = true;
                } else {
                    a.mov_rm64(Gpr::Rax, Gpr::R11, (idx * 16) as i32);
                    a.push(Gpr::Rax);
                    stack_height += 1;
                    prev_was_v128 = last_was_v128;
                    last_was_v128 = false;
                }
            }
            0x24 => {
                // global.set (stride 16 bytes)
                let idx = r.read_u32_leb()?;
                let vt = module.global_type_of(idx).ok_or("global index out of bounds")?;
                let idx = module.global_alias.get(idx as usize).copied().unwrap_or(idx);
                #[cfg(target_pointer_width = "32")]
                a.mov_rm32(Gpr::R11, Gpr::R12, VMContext::OFF_GLOBALS_PTR);
                #[cfg(target_pointer_width = "64")]
                a.mov_rm64(Gpr::R11, Gpr::R12, VMContext::OFF_GLOBALS_PTR);
                if vt == ValType::V128 {
                    a.pop(Gpr::Rax);
                    a.pop(Gpr::Rdx);
                    stack_height = stack_height.saturating_sub(2);
                    a.mov_mr64(Gpr::R11, (idx * 16) as i32, Gpr::Rax);
                    a.mov_mr64(Gpr::R11, (idx * 16 + 8) as i32, Gpr::Rdx);
                    last_was_v128 = prev_was_v128;
                } else {
                    a.pop(Gpr::Rax);
                    stack_height = stack_height.saturating_sub(1);
                    a.mov_mr64(Gpr::R11, (idx * 16) as i32, Gpr::Rax);
                }
            }
            0x25 => {
                // table.get table_idx
                let table_idx = r.read_u32_leb()?;
                a.pop(Gpr::Rdx); // idx
                a.sub_ri64(Gpr::Rsp, 8); // out_val slot on stack
                a.mov_rr64(Gpr::Rcx, Gpr::Rsp);
                a.mov_ri32(Gpr::Rsi, table_idx as i32);
                a.mov_rr64(Gpr::Rdi, Gpr::R12);
                a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                a.call_external(wasm_x32_table_get as *const () as usize);
                a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                a.test_rr32(Gpr::Rax, Gpr::Rax);
                a.jcc(Cond::E, trap_oob);
                need_oob_stub = true;
                last_was_v128 = false;
            }
            0x26 => {
                // table.set table_idx
                let table_idx = r.read_u32_leb()?;
                a.pop(Gpr::Rcx); // val
                a.pop(Gpr::Rdx); // idx
                stack_height = stack_height.saturating_sub(2);
                a.mov_ri32(Gpr::Rsi, table_idx as i32);
                a.mov_rr64(Gpr::Rdi, Gpr::R12);
                a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                a.call_external(wasm_x32_table_set as *const () as usize);
                a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                a.test_rr32(Gpr::Rax, Gpr::Rax);
                a.jcc(Cond::E, trap_oob);
                need_oob_stub = true;
                last_was_v128 = false;
            }
            0x28 | 0x2A => {
                let (midx, offset) = read_memarg(&mut r)?;
                emit_select_mem(&mut a, midx);
                a.pop(Gpr::R11);
                let disp = emit_mem_check(&mut a, offset, 4, &mut need_oob_stub);
                a.mov_rm32_idx(Gpr::Rax, Gpr::R14, Gpr::R11, disp);
                emit_restore_mem0(&mut a, midx);
                a.push(Gpr::Rax);
            }
            0x29 | 0x2B => {
                let (midx, offset) = read_memarg(&mut r)?;
                emit_select_mem(&mut a, midx);
                a.pop(Gpr::R11);
                let disp = emit_mem_check(&mut a, offset, 8, &mut need_oob_stub);
                a.mov_rm64_idx(Gpr::Rax, Gpr::R14, Gpr::R11, disp);
                emit_restore_mem0(&mut a, midx);
                a.push(Gpr::Rax);
            }
            0x2C..=0x35 => {
                let (midx, offset) = read_memarg(&mut r)?;
                let size = match op {
                    0x2C | 0x2D | 0x30 | 0x31 => 1,
                    0x2E | 0x2F | 0x32 | 0x33 => 2,
                    _ => 4,
                };
                emit_select_mem(&mut a, midx);
                a.pop(Gpr::R11);
                let disp = emit_mem_check(&mut a, offset, size, &mut need_oob_stub);
                match op {
                    0x2C => a.movsx32_rm8_idx(Gpr::Rax, Gpr::R14, Gpr::R11, disp),
                    0x2D => a.movzx_rm8_idx(Gpr::Rax, Gpr::R14, Gpr::R11, disp, false),
                    0x2E => a.movsx32_rm16_idx(Gpr::Rax, Gpr::R14, Gpr::R11, disp),
                    0x2F => a.movzx_rm16_idx(Gpr::Rax, Gpr::R14, Gpr::R11, disp, false),
                    0x30 => a.movzx_rm8_idx(Gpr::Rax, Gpr::R14, Gpr::R11, disp, true),
                    0x31 => a.movzx_rm8_idx(Gpr::Rax, Gpr::R14, Gpr::R11, disp, false),
                    0x32 => a.movzx_rm16_idx(Gpr::Rax, Gpr::R14, Gpr::R11, disp, true),
                    0x33 => a.movzx_rm16_idx(Gpr::Rax, Gpr::R14, Gpr::R11, disp, false),
                    0x34 => a.movsxd_rm32_idx(Gpr::Rax, Gpr::R14, Gpr::R11, disp),
                    0x35 => a.mov_rm32_idx(Gpr::Rax, Gpr::R14, Gpr::R11, disp),
                    _ => unreachable!(),
                }
                emit_restore_mem0(&mut a, midx);
                a.push(Gpr::Rax);
            }
            0x36 | 0x38 => {
                let (midx, offset) = read_memarg(&mut r)?;
                emit_select_mem(&mut a, midx);
                a.pop(Gpr::Rax);
                a.pop(Gpr::R11);
                stack_height = stack_height.saturating_sub(2);
                let disp = emit_mem_check(&mut a, offset, 4, &mut need_oob_stub);
                a.mov_mr32_idx(Gpr::R14, Gpr::R11, disp, Gpr::Rax);
                emit_restore_mem0(&mut a, midx);
            }
            0x37 | 0x39 => {
                let (midx, offset) = read_memarg(&mut r)?;
                emit_select_mem(&mut a, midx);
                a.pop(Gpr::Rax);
                a.pop(Gpr::R11);
                stack_height = stack_height.saturating_sub(2);
                let disp = emit_mem_check(&mut a, offset, 8, &mut need_oob_stub);
                a.mov_mr64_idx(Gpr::R14, Gpr::R11, disp, Gpr::Rax);
                emit_restore_mem0(&mut a, midx);
            }
            0x3A..=0x3E => {
                let (midx, offset) = read_memarg(&mut r)?;
                let size = match op {
                    0x3A | 0x3C => 1,
                    0x3B | 0x3D => 2,
                    _ => 4,
                };
                emit_select_mem(&mut a, midx);
                a.pop(Gpr::Rax);
                a.pop(Gpr::R11);
                stack_height = stack_height.saturating_sub(2);
                let disp = emit_mem_check(&mut a, offset, size, &mut need_oob_stub);
                match op {
                    0x3A | 0x3C => a.mov_mr8_idx(Gpr::R14, Gpr::R11, disp, Gpr::Rax),
                    0x3B | 0x3D => a.mov_mr16_idx(Gpr::R14, Gpr::R11, disp, Gpr::Rax),
                    0x3E => a.mov_mr32_idx(Gpr::R14, Gpr::R11, disp, Gpr::Rax),
                    _ => unreachable!(),
                }
                emit_restore_mem0(&mut a, midx);
            }
            0x3F => {
                let mem_idx = r.read_u32_leb()?;
                if mem_idx == 0 {
                    a.mov_rr64(Gpr::Rax, Gpr::R15);
                    a.mov_ri32(Gpr::Rcx, 16);
                    a.shr_cl64(Gpr::Rax);
                } else {
                    a.mov_ri32(Gpr::Rsi, mem_idx as i32);
                    a.mov_rr64(Gpr::Rdi, Gpr::R12);
                    a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                    a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                    a.call_external(wasm_x32_memory_size_n as *const () as usize);
                    a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                }
                a.push(Gpr::Rax);
                stack_height += 1;
            }
            0x40 => {
                let mem_idx = r.read_u32_leb()?;
                a.pop(Gpr::Rdx); // delta_pages
                if !mem_is_64(mem_idx) { a.mov_rr32(Gpr::Rdx, Gpr::Rdx); }
                a.mov_ri32(Gpr::Rsi, mem_idx as i32);
                a.mov_rr64(Gpr::Rdi, Gpr::R12);
                a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                a.call_external(wasm_x32_memory_grow as *const () as usize);
                a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                if mem_idx == 0 {
                    #[cfg(target_pointer_width = "32")]
                    {
                        a.mov_rm32(Gpr::R14, Gpr::R12, VMContext::OFF_MEM0_BASE);
                        a.mov_rm32(Gpr::R15, Gpr::R12, VMContext::OFF_MEM0_LEN);
                    }
                    #[cfg(target_pointer_width = "64")]
                    {
                        a.mov_rm64(Gpr::R14, Gpr::R12, VMContext::OFF_MEM0_BASE);
                        a.mov_rm64(Gpr::R15, Gpr::R12, VMContext::OFF_MEM0_LEN);
                    }
                }
                a.push(Gpr::Rax);
            }
            0x41 => {
                // i32.const
                let v = r.read_i32_leb()?;
                a.mov_ri32(Gpr::Rax, v);
                a.push(Gpr::Rax);
                stack_height += 1;
            }
            0x42 => {
                // i64.const
                let v = r.read_i64_leb()?;
                a.mov_ri64(Gpr::Rax, v as u64);
                a.push(Gpr::Rax);
                stack_height += 1;
            }
            0x45 => {
                // i32.eqz
                a.pop(Gpr::Rax);
                a.test_rr32(Gpr::Rax, Gpr::Rax);
                a.setcc(Cond::E, Gpr::Rax);
                a.push(Gpr::Rax);
            }
            0x46..=0x4F => {
                // i32 comparisons
                let cond = match op {
                    0x46 => Cond::E,
                    0x47 => Cond::Ne,
                    0x48 => Cond::L,
                    0x49 => Cond::B,
                    0x4A => Cond::G,
                    0x4B => Cond::A,
                    0x4C => Cond::Le,
                    0x4D => Cond::Be,
                    0x4E => Cond::Ge,
                    0x4F => Cond::Ae,
                    _ => unreachable!(),
                };
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.cmp_rr32(Gpr::Rax, Gpr::Rcx);
                a.setcc(cond, Gpr::Rax);
                a.push(Gpr::Rax);
                stack_height = stack_height.saturating_sub(1);
            }
            0x6A => {
                // i32.add
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.add_rr32(Gpr::Rax, Gpr::Rcx);
                a.push(Gpr::Rax);
                stack_height = stack_height.saturating_sub(1);
            }
            0x6B => {
                // i32.sub
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.sub_rr32(Gpr::Rax, Gpr::Rcx);
                a.push(Gpr::Rax);
                stack_height = stack_height.saturating_sub(1);
            }
            0x6C => {
                // i32.mul
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.imul_rr32(Gpr::Rax, Gpr::Rcx);
                a.push(Gpr::Rax);
                stack_height = stack_height.saturating_sub(1);
            }
            0x6D => {
                // i32.div_s
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.cdq();
                a.idiv32(Gpr::Rcx);
                a.push(Gpr::Rax);
                stack_height = stack_height.saturating_sub(1);
            }
            0x6E => {
                // i32.div_u
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.xor_rr32(Gpr::Rdx, Gpr::Rdx);
                a.div32(Gpr::Rcx);
                a.push(Gpr::Rax);
                stack_height = stack_height.saturating_sub(1);
            }
            0x71 => {
                // i32.and
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.and_rr32(Gpr::Rax, Gpr::Rcx);
                a.push(Gpr::Rax);
                stack_height = stack_height.saturating_sub(1);
            }
            0x72 => {
                // i32.or
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.or_rr32(Gpr::Rax, Gpr::Rcx);
                a.push(Gpr::Rax);
                stack_height = stack_height.saturating_sub(1);
            }
            0x73 => {
                // i32.xor
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.xor_rr32(Gpr::Rax, Gpr::Rcx);
                a.push(Gpr::Rax);
                stack_height = stack_height.saturating_sub(1);
            }
            0x74 => {
                // i32.shl
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.shl_cl32(Gpr::Rax);
                a.push(Gpr::Rax);
                stack_height = stack_height.saturating_sub(1);
            }
            0x75 => {
                // i32.shr_s
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.sar_cl32(Gpr::Rax);
                a.push(Gpr::Rax);
                stack_height = stack_height.saturating_sub(1);
            }
            0x76 => {
                // i32.shr_u
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.shr_cl32(Gpr::Rax);
                a.push(Gpr::Rax);
                stack_height = stack_height.saturating_sub(1);
            }
            0x7C => {
                // i64.add
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.add_rr64(Gpr::Rax, Gpr::Rcx);
                a.push(Gpr::Rax);
                stack_height = stack_height.saturating_sub(1);
            }
            0x7D => {
                // i64.sub
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.sub_rr64(Gpr::Rax, Gpr::Rcx);
                a.push(Gpr::Rax);
                stack_height = stack_height.saturating_sub(1);
            }
            0x7E => {
                // i64.mul
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.imul_rr64(Gpr::Rax, Gpr::Rcx);
                a.push(Gpr::Rax);
                stack_height = stack_height.saturating_sub(1);
            }
            0x43 => {
                // f32.const
                let bits = u32::from_le_bytes(r.read_bytes(4)?.try_into().unwrap());
                a.mov_ri32(Gpr::Rax, bits as i32);
                a.push(Gpr::Rax);
                stack_height += 1;
            }
            0x44 => {
                // f64.const
                let bits = u64::from_le_bytes(r.read_bytes(8)?.try_into().unwrap());
                a.mov_ri64(Gpr::Rax, bits);
                a.push(Gpr::Rax);
                stack_height += 1;
            }
            0x50 => {
                // i64.eqz
                a.pop(Gpr::Rax);
                a.xor_rr32(Gpr::Rcx, Gpr::Rcx);
                a.cmp_rr64(Gpr::Rax, Gpr::Rcx);
                a.setcc(Cond::E, Gpr::Rax);
                a.push(Gpr::Rax);
            }
            0x51..=0x5A => {
                // i64 comparisons
                let cond = match op {
                    0x51 => Cond::E,
                    0x52 => Cond::Ne,
                    0x53 => Cond::L,
                    0x54 => Cond::B,
                    0x55 => Cond::G,
                    0x56 => Cond::A,
                    0x57 => Cond::Le,
                    0x58 => Cond::Be,
                    0x59 => Cond::Ge,
                    0x5A => Cond::Ae,
                    _ => unreachable!(),
                };
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.cmp_rr64(Gpr::Rax, Gpr::Rcx);
                a.setcc(cond, Gpr::Rax);
                a.push(Gpr::Rax);
                stack_height = stack_height.saturating_sub(1);
            }
            0x5B..=0x60 => {
                // f32 comparisons (eq, ne, lt, gt, le, ge)
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.movd_xmm_gpr(Xmm::Xmm0, Gpr::Rax);
                a.movd_xmm_gpr(Xmm::Xmm1, Gpr::Rcx);
                a.ucomiss(Xmm::Xmm0, Xmm::Xmm1);
                let done = a.create_label();
                match op {
                    0x5B => {
                        // eq: ZF=1 && PF=0
                        a.setcc(Cond::E, Gpr::Rax);
                        let not_nan = a.create_label();
                        a.emit_u8(0x0F); a.emit_u8(0x8B); // jnp
                        let p_off = a.pos(); a.emit_i32(0);
                        a.xor_rr32(Gpr::Rax, Gpr::Rax);
                        let rel = (a.pos() as isize - (p_off + 4) as isize) as i32;
                        a.code[p_off..p_off + 4].copy_from_slice(&rel.to_le_bytes());
                        a.bind_label(not_nan);
                    }
                    0x5C => {
                        // ne: ZF=0 || PF=1
                        a.setcc(Cond::Ne, Gpr::Rax);
                        a.mov_ri32(Gpr::Rcx, 1);
                        a.emit_u8(0x0F); a.emit_u8(0x4A); a.emit_u8(0xC1); // cmovp eax, ecx
                    }
                    0x5D => { a.ucomiss(Xmm::Xmm1, Xmm::Xmm0); a.setcc(Cond::A, Gpr::Rax); }
                    0x5E => a.setcc(Cond::A, Gpr::Rax),
                    0x5F => { a.ucomiss(Xmm::Xmm1, Xmm::Xmm0); a.setcc(Cond::Ae, Gpr::Rax); }
                    0x60 => a.setcc(Cond::Ae, Gpr::Rax),
                    _ => unreachable!(),
                }
                a.bind_label(done);
                a.push(Gpr::Rax);
                stack_height = stack_height.saturating_sub(1);
            }
            0x61..=0x66 => {
                // f64 comparisons (eq, ne, lt, gt, le, ge)
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.movq_xmm_gpr(Xmm::Xmm0, Gpr::Rax);
                a.movq_xmm_gpr(Xmm::Xmm1, Gpr::Rcx);
                a.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
                match op {
                    0x61 => {
                        // eq: ZF=1 && PF=0 (use jnp so PF is not clobbered by xor!)
                        a.setcc(Cond::E, Gpr::Rax);
                        a.emit_u8(0x0F); a.emit_u8(0x8B); // jnp
                        let p_off = a.pos(); a.emit_i32(0);
                        a.xor_rr32(Gpr::Rax, Gpr::Rax);
                        let rel = (a.pos() as isize - (p_off + 4) as isize) as i32;
                        a.code[p_off..p_off + 4].copy_from_slice(&rel.to_le_bytes());
                    }
                    0x62 => {
                        a.setcc(Cond::Ne, Gpr::Rax);
                        a.mov_ri32(Gpr::Rcx, 1);
                        a.emit_u8(0x0F); a.emit_u8(0x4A); a.emit_u8(0xC1); // cmovp eax, ecx
                    }
                    0x63 => { a.ucomisd(Xmm::Xmm1, Xmm::Xmm0); a.setcc(Cond::A, Gpr::Rax); }
                    0x64 => a.setcc(Cond::A, Gpr::Rax),
                    0x65 => { a.ucomisd(Xmm::Xmm1, Xmm::Xmm0); a.setcc(Cond::Ae, Gpr::Rax); }
                    0x66 => a.setcc(Cond::Ae, Gpr::Rax),
                    _ => unreachable!(),
                }
                a.push(Gpr::Rax);
                stack_height = stack_height.saturating_sub(1);
            }
            0x67 => {
                // i32.clz (bsr + xor 31; 32 if 0)
                a.pop(Gpr::Rcx);
                let zero_l = a.create_label();
                let done_l = a.create_label();
                a.test_rr32(Gpr::Rcx, Gpr::Rcx);
                a.jcc(Cond::E, zero_l);
                a.bsr32(Gpr::Rax, Gpr::Rcx);
                a.mov_ri32(Gpr::Rcx, 31);
                a.sub_rr32(Gpr::Rcx, Gpr::Rax);
                a.mov_rr32(Gpr::Rax, Gpr::Rcx);
                a.jmp(done_l);
                a.bind_label(zero_l);
                a.mov_ri32(Gpr::Rax, 32);
                a.bind_label(done_l);
                a.push(Gpr::Rax);
            }
            0x68 => {
                // i32.ctz
                a.pop(Gpr::Rcx);
                let zero_l = a.create_label();
                let done_l = a.create_label();
                a.test_rr32(Gpr::Rcx, Gpr::Rcx);
                a.jcc(Cond::E, zero_l);
                a.bsf32(Gpr::Rax, Gpr::Rcx);
                a.jmp(done_l);
                a.bind_label(zero_l);
                a.mov_ri32(Gpr::Rax, 32);
                a.bind_label(done_l);
                a.push(Gpr::Rax);
            }
            0x69 => {
                // i32.popcnt
                a.pop(Gpr::Rcx);
                a.popcnt32(Gpr::Rax, Gpr::Rcx);
                a.push(Gpr::Rax);
            }
            0x6F => {
                // i32.rem_s (Wasm spec: INT32_MIN % -1 == 0, must not trap)
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                let not_neg1 = a.create_label();
                let done_l = a.create_label();
                a.cmp_ri32(Gpr::Rcx, -1);
                a.jcc(Cond::Ne, not_neg1);
                a.xor_rr32(Gpr::Rdx, Gpr::Rdx);
                a.jmp(done_l);
                a.bind_label(not_neg1);
                a.cdq();
                a.idiv32(Gpr::Rcx);
                a.bind_label(done_l);
                a.push(Gpr::Rdx);
                stack_height = stack_height.saturating_sub(1);
            }
            0x70 => {
                // i32.rem_u
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.xor_rr32(Gpr::Rdx, Gpr::Rdx);
                a.div32(Gpr::Rcx);
                a.push(Gpr::Rdx);
                stack_height = stack_height.saturating_sub(1);
            }
            0x77 => {
                // i32.rotl
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.rol_cl32(Gpr::Rax);
                a.push(Gpr::Rax);
                stack_height = stack_height.saturating_sub(1);
            }
            0x78 => {
                // i32.rotr
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.ror_cl32(Gpr::Rax);
                a.push(Gpr::Rax);
                stack_height = stack_height.saturating_sub(1);
            }
            0x79 => {
                // i64.clz
                a.pop(Gpr::Rcx);
                let zero_l = a.create_label();
                let done_l = a.create_label();
                a.xor_rr32(Gpr::Rax, Gpr::Rax);
                a.cmp_rr64(Gpr::Rcx, Gpr::Rax);
                a.jcc(Cond::E, zero_l);
                a.bsr64(Gpr::Rax, Gpr::Rcx);
                a.mov_ri32(Gpr::Rcx, 63);
                a.sub_rr32(Gpr::Rcx, Gpr::Rax);
                a.mov_rr32(Gpr::Rax, Gpr::Rcx);
                a.jmp(done_l);
                a.bind_label(zero_l);
                a.mov_ri32(Gpr::Rax, 64);
                a.bind_label(done_l);
                a.push(Gpr::Rax);
            }
            0x7A => {
                // i64.ctz
                a.pop(Gpr::Rcx);
                let zero_l = a.create_label();
                let done_l = a.create_label();
                a.xor_rr32(Gpr::Rax, Gpr::Rax);
                a.cmp_rr64(Gpr::Rcx, Gpr::Rax);
                a.jcc(Cond::E, zero_l);
                a.bsf64(Gpr::Rax, Gpr::Rcx);
                a.jmp(done_l);
                a.bind_label(zero_l);
                a.mov_ri32(Gpr::Rax, 64);
                a.bind_label(done_l);
                a.push(Gpr::Rax);
            }
            0x7B => {
                // i64.popcnt
                a.pop(Gpr::Rcx);
                a.popcnt64(Gpr::Rax, Gpr::Rcx);
                a.push(Gpr::Rax);
            }
            0x7F => {
                // i64.div_s
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.cqo();
                a.idiv64(Gpr::Rcx);
                a.push(Gpr::Rax);
                stack_height = stack_height.saturating_sub(1);
            }
            0x80 => {
                // i64.div_u
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.xor_rr32(Gpr::Rdx, Gpr::Rdx);
                a.div64(Gpr::Rcx);
                a.push(Gpr::Rax);
                stack_height = stack_height.saturating_sub(1);
            }
            0x81 => {
                // i64.rem_s (Wasm spec: INT64_MIN % -1 == 0, must not trap)
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                let not_neg1 = a.create_label();
                let done_l = a.create_label();
                a.mov_ri64(Gpr::R11, u64::MAX);
                a.cmp_rr64(Gpr::Rcx, Gpr::R11);
                a.jcc(Cond::Ne, not_neg1);
                a.xor_rr32(Gpr::Rdx, Gpr::Rdx);
                a.jmp(done_l);
                a.bind_label(not_neg1);
                a.cqo();
                a.idiv64(Gpr::Rcx);
                a.bind_label(done_l);
                a.push(Gpr::Rdx);
                stack_height = stack_height.saturating_sub(1);
            }
            0x82 => {
                // i64.rem_u
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.xor_rr32(Gpr::Rdx, Gpr::Rdx);
                a.div64(Gpr::Rcx);
                a.push(Gpr::Rdx);
                stack_height = stack_height.saturating_sub(1);
            }
            0x83 => { a.pop(Gpr::Rcx); a.pop(Gpr::Rax); a.and_rr64(Gpr::Rax, Gpr::Rcx); a.push(Gpr::Rax); stack_height = stack_height.saturating_sub(1); }
            0x84 => { a.pop(Gpr::Rcx); a.pop(Gpr::Rax); a.or_rr64(Gpr::Rax, Gpr::Rcx); a.push(Gpr::Rax); stack_height = stack_height.saturating_sub(1); }
            0x85 => { a.pop(Gpr::Rcx); a.pop(Gpr::Rax); a.xor_rr64(Gpr::Rax, Gpr::Rcx); a.push(Gpr::Rax); stack_height = stack_height.saturating_sub(1); }
            0x86 => { a.pop(Gpr::Rcx); a.pop(Gpr::Rax); a.shl_cl64(Gpr::Rax); a.push(Gpr::Rax); stack_height = stack_height.saturating_sub(1); }
            0x87 => { a.pop(Gpr::Rcx); a.pop(Gpr::Rax); a.sar_cl64(Gpr::Rax); a.push(Gpr::Rax); stack_height = stack_height.saturating_sub(1); }
            0x88 => { a.pop(Gpr::Rcx); a.pop(Gpr::Rax); a.shr_cl64(Gpr::Rax); a.push(Gpr::Rax); stack_height = stack_height.saturating_sub(1); }
            0x89 => { a.pop(Gpr::Rcx); a.pop(Gpr::Rax); a.rol_cl64(Gpr::Rax); a.push(Gpr::Rax); stack_height = stack_height.saturating_sub(1); }
            0x8A => { a.pop(Gpr::Rcx); a.pop(Gpr::Rax); a.ror_cl64(Gpr::Rax); a.push(Gpr::Rax); stack_height = stack_height.saturating_sub(1); }
            0x8B => {
                // f32.abs
                a.pop(Gpr::Rax);
                a.mov_ri32(Gpr::Rcx, 0x7FFF_FFFFu32 as i32);
                a.and_rr32(Gpr::Rax, Gpr::Rcx);
                a.push(Gpr::Rax);
            }
            0x8C => {
                // f32.neg
                a.pop(Gpr::Rax);
                a.mov_ri32(Gpr::Rcx, 0x8000_0000u32 as i32);
                a.xor_rr32(Gpr::Rax, Gpr::Rcx);
                a.push(Gpr::Rax);
            }
            0x8D => emit_unary_helper(&mut a, wasm_f32_ceil as *const () as usize),
            0x8E => emit_unary_helper(&mut a, wasm_f32_floor as *const () as usize),
            0x8F => emit_unary_helper(&mut a, wasm_f32_trunc as *const () as usize),
            0x90 => emit_unary_helper(&mut a, wasm_f32_nearest as *const () as usize),
            0x91 => {
                // f32.sqrt
                a.pop(Gpr::Rax);
                a.movd_xmm_gpr(Xmm::Xmm0, Gpr::Rax);
                a.sse_ss_rr(0x51, Xmm::Xmm0, Xmm::Xmm0);
                a.movd_gpr_xmm(Gpr::Rax, Xmm::Xmm0);
                a.push(Gpr::Rax);
            }
            0x92..=0x95 => {
                // f32 add/sub/mul/div
                let sse_op = match op {
                    0x92 => 0x58,
                    0x93 => 0x5C,
                    0x94 => 0x59,
                    0x95 => 0x5E,
                    _ => unreachable!(),
                };
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.movd_xmm_gpr(Xmm::Xmm0, Gpr::Rax);
                a.movd_xmm_gpr(Xmm::Xmm1, Gpr::Rcx);
                a.sse_ss_rr(sse_op, Xmm::Xmm0, Xmm::Xmm1);
                a.movd_gpr_xmm(Gpr::Rax, Xmm::Xmm0);
                a.push(Gpr::Rax);
                stack_height = stack_height.saturating_sub(1);
            }
            0x96 | 0x97 => {
                // f32.min / f32.max (exact Wasm NaN and -0.0/+0.0 semantics)
                a.pop(Gpr::Rsi);
                a.pop(Gpr::Rdi);
                let helper = if op == 0x96 { wasm_f32_min as *const () as usize } else { wasm_f32_max as *const () as usize };
                a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0); // and rsp, -16
                a.call_external(helper);
                a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                a.push(Gpr::Rax);
                stack_height = stack_height.saturating_sub(1);
            }
            0x98 => {
                // f32.copysign
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.mov_ri32(Gpr::Rdx, 0x7FFF_FFFFu32 as i32);
                a.and_rr32(Gpr::Rax, Gpr::Rdx);
                a.mov_ri32(Gpr::Rdx, 0x8000_0000u32 as i32);
                a.and_rr32(Gpr::Rcx, Gpr::Rdx);
                a.or_rr32(Gpr::Rax, Gpr::Rcx);
                a.push(Gpr::Rax);
                stack_height = stack_height.saturating_sub(1);
            }
            0x99 => {
                // f64.abs
                a.pop(Gpr::Rax);
                a.mov_ri64(Gpr::Rcx, 0x7FFF_FFFF_FFFF_FFFFu64);
                a.and_rr64(Gpr::Rax, Gpr::Rcx);
                a.push(Gpr::Rax);
            }
            0x9A => {
                // f64.neg
                a.pop(Gpr::Rax);
                a.mov_ri64(Gpr::Rcx, 0x8000_0000_0000_0000u64);
                a.xor_rr64(Gpr::Rax, Gpr::Rcx);
                a.push(Gpr::Rax);
            }
            0x9B => emit_unary_helper(&mut a, wasm_f64_ceil as *const () as usize),
            0x9C => emit_unary_helper(&mut a, wasm_f64_floor as *const () as usize),
            0x9D => emit_unary_helper(&mut a, wasm_f64_trunc as *const () as usize),
            0x9E => emit_unary_helper(&mut a, wasm_f64_nearest as *const () as usize),
            0x9F => {
                // f64.sqrt
                a.pop(Gpr::Rax);
                a.movq_xmm_gpr(Xmm::Xmm0, Gpr::Rax);
                a.sse_sd_rr(0x51, Xmm::Xmm0, Xmm::Xmm0);
                a.movq_gpr_xmm(Gpr::Rax, Xmm::Xmm0);
                a.push(Gpr::Rax);
            }
            0xA0..=0xA3 => {
                // f64 add/sub/mul/div
                let sse_op = match op {
                    0xA0 => 0x58,
                    0xA1 => 0x5C,
                    0xA2 => 0x59,
                    0xA3 => 0x5E,
                    _ => unreachable!(),
                };
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.movq_xmm_gpr(Xmm::Xmm0, Gpr::Rax);
                a.movq_xmm_gpr(Xmm::Xmm1, Gpr::Rcx);
                a.sse_sd_rr(sse_op, Xmm::Xmm0, Xmm::Xmm1);
                a.movq_gpr_xmm(Gpr::Rax, Xmm::Xmm0);
                a.push(Gpr::Rax);
                stack_height = stack_height.saturating_sub(1);
            }
            0xA4 | 0xA5 => {
                // f64.min / f64.max (exact Wasm NaN and -0.0/+0.0 semantics)
                a.pop(Gpr::Rsi);
                a.pop(Gpr::Rdi);
                let helper = if op == 0xA4 { wasm_f64_min as *const () as usize } else { wasm_f64_max as *const () as usize };
                a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0); // and rsp, -16
                a.call_external(helper);
                a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                a.push(Gpr::Rax);
                stack_height = stack_height.saturating_sub(1);
            }
            0xA6 => {
                // f64.copysign
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.mov_ri64(Gpr::Rdx, 0x7FFF_FFFF_FFFF_FFFFu64);
                a.and_rr64(Gpr::Rax, Gpr::Rdx);
                a.mov_ri64(Gpr::Rdx, 0x8000_0000_0000_0000u64);
                a.and_rr64(Gpr::Rcx, Gpr::Rdx);
                a.or_rr64(Gpr::Rax, Gpr::Rcx);
                a.push(Gpr::Rax);
                stack_height = stack_height.saturating_sub(1);
            }
            0xA7 => {
                // i32.wrap_i64
                a.pop(Gpr::Rax);
                a.mov_rr32(Gpr::Rax, Gpr::Rax);
                a.push(Gpr::Rax);
            }
            0xA8 => {
                a.pop(Gpr::Rdi);
                a.push(Gpr::Rdi);
                a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                a.call_external(wasm_check_i32_trunc_f32_s as *const () as usize);
                a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                a.test_rr32(Gpr::Rax, Gpr::Rax);
                a.jcc(Cond::E, trap_overflow);
                need_overflow_stub = true;
                a.pop(Gpr::Rax);
                a.movd_xmm_gpr(Xmm::Xmm0, Gpr::Rax);
                a.cvttss2si(Gpr::Rax, Xmm::Xmm0, false);
                a.push(Gpr::Rax);
            }
            0xAA => {
                a.pop(Gpr::Rdi);
                a.push(Gpr::Rdi);
                a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                a.call_external(wasm_check_i32_trunc_f64_s as *const () as usize);
                a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                a.test_rr32(Gpr::Rax, Gpr::Rax);
                a.jcc(Cond::E, trap_overflow);
                need_overflow_stub = true;
                a.pop(Gpr::Rax);
                a.movq_xmm_gpr(Xmm::Xmm0, Gpr::Rax);
                a.cvttsd2si(Gpr::Rax, Xmm::Xmm0, false);
                a.push(Gpr::Rax);
            }
            0xAC => {
                // i64.extend_i32_s
                a.pop(Gpr::Rax);
                a.movsxd_r64_r32(Gpr::Rax, Gpr::Rax);
                a.push(Gpr::Rax);
            }
            0xAD => {
                // i64.extend_i32_u: 32-bit mov zero-extends into 64-bit register
                a.pop(Gpr::Rax);
                a.mov_rr32(Gpr::Rax, Gpr::Rax);
                a.push(Gpr::Rax);
            }
            0xAE => {
                a.pop(Gpr::Rdi);
                a.push(Gpr::Rdi);
                a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                a.call_external(wasm_check_i64_trunc_f32_s as *const () as usize);
                a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                a.test_rr32(Gpr::Rax, Gpr::Rax);
                a.jcc(Cond::E, trap_overflow);
                need_overflow_stub = true;
                a.pop(Gpr::Rax);
                a.movd_xmm_gpr(Xmm::Xmm0, Gpr::Rax);
                a.cvttss2si(Gpr::Rax, Xmm::Xmm0, true);
                a.push(Gpr::Rax);
            }
            0xB0 => {
                a.pop(Gpr::Rdi);
                a.push(Gpr::Rdi);
                a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                a.call_external(wasm_check_i64_trunc_f64_s as *const () as usize);
                a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                a.test_rr32(Gpr::Rax, Gpr::Rax);
                a.jcc(Cond::E, trap_overflow);
                need_overflow_stub = true;
                a.pop(Gpr::Rax);
                a.movq_xmm_gpr(Xmm::Xmm0, Gpr::Rax);
                a.cvttsd2si(Gpr::Rax, Xmm::Xmm0, true);
                a.push(Gpr::Rax);
            }
            0xA9 => emit_checked_trunc_u(&mut a, wasm_check_i32_trunc_f32_u as *const () as usize, wasm_do_i32_trunc_f32_u as *const () as usize, &mut need_overflow_stub),
            0xAB => emit_checked_trunc_u(&mut a, wasm_check_i32_trunc_f64_u as *const () as usize, wasm_do_i32_trunc_f64_u as *const () as usize, &mut need_overflow_stub),
            0xAF => emit_checked_trunc_u(&mut a, wasm_check_i64_trunc_f32_u as *const () as usize, wasm_do_i64_trunc_f32_u as *const () as usize, &mut need_overflow_stub),
            0xB1 => emit_checked_trunc_u(&mut a, wasm_check_i64_trunc_f64_u as *const () as usize, wasm_do_i64_trunc_f64_u as *const () as usize, &mut need_overflow_stub),
            0xB2 => { a.pop(Gpr::Rax); a.cvtsi2ss(Xmm::Xmm0, Gpr::Rax, false); a.movd_gpr_xmm(Gpr::Rax, Xmm::Xmm0); a.push(Gpr::Rax); }
            0xB3 => emit_unary_helper(&mut a, wasm_f32_convert_i32_u as *const () as usize),
            0xB5 => emit_unary_helper(&mut a, wasm_f32_convert_i64_u as *const () as usize),
            0xB8 => emit_unary_helper(&mut a, wasm_f64_convert_i32_u as *const () as usize),
            0xBA => emit_unary_helper(&mut a, wasm_f64_convert_i64_u as *const () as usize),
            0xB4 => { a.pop(Gpr::Rax); a.cvtsi2ss(Xmm::Xmm0, Gpr::Rax, true); a.movd_gpr_xmm(Gpr::Rax, Xmm::Xmm0); a.push(Gpr::Rax); }
            0xB6 => { a.pop(Gpr::Rax); a.movq_xmm_gpr(Xmm::Xmm0, Gpr::Rax); a.cvtsd2ss(Xmm::Xmm0, Xmm::Xmm0); a.movd_gpr_xmm(Gpr::Rax, Xmm::Xmm0); a.push(Gpr::Rax); }
            0xB7 => { a.pop(Gpr::Rax); a.cvtsi2sd(Xmm::Xmm0, Gpr::Rax, false); a.movq_gpr_xmm(Gpr::Rax, Xmm::Xmm0); a.push(Gpr::Rax); }
            0xB9 => { a.pop(Gpr::Rax); a.cvtsi2sd(Xmm::Xmm0, Gpr::Rax, true); a.movq_gpr_xmm(Gpr::Rax, Xmm::Xmm0); a.push(Gpr::Rax); }
            0xBB => { a.pop(Gpr::Rax); a.movd_xmm_gpr(Xmm::Xmm0, Gpr::Rax); a.cvtss2sd(Xmm::Xmm0, Xmm::Xmm0); a.movq_gpr_xmm(Gpr::Rax, Xmm::Xmm0); a.push(Gpr::Rax); }
            0xBC..=0xBF => {
                // reinterpret_f32/f64/i32/i64 — no-op on unified 64-bit stack slots
            }
            0xC0 => { a.pop(Gpr::Rax); a.movsx_r32_r8(Gpr::Rax, Gpr::Rax); a.push(Gpr::Rax); }
            0xC1 => { a.pop(Gpr::Rax); a.movsx_r32_r16(Gpr::Rax, Gpr::Rax); a.push(Gpr::Rax); }
            0xC2 => { a.pop(Gpr::Rax); a.movsx_r64_r8(Gpr::Rax, Gpr::Rax); a.push(Gpr::Rax); }
            0xC3 => { a.pop(Gpr::Rax); a.movsx_r64_r16(Gpr::Rax, Gpr::Rax); a.push(Gpr::Rax); }
            0xC4 => { a.pop(Gpr::Rax); a.movsxd_r64_r32(Gpr::Rax, Gpr::Rax); a.push(Gpr::Rax); }
            0xFC => {
                let sub = r.read_u32_leb()?;
                match sub {
                    0 => emit_unary_helper(&mut a, wasm_i32_trunc_sat_f32_s as *const () as usize),
                    1 => emit_unary_helper(&mut a, wasm_i32_trunc_sat_f32_u as *const () as usize),
                    2 => emit_unary_helper(&mut a, wasm_i32_trunc_sat_f64_s as *const () as usize),
                    3 => emit_unary_helper(&mut a, wasm_i32_trunc_sat_f64_u as *const () as usize),
                    4 => emit_unary_helper(&mut a, wasm_i64_trunc_sat_f32_s as *const () as usize),
                    5 => emit_unary_helper(&mut a, wasm_i64_trunc_sat_f32_u as *const () as usize),
                    6 => emit_unary_helper(&mut a, wasm_i64_trunc_sat_f64_s as *const () as usize),
                    7 => emit_unary_helper(&mut a, wasm_i64_trunc_sat_f64_u as *const () as usize),
                    8 => {
                        let data_idx = r.read_u32_leb()?;
                        let mem_idx = r.read_u32_leb()?;
                        a.pop(Gpr::R9);  // len
                        a.pop(Gpr::R8);  // src
                        a.pop(Gpr::Rcx); // dst
                        if !mem_is_64(mem_idx) { a.mov_rr32(Gpr::Rcx, Gpr::Rcx); }
                        stack_height = stack_height.saturating_sub(3);
                        a.mov_ri32(Gpr::Rdx, mem_idx as i32);
                        a.mov_ri32(Gpr::Rsi, data_idx as i32);
                        a.mov_rr64(Gpr::Rdi, Gpr::R12);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(wasm_x32_memory_init as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        a.test_rr32(Gpr::Rax, Gpr::Rax);
                        a.jcc(Cond::E, trap_oob);
                        need_oob_stub = true;
                    }
                    9 => {
                        let data_idx = r.read_u32_leb()?;
                        a.mov_ri32(Gpr::Rsi, data_idx as i32);
                        a.mov_rr64(Gpr::Rdi, Gpr::R12);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(wasm_x32_data_drop as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                    }
                    10 => {
                        let dst_mem = r.read_u32_leb()?;
                        let src_mem = r.read_u32_leb()?;
                        a.pop(Gpr::R9);  // len
                        a.pop(Gpr::R8);  // src
                        a.pop(Gpr::Rcx); // dst
                        if !mem_is_64(dst_mem) { a.mov_rr32(Gpr::Rcx, Gpr::Rcx); }
                        if !mem_is_64(src_mem) { a.mov_rr32(Gpr::R8, Gpr::R8); }
                        if !mem_is_64(dst_mem) && !mem_is_64(src_mem) { a.mov_rr32(Gpr::R9, Gpr::R9); }
                        stack_height = stack_height.saturating_sub(3);
                        a.mov_ri32(Gpr::Rdx, src_mem as i32);
                        a.mov_ri32(Gpr::Rsi, dst_mem as i32);
                        a.mov_rr64(Gpr::Rdi, Gpr::R12);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(wasm_x32_memory_copy as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        a.test_rr32(Gpr::Rax, Gpr::Rax);
                        a.jcc(Cond::E, trap_oob);
                        need_oob_stub = true;
                    }
                    11 => {
                        let mem_idx = r.read_u32_leb()?;
                        a.pop(Gpr::R8);  // len
                        a.pop(Gpr::Rcx); // val
                        a.pop(Gpr::Rdx); // dst
                        if !mem_is_64(mem_idx) { a.mov_rr32(Gpr::R8, Gpr::R8); a.mov_rr32(Gpr::Rdx, Gpr::Rdx); }
                        stack_height = stack_height.saturating_sub(3);
                        a.mov_ri32(Gpr::Rsi, mem_idx as i32);
                        a.mov_rr64(Gpr::Rdi, Gpr::R12);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(wasm_x32_memory_fill as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        a.test_rr32(Gpr::Rax, Gpr::Rax);
                        a.jcc(Cond::E, trap_oob);
                        need_oob_stub = true;
                    }
                    12 => {
                        let elem_idx = r.read_u32_leb()?;
                        let table_idx = r.read_u32_leb()?;
                        a.pop(Gpr::R9);  // len
                        a.pop(Gpr::R8);  // src
                        a.pop(Gpr::Rcx); // dst
                        stack_height = stack_height.saturating_sub(3);
                        a.mov_ri32(Gpr::Rdx, table_idx as i32);
                        a.mov_ri32(Gpr::Rsi, elem_idx as i32);
                        a.mov_rr64(Gpr::Rdi, Gpr::R12);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(wasm_x32_table_init as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        a.test_rr32(Gpr::Rax, Gpr::Rax);
                        a.jcc(Cond::E, trap_oob);
                        need_oob_stub = true;
                    }
                    13 => {
                        let elem_idx = r.read_u32_leb()?;
                        a.mov_ri32(Gpr::Rsi, elem_idx as i32);
                        a.mov_rr64(Gpr::Rdi, Gpr::R12);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(wasm_x32_elem_drop as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                    }
                    14 => {
                        let dst_tbl = r.read_u32_leb()?;
                        let src_tbl = r.read_u32_leb()?;
                        a.pop(Gpr::R9);  // len
                        a.pop(Gpr::R8);  // src
                        a.pop(Gpr::Rcx); // dst
                        stack_height = stack_height.saturating_sub(3);
                        a.mov_ri32(Gpr::Rdx, src_tbl as i32);
                        a.mov_ri32(Gpr::Rsi, dst_tbl as i32);
                        a.mov_rr64(Gpr::Rdi, Gpr::R12);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(wasm_x32_table_copy as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        a.test_rr32(Gpr::Rax, Gpr::Rax);
                        a.jcc(Cond::E, trap_oob);
                        need_oob_stub = true;
                    }
                    15 => {
                        // table.grow table_idx: (val, delta) -> i32
                        let table_idx = r.read_u32_leb()?;
                        a.pop(Gpr::Rcx); // delta
                        a.pop(Gpr::Rdx); // init_val
                        stack_height = stack_height.saturating_sub(1);
                        a.mov_ri32(Gpr::Rsi, table_idx as i32);
                        a.mov_rr64(Gpr::Rdi, Gpr::R12);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(wasm_x32_table_grow as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        a.push(Gpr::Rax);
                    }
                    16 => {
                        // table.size table_idx: () -> i32
                        let table_idx = r.read_u32_leb()?;
                        a.mov_ri32(Gpr::Rsi, table_idx as i32);
                        a.mov_rr64(Gpr::Rdi, Gpr::R12);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(wasm_x32_table_size as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        a.push(Gpr::Rax);
                        stack_height += 1;
                    }
                    17 => {
                        // table.fill table_idx: (dst, val, len) -> ()
                        let table_idx = r.read_u32_leb()?;
                        a.pop(Gpr::R8);  // len
                        a.pop(Gpr::Rcx); // val
                        a.pop(Gpr::Rdx); // dst
                        stack_height = stack_height.saturating_sub(3);
                        a.mov_ri32(Gpr::Rsi, table_idx as i32);
                        a.mov_rr64(Gpr::Rdi, Gpr::R12);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(wasm_x32_table_fill as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        a.test_rr32(Gpr::Rax, Gpr::Rax);
                        a.jcc(Cond::E, trap_oob);
                        need_oob_stub = true;
                    }
                    other => return Err(format!("unsupported 0xFC sub-opcode {}", other)),
                }
            }
            0xD0 => {
                // ref.null heaptype
                let _ = r.read_i64_leb()?;
                a.mov_ri64(Gpr::Rax, u64::MAX);
                a.push(Gpr::Rax);
                stack_height += 1;
                last_was_v128 = false;
            }
            0xD1 => {
                // ref.is_null
                a.pop(Gpr::Rax);
                a.cmp_ri64(Gpr::Rax, -1);
                a.setcc(Cond::E, Gpr::Rax);
                a.push(Gpr::Rax);
                last_was_v128 = false;
            }
            0xD2 => {
                // ref.func funcidx
                let fidx = r.read_u32_leb()?;
                a.mov_ri64(Gpr::Rax, fidx as u64);
                a.push(Gpr::Rax);
                stack_height += 1;
                last_was_v128 = false;
            }
            0xD3 => {
                // ref.eq: (ref, ref) -> i32
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                stack_height = stack_height.saturating_sub(1);
                a.cmp_rr64(Gpr::Rax, Gpr::Rcx);
                a.setcc(Cond::E, Gpr::Rax);
                a.push(Gpr::Rax);
                last_was_v128 = false;
            }
            0xD4 => {
                // ref.as_non_null
                a.mov_rm64(Gpr::Rax, Gpr::Rsp, 0);
                a.cmp_ri32(Gpr::Rax, -1);
                a.jcc(Cond::E, trap_indirect);
                need_indirect_stub = true;
            }
            0xD5 => {
                // br_on_null labelidx: if top == -1, pop null and branch; else keep ref
                let depth = r.read_u32_leb()? as usize;
                let skip = a.create_label();
                a.mov_rm64(Gpr::Rax, Gpr::Rsp, 0);
                a.cmp_ri32(Gpr::Rax, -1);
                a.jcc(Cond::Ne, skip);
                a.pop(Gpr::Rax); // pop null
                let idx = ctrl.len().saturating_sub(1 + depth);
                let tf = ctrl[idx];
                emit_unwind_and_jmp(&mut a, &tf, try_depth);
                a.bind_label(skip);
            }
            0xD6 => {
                // br_on_non_null labelidx: if top != -1, branch keeping ref; else pop null and fall through
                let depth = r.read_u32_leb()? as usize;
                let fall = a.create_label();
                a.mov_rm64(Gpr::Rax, Gpr::Rsp, 0);
                a.cmp_ri32(Gpr::Rax, -1);
                a.jcc(Cond::E, fall);
                let idx = ctrl.len().saturating_sub(1 + depth);
                let tf = ctrl[idx];
                emit_unwind_and_jmp(&mut a, &tf, try_depth);
                a.bind_label(fall);
                a.pop(Gpr::Rax); // pop null
                stack_height = stack_height.saturating_sub(1);
            }
            0xFB => {
                let sub = r.read_u32_leb()?;
                match sub {
                    0 => {
                        // struct.new type_idx
                        let type_idx = r.read_u32_leb()?;
                        let fields = match module.gc_types.get(type_idx as usize) {
                            Some(GcTypeDef::Struct(f)) => f,
                            _ => return Err(format!("invalid struct type {}", type_idx)),
                        };
                        if fields.iter().any(|f| matches!(f, StorageType::Val(ValType::V128))) {
                            return Err("v128 struct field not supported".into());
                        }
                        let n = fields.len();
                        for i in 0..(n / 2) {
                            let j = n - 1 - i;
                            a.mov_rm64(Gpr::Rax, Gpr::Rsp, (i * 8) as i32);
                            a.mov_rm64(Gpr::Rcx, Gpr::Rsp, (j * 8) as i32);
                            a.mov_mr64(Gpr::Rsp, (i * 8) as i32, Gpr::Rcx);
                            a.mov_mr64(Gpr::Rsp, (j * 8) as i32, Gpr::Rax);
                        }
                        a.mov_rr64(Gpr::Rdx, Gpr::Rsp); // vals_ptr
                        a.mov_ri32(Gpr::Rcx, n as i32); // n_fields
                        a.mov_ri32(Gpr::Rsi, type_idx as i32);
                        a.mov_rr64(Gpr::Rdi, Gpr::R12);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(wasm_x32_struct_new as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        if n > 0 {
                            a.add_ri64(Gpr::Rsp, (n * 8) as i32);
                        }
                        a.push(Gpr::Rax);
                        stack_height = stack_height.saturating_sub(n) + 1;
                        last_was_v128 = false;
                    }
                    1 => {
                        // struct.new_default type_idx
                        let type_idx = r.read_u32_leb()?;
                        let fields = match module.gc_types.get(type_idx as usize) {
                            Some(GcTypeDef::Struct(f)) => f,
                            _ => return Err(format!("invalid struct type {}", type_idx)),
                        };
                        if fields.iter().any(|f| matches!(f, StorageType::Val(ValType::V128))) {
                            return Err("v128 struct field not supported".into());
                        }
                        let mut ref_mask = 0u64;
                        for (i, f) in fields.iter().enumerate() {
                            if i < 64 && matches!(f, StorageType::Val(ValType::FuncRef | ValType::ExternRef)) {
                                ref_mask |= 1u64 << i;
                            }
                        }
                        a.mov_ri64(Gpr::Rcx, ref_mask);
                        a.mov_ri32(Gpr::Rdx, fields.len() as i32);
                        a.mov_ri32(Gpr::Rsi, type_idx as i32);
                        a.mov_rr64(Gpr::Rdi, Gpr::R12);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(wasm_x32_struct_new_default as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        a.push(Gpr::Rax);
                        stack_height += 1;
                        last_was_v128 = false;
                    }
                    2 | 3 | 4 => {
                        // struct.get (2), struct.get_s (3), struct.get_u (4)
                        let type_idx = r.read_u32_leb()?;
                        let field_idx = r.read_u32_leb()?;
                        let fty = match module.gc_types.get(type_idx as usize) {
                            Some(GcTypeDef::Struct(f)) => f.get(field_idx as usize).copied(),
                            _ => None,
                        }.ok_or_else(|| format!("invalid struct field {}:{}", type_idx, field_idx))?;
                        if matches!(fty, StorageType::Val(ValType::V128)) {
                            return Err("v128 struct.get not supported".into());
                        }
                        let mode: i32 = match (sub, fty) {
                            (3, StorageType::I8) => 1,
                            (4, StorageType::I8) => 2,
                            (3, StorageType::I16) => 3,
                            (4, StorageType::I16) => 4,
                            _ => 0,
                        };
                        a.pop(Gpr::Rsi); // obj_ref
                        a.sub_ri64(Gpr::Rsp, 8);
                        a.mov_rr64(Gpr::R8, Gpr::Rsp); // out_val
                        a.mov_ri32(Gpr::Rcx, mode);
                        a.mov_ri32(Gpr::Rdx, field_idx as i32);
                        a.mov_rr64(Gpr::Rdi, Gpr::R12);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(wasm_x32_struct_get as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        a.test_rr32(Gpr::Rax, Gpr::Rax);
                        a.jcc(Cond::E, trap_indirect);
                        need_indirect_stub = true;
                        last_was_v128 = false;
                    }
                    5 => {
                        // struct.set type_idx field_idx
                        let _type_idx = r.read_u32_leb()?;
                        let field_idx = r.read_u32_leb()?;
                        a.pop(Gpr::Rcx); // val
                        a.pop(Gpr::Rsi); // obj_ref
                        stack_height = stack_height.saturating_sub(2);
                        a.mov_ri32(Gpr::Rdx, field_idx as i32);
                        a.mov_rr64(Gpr::Rdi, Gpr::R12);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(wasm_x32_struct_set as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        a.test_rr32(Gpr::Rax, Gpr::Rax);
                        a.jcc(Cond::E, trap_indirect);
                        need_indirect_stub = true;
                        last_was_v128 = false;
                    }
                    6 => {
                        // array.new type_idx: (init_val, len) -> arrayref
                        let type_idx = r.read_u32_leb()?;
                        a.pop(Gpr::Rcx); // len
                        a.pop(Gpr::Rdx); // init_val
                        stack_height = stack_height.saturating_sub(1);
                        a.mov_ri32(Gpr::Rsi, type_idx as i32);
                        a.mov_rr64(Gpr::Rdi, Gpr::R12);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(wasm_x32_array_new as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        a.push(Gpr::Rax);
                        last_was_v128 = false;
                    }
                    7 => {
                        // array.new_default type_idx: (len) -> arrayref
                        let type_idx = r.read_u32_leb()?;
                        let elem = match module.gc_types.get(type_idx as usize) {
                            Some(GcTypeDef::Array(e)) => *e,
                            _ => return Err(format!("invalid array type {}", type_idx)),
                        };
                        let init_val: u64 = if matches!(elem, StorageType::Val(ValType::FuncRef | ValType::ExternRef)) {
                            u64::MAX
                        } else {
                            0
                        };
                        a.pop(Gpr::Rcx); // len
                        if elem == StorageType::Val(ValType::V128) {
                            // 2 i64 words per v128 element: shl ecx, 1
                            a.emit_u8(0xD1); a.emit_u8(0xE1);
                        }
                        a.mov_ri64(Gpr::Rdx, init_val);
                        a.mov_ri32(Gpr::Rsi, type_idx as i32);
                        a.mov_rr64(Gpr::Rdi, Gpr::R12);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(wasm_x32_array_new as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        a.push(Gpr::Rax);
                        last_was_v128 = false;
                    }
                    8 => {
                        // array.new_fixed type_idx len
                        let type_idx = r.read_u32_leb()?;
                        let len = r.read_u32_leb()? as usize;
                        for i in 0..(len / 2) {
                            let j = len - 1 - i;
                            a.mov_rm64(Gpr::Rax, Gpr::Rsp, (i * 8) as i32);
                            a.mov_rm64(Gpr::Rcx, Gpr::Rsp, (j * 8) as i32);
                            a.mov_mr64(Gpr::Rsp, (i * 8) as i32, Gpr::Rcx);
                            a.mov_mr64(Gpr::Rsp, (j * 8) as i32, Gpr::Rax);
                        }
                        a.mov_rr64(Gpr::Rdx, Gpr::Rsp);
                        a.mov_ri32(Gpr::Rcx, len as i32);
                        a.mov_ri32(Gpr::Rsi, type_idx as i32);
                        a.mov_rr64(Gpr::Rdi, Gpr::R12);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(wasm_x32_array_new_fixed as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        if len > 0 {
                            a.add_ri64(Gpr::Rsp, (len * 8) as i32);
                        }
                        a.push(Gpr::Rax);
                        stack_height = stack_height.saturating_sub(len) + 1;
                        last_was_v128 = false;
                    }
                    9 => {
                        // array.new_data type_idx data_idx: (src_off, len) -> arrayref
                        let type_idx = r.read_u32_leb()?;
                        let data_idx = r.read_u32_leb()?;
                        let elem_bytes: i32 = match module.gc_types.get(type_idx as usize) {
                            Some(GcTypeDef::Array(StorageType::I8)) => 1,
                            Some(GcTypeDef::Array(StorageType::I16)) => 2,
                            Some(GcTypeDef::Array(StorageType::Val(ValType::I32 | ValType::F32))) => 4,
                            Some(GcTypeDef::Array(StorageType::Val(ValType::I64 | ValType::F64))) => 8,
                            Some(GcTypeDef::Array(StorageType::Val(ValType::V128))) => 16,
                            _ => return Err(format!("invalid array.new_data type {}", type_idx)),
                        };
                        a.pop(Gpr::R9); // len
                        a.pop(Gpr::R8); // src_off
                        stack_height = stack_height.saturating_sub(1);
                        a.mov_ri32(Gpr::Rcx, elem_bytes);
                        a.mov_ri32(Gpr::Rdx, data_idx as i32);
                        a.mov_ri32(Gpr::Rsi, type_idx as i32);
                        a.mov_rr64(Gpr::Rdi, Gpr::R12);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(wasm_x32_array_new_data as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        // cmp rax, -1; je trap_oob
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xF8); a.emit_u8(0xFF);
                        a.jcc(Cond::E, trap_oob);
                        need_oob_stub = true;
                        a.push(Gpr::Rax);
                        last_was_v128 = false;
                    }
                    10 => {
                        // array.new_elem type_idx elem_idx: (src_off, len) -> arrayref
                        let type_idx = r.read_u32_leb()?;
                        let elem_idx = r.read_u32_leb()?;
                        a.pop(Gpr::R8);  // len
                        a.pop(Gpr::Rcx); // src_off
                        stack_height = stack_height.saturating_sub(1);
                        a.mov_ri32(Gpr::Rdx, elem_idx as i32);
                        a.mov_ri32(Gpr::Rsi, type_idx as i32);
                        a.mov_rr64(Gpr::Rdi, Gpr::R12);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(wasm_x32_array_new_elem as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        // cmp rax, -1; je trap_oob
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xF8); a.emit_u8(0xFF);
                        a.jcc(Cond::E, trap_oob);
                        need_oob_stub = true;
                        a.push(Gpr::Rax);
                        last_was_v128 = false;
                    }
                    11 | 12 | 13 => {
                        // array.get (11), array.get_s (12), array.get_u (13)
                        let type_idx = r.read_u32_leb()?;
                        let elem = match module.gc_types.get(type_idx as usize) {
                            Some(GcTypeDef::Array(e)) => *e,
                            _ => return Err(format!("invalid array type {}", type_idx)),
                        };
                        let is_v128 = elem == StorageType::Val(ValType::V128);
                        let mode: i32 = match (sub, elem) {
                            (12, StorageType::I8) => 1,
                            (13, StorageType::I8) => 2,
                            (12, StorageType::I16) => 3,
                            (13, StorageType::I16) => 4,
                            (11, StorageType::Val(ValType::V128)) => 5,
                            _ => 0,
                        };
                        a.pop(Gpr::Rdx); // idx
                        a.pop(Gpr::Rsi); // obj_ref
                        if is_v128 {
                            a.sub_ri64(Gpr::Rsp, 16);
                        } else {
                            stack_height = stack_height.saturating_sub(1);
                            a.sub_ri64(Gpr::Rsp, 8);
                        }
                        a.mov_rr64(Gpr::R8, Gpr::Rsp);
                        a.mov_ri32(Gpr::Rcx, mode);
                        a.mov_rr64(Gpr::Rdi, Gpr::R12);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(wasm_x32_array_get as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        a.test_rr32(Gpr::Rax, Gpr::Rax);
                        a.jcc(Cond::E, trap_oob);
                        need_oob_stub = true;
                        last_was_v128 = is_v128;
                    }
                    14 => {
                        // array.set type_idx: (obj_ref, idx, val)
                        let _type_idx = r.read_u32_leb()?;
                        a.pop(Gpr::Rcx); // val
                        a.pop(Gpr::Rdx); // idx
                        a.pop(Gpr::Rsi); // obj_ref
                        stack_height = stack_height.saturating_sub(3);
                        a.mov_rr64(Gpr::Rdi, Gpr::R12);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(wasm_x32_array_set as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        a.test_rr32(Gpr::Rax, Gpr::Rax);
                        a.jcc(Cond::E, trap_oob);
                        need_oob_stub = true;
                        last_was_v128 = false;
                    }
                    15 => {
                        // array.len: (obj_ref) -> i32
                        a.pop(Gpr::Rsi);
                        a.sub_ri64(Gpr::Rsp, 8);
                        a.mov_rr64(Gpr::Rdx, Gpr::Rsp);
                        a.mov_rr64(Gpr::Rdi, Gpr::R12);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(wasm_x32_array_len as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        a.test_rr32(Gpr::Rax, Gpr::Rax);
                        a.jcc(Cond::E, trap_indirect);
                        need_indirect_stub = true;
                        last_was_v128 = false;
                    }
                    16 => {
                        // array.fill type_idx: (obj_ref, dst, val, len)
                        let _type_idx = r.read_u32_leb()?;
                        a.pop(Gpr::R8);  // len
                        a.pop(Gpr::Rcx); // val
                        a.pop(Gpr::Rdx); // dst
                        a.pop(Gpr::Rsi); // obj_ref
                        stack_height = stack_height.saturating_sub(4);
                        a.mov_rr64(Gpr::Rdi, Gpr::R12);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(wasm_x32_array_fill as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        a.test_rr32(Gpr::Rax, Gpr::Rax);
                        a.jcc(Cond::E, trap_oob);
                        need_oob_stub = true;
                        last_was_v128 = false;
                    }
                    17 => {
                        // array.copy dst_type src_type: (dst_ref, dst_idx, src_ref, src_idx, len)
                        let _dst_ty = r.read_u32_leb()?;
                        let _src_ty = r.read_u32_leb()?;
                        a.pop(Gpr::R9);  // len
                        a.pop(Gpr::R8);  // src_idx
                        a.pop(Gpr::Rcx); // src_ref
                        a.pop(Gpr::Rdx); // dst_idx
                        a.pop(Gpr::Rsi); // dst_ref
                        stack_height = stack_height.saturating_sub(5);
                        a.mov_rr64(Gpr::Rdi, Gpr::R12);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(wasm_x32_array_copy as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        a.test_rr32(Gpr::Rax, Gpr::Rax);
                        a.jcc(Cond::E, trap_oob);
                        need_oob_stub = true;
                        last_was_v128 = false;
                    }
                    18 => {
                        // array.init_data type_idx data_idx: (dst_ref, dst_idx, src_off, len)
                        let type_idx = r.read_u32_leb()?;
                        let data_idx = r.read_u32_leb()?;
                        let elem_bytes: u64 = match module.gc_types.get(type_idx as usize) {
                            Some(GcTypeDef::Array(StorageType::I8)) => 1,
                            Some(GcTypeDef::Array(StorageType::I16)) => 2,
                            Some(GcTypeDef::Array(StorageType::Val(ValType::I32 | ValType::F32))) => 4,
                            Some(GcTypeDef::Array(StorageType::Val(ValType::I64 | ValType::F64))) => 8,
                            Some(GcTypeDef::Array(StorageType::Val(ValType::V128))) => 16,
                            _ => return Err(format!("invalid array.init_data type {}", type_idx)),
                        };
                        a.pop(Gpr::R9);  // len
                        a.pop(Gpr::R8);  // src_off
                        a.pop(Gpr::Rdx); // dst_idx
                        a.pop(Gpr::Rsi); // dst_ref
                        stack_height = stack_height.saturating_sub(4);
                        let packed: u64 = (data_idx as u64) | (elem_bytes << 32);
                        a.mov_ri64(Gpr::Rcx, packed);
                        a.mov_rr64(Gpr::Rdi, Gpr::R12);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(wasm_x32_array_init_data as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        a.test_rr32(Gpr::Rax, Gpr::Rax);
                        a.jcc(Cond::E, trap_oob);
                        need_oob_stub = true;
                        last_was_v128 = false;
                    }
                    19 => {
                        // array.init_elem type_idx elem_idx: (dst_ref, dst_idx, src_off, len)
                        let _type_idx = r.read_u32_leb()?;
                        let elem_idx = r.read_u32_leb()?;
                        a.pop(Gpr::R9);  // len
                        a.pop(Gpr::R8);  // src_off
                        a.pop(Gpr::Rdx); // dst_idx
                        a.pop(Gpr::Rsi); // dst_ref
                        stack_height = stack_height.saturating_sub(4);
                        a.mov_ri32(Gpr::Rcx, elem_idx as i32);
                        a.mov_rr64(Gpr::Rdi, Gpr::R12);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(wasm_x32_array_init_elem as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        a.test_rr32(Gpr::Rax, Gpr::Rax);
                        a.jcc(Cond::E, trap_oob);
                        need_oob_stub = true;
                        last_was_v128 = false;
                    }
                    20 | 21 => {
                        // ref.test (20, non-null) / ref.test null (21, nullable)
                        let ht = r.read_i64_leb()?;
                        let nullable = if sub == 21 { 1 } else { 0 };
                        a.pop(Gpr::Rsi); // val
                        a.mov_ri32(Gpr::Rcx, nullable);
                        a.mov_ri64(Gpr::Rdx, ht as u64);
                        a.mov_rr64(Gpr::Rdi, Gpr::R12);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(wasm_x32_ref_test as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        a.push(Gpr::Rax);
                        last_was_v128 = false;
                    }
                    22 | 23 => {
                        // ref.cast (22, non-null) / ref.cast null (23, nullable)
                        let ht = r.read_i64_leb()?;
                        let nullable = if sub == 23 { 1 } else { 0 };
                        a.mov_rm64(Gpr::Rsi, Gpr::Rsp, 0); // peek val
                        a.mov_ri32(Gpr::Rcx, nullable);
                        a.mov_ri64(Gpr::Rdx, ht as u64);
                        a.mov_rr64(Gpr::Rdi, Gpr::R12);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(wasm_x32_ref_test as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        a.test_rr32(Gpr::Rax, Gpr::Rax);
                        a.jcc(Cond::E, trap_indirect);
                        need_indirect_stub = true;
                        last_was_v128 = false;
                    }
                    24 | 25 => {
                        // br_on_cast (24) / br_on_cast_fail (25)
                        let flags = r.read_u8()?;
                        let depth = r.read_u32_leb()? as usize;
                        let _src_ht = r.read_i64_leb()?;
                        let dst_ht = r.read_i64_leb()?;
                        let dst_nullable = ((flags >> 1) & 1) as i32;
                        a.mov_rm64(Gpr::Rsi, Gpr::Rsp, 0); // peek val
                        a.mov_ri32(Gpr::Rcx, dst_nullable);
                        a.mov_ri64(Gpr::Rdx, dst_ht as u64);
                        a.mov_rr64(Gpr::Rdi, Gpr::R12);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(wasm_x32_ref_test as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        let skip = a.create_label();
                        a.test_rr32(Gpr::Rax, Gpr::Rax);
                        if sub == 24 {
                            // br_on_cast: branch if test != 0
                            a.jcc(Cond::E, skip);
                        } else {
                            // br_on_cast_fail: branch if test == 0
                            a.jcc(Cond::Ne, skip);
                        }
                        let idx = ctrl.len().saturating_sub(1 + depth);
                        let tf = ctrl[idx];
                        emit_unwind_and_jmp(&mut a, &tf, try_depth);
                        a.bind_label(skip);
                        last_was_v128 = false;
                    }
                    26 | 27 => {
                        // any.convert_extern (26) / extern.convert_any (27): identity on 64-bit tagged refs
                    }
                    28 => {
                        // ref.i31: i32 -> 0x4000_0000_0000_0000 | (val & 0x7fff_ffff)
                        a.pop(Gpr::Rax);
                        a.emit_u8(0x25); a.emit_i32(0x7FFF_FFFFu32 as i32); // and eax, 0x7fffffff
                        a.mov_ri64(Gpr::Rcx, 0x4000_0000_0000_0000u64);
                        a.or_rr64(Gpr::Rax, Gpr::Rcx);
                        a.push(Gpr::Rax);
                        last_was_v128 = false;
                    }
                    29 => {
                        // i31.get_s: trap if null (-1), else sign-extend 31 bits
                        a.pop(Gpr::Rax);
                        a.cmp_ri32(Gpr::Rax, -1);
                        a.jcc(Cond::E, trap_indirect);
                        need_indirect_stub = true;
                        a.emit_u8(0xC1); a.emit_u8(0xE0); a.emit_u8(0x01); // shl eax, 1
                        a.emit_u8(0xC1); a.emit_u8(0xF8); a.emit_u8(0x01); // sar eax, 1
                        a.push(Gpr::Rax);
                        last_was_v128 = false;
                    }
                    30 => {
                        // i31.get_u: trap if null (-1), else zero-extend 31 bits
                        a.pop(Gpr::Rax);
                        a.cmp_ri32(Gpr::Rax, -1);
                        a.jcc(Cond::E, trap_indirect);
                        need_indirect_stub = true;
                        a.emit_u8(0x25); a.emit_i32(0x7FFF_FFFFu32 as i32); // and eax, 0x7fffffff
                        a.push(Gpr::Rax);
                        last_was_v128 = false;
                    }
                    other => return Err(format!("unsupported 0xFB GC sub-opcode {}", other)),
                }
            }
            0xFD => {
                let simd_op = r.read_u32_leb()?;
                match simd_op {
                    0 => {
                        let align = r.read_u32_leb()?;
                        if (align & 0x40) != 0 { return Err("multi-memory not supported".into()); }
                        let offset = read_mem_offset(&mut r)?;
                        a.pop(Gpr::R11);
                        let disp = emit_mem_check(&mut a, offset, 16, &mut need_oob_stub);
                        a.mov_rm64_idx(Gpr::Rax, Gpr::R14, Gpr::R11, disp + 8);
                        a.push(Gpr::Rax);
                        a.mov_rm64_idx(Gpr::Rax, Gpr::R14, Gpr::R11, disp);
                        a.push(Gpr::Rax);
                        stack_height += 1;
                        last_was_v128 = true;
                    }
                    11 => {
                        let align = r.read_u32_leb()?;
                        if (align & 0x40) != 0 { return Err("multi-memory not supported".into()); }
                        let offset = read_mem_offset(&mut r)?;
                        a.pop(Gpr::Rax);
                        a.pop(Gpr::Rcx);
                        a.pop(Gpr::R11);
                        stack_height = stack_height.saturating_sub(3);
                        let disp = emit_mem_check(&mut a, offset, 16, &mut need_oob_stub);
                        a.mov_mr64_idx(Gpr::R14, Gpr::R11, disp, Gpr::Rax);
                        a.mov_mr64_idx(Gpr::R14, Gpr::R11, disp + 8, Gpr::Rcx);
                        last_was_v128 = false;
                    }
                    12 => {
                        let imm = r.read_bytes(16)?;
                        let lo = u64::from_le_bytes(imm[0..8].try_into().unwrap());
                        let hi = u64::from_le_bytes(imm[8..16].try_into().unwrap());
                        a.mov_ri64(Gpr::Rax, hi);
                        a.push(Gpr::Rax);
                        a.mov_ri64(Gpr::Rax, lo);
                        a.push(Gpr::Rax);
                        stack_height += 2;
                        last_was_v128 = true;
                    }
                    15..=20 => {
                        a.pop(Gpr::Rsi);
                        a.sub_ri64(Gpr::Rsp, 16);
                        a.mov_rr64(Gpr::Rdx, Gpr::Rsp);
                        a.mov_ri32(Gpr::Rdi, simd_op as i32);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(simd::simd_splat as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        stack_height += 1;
                        last_was_v128 = true;
                    }
                    21 | 22 | 24 | 25 | 27 | 29 | 31 | 33 => {
                        let lane = r.read_u8()?;
                        a.mov_rr64(Gpr::Rdx, Gpr::Rsp);
                        a.mov_ri32(Gpr::Rsi, lane as i32);
                        a.mov_ri32(Gpr::Rdi, simd_op as i32);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(simd::simd_extract_lane as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        a.add_ri64(Gpr::Rsp, 16);
                        a.push(Gpr::Rax);
                        stack_height = stack_height.saturating_sub(1);
                        last_was_v128 = false;
                    }
                    op if simd::is_supported_unop(op) => {
                        a.mov_rr64(Gpr::Rdx, Gpr::Rsp);
                        a.mov_rr64(Gpr::Rsi, Gpr::Rsp);
                        a.mov_ri32(Gpr::Rdi, op as i32);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(simd::simd_unop as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        last_was_v128 = true;
                    }
                    op if simd::is_supported_binop(op) => {
                        a.mov_rr64(Gpr::Rsi, Gpr::Rsp);
                        a.add_ri64(Gpr::Rsi, 16);
                        a.mov_rr64(Gpr::Rcx, Gpr::Rsi);
                        a.mov_rr64(Gpr::Rdx, Gpr::Rsp);
                        a.mov_ri32(Gpr::Rdi, op as i32);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(simd::simd_binop as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        a.add_ri64(Gpr::Rsp, 16);
                        stack_height = stack_height.saturating_sub(2);
                        last_was_v128 = true;
                    }
                    op if simd::is_supported_v128_to_i32(op) => {
                        a.mov_rr64(Gpr::Rsi, Gpr::Rsp);
                        a.mov_ri32(Gpr::Rdi, op as i32);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(simd::simd_v128_to_i32 as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        a.add_ri64(Gpr::Rsp, 16);
                        a.push(Gpr::Rax);
                        stack_height = stack_height.saturating_sub(1);
                        last_was_v128 = false;
                    }
                    1..=10 | 92 | 93 => {
                        let align = r.read_u32_leb()?;
                        if (align & 0x40) != 0 { return Err("multi-memory not supported".into()); }
                        let offset = read_mem_offset(&mut r)?;
                        let size: u64 = match simd_op {
                            7 => 1,
                            8 => 2,
                            9 | 92 => 4,
                            _ => 8,
                        };
                        a.pop(Gpr::R11);
                        let disp = emit_mem_check(&mut a, offset, size, &mut need_oob_stub);
                        match size {
                            1 => a.movzx_rm8_idx(Gpr::Rsi, Gpr::R14, Gpr::R11, disp, false),
                            2 => a.movzx_rm16_idx(Gpr::Rsi, Gpr::R14, Gpr::R11, disp, false),
                            4 => a.mov_rm32_idx(Gpr::Rsi, Gpr::R14, Gpr::R11, disp),
                            _ => a.mov_rm64_idx(Gpr::Rsi, Gpr::R14, Gpr::R11, disp),
                        }
                        a.sub_ri64(Gpr::Rsp, 16);
                        a.mov_rr64(Gpr::Rdx, Gpr::Rsp);
                        a.mov_ri32(Gpr::Rdi, simd_op as i32);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(simd::simd_load_transform as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        stack_height += 1;
                        prev_was_v128 = last_was_v128;
                        last_was_v128 = true;
                    }
                    84..=87 => {
                        // v128.load8/16/32/64_lane
                        let align = r.read_u32_leb()?;
                        if (align & 0x40) != 0 { return Err("multi-memory not supported".into()); }
                        let offset = read_mem_offset(&mut r)?;
                        let lane = r.read_u8()?;
                        let (size, replace_op) = match simd_op {
                            84 => (1u64, 23u32),
                            85 => (2u64, 26u32),
                            86 => (4u64, 28u32),
                            _ => (8u64, 30u32),
                        };
                        a.mov_rm64(Gpr::R11, Gpr::Rsp, 16);
                        let disp = emit_mem_check(&mut a, offset, size, &mut need_oob_stub);
                        match simd_op {
                            84 => a.movzx_rm8_idx(Gpr::Rdx, Gpr::R14, Gpr::R11, disp, false),
                            85 => a.movzx_rm16_idx(Gpr::Rdx, Gpr::R14, Gpr::R11, disp, false),
                            86 => a.mov_rm32_idx(Gpr::Rdx, Gpr::R14, Gpr::R11, disp),
                            _ => a.mov_rm64_idx(Gpr::Rdx, Gpr::R14, Gpr::R11, disp),
                        }
                        // Shift v128 up by 8 bytes to pop addr underneath
                        a.mov_rm64(Gpr::Rax, Gpr::Rsp, 8);
                        a.mov_mr64(Gpr::Rsp, 16, Gpr::Rax);
                        a.mov_rm64(Gpr::Rax, Gpr::Rsp, 0);
                        a.mov_mr64(Gpr::Rsp, 8, Gpr::Rax);
                        a.add_ri64(Gpr::Rsp, 8);
                        a.mov_rr64(Gpr::Rcx, Gpr::Rsp);
                        a.mov_ri32(Gpr::Rsi, lane as i32);
                        a.mov_ri32(Gpr::Rdi, replace_op as i32);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(simd::simd_replace_lane as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        stack_height = stack_height.saturating_sub(1);
                        prev_was_v128 = last_was_v128;
                        last_was_v128 = true;
                    }
                    88..=91 => {
                        // v128.store8/16/32/64_lane
                        let align = r.read_u32_leb()?;
                        if (align & 0x40) != 0 { return Err("multi-memory not supported".into()); }
                        let offset = read_mem_offset(&mut r)?;
                        let lane = r.read_u8()?;
                        let (size, extract_op) = match simd_op {
                            88 => (1u64, 22u32),
                            89 => (2u64, 25u32),
                            90 => (4u64, 27u32),
                            _ => (8u64, 29u32),
                        };
                        a.mov_rr64(Gpr::Rdx, Gpr::Rsp);
                        a.mov_ri32(Gpr::Rsi, lane as i32);
                        a.mov_ri32(Gpr::Rdi, extract_op as i32);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(simd::simd_extract_lane as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        a.mov_rm64(Gpr::R11, Gpr::Rsp, 16);
                        a.add_ri64(Gpr::Rsp, 24);
                        stack_height = stack_height.saturating_sub(3);
                        let disp = emit_mem_check(&mut a, offset, size, &mut need_oob_stub);
                        match simd_op {
                            88 => a.mov_mr8_idx(Gpr::R14, Gpr::R11, disp, Gpr::Rax),
                            89 => a.mov_mr16_idx(Gpr::R14, Gpr::R11, disp, Gpr::Rax),
                            90 => a.mov_mr32_idx(Gpr::R14, Gpr::R11, disp, Gpr::Rax),
                            _ => a.mov_mr64_idx(Gpr::R14, Gpr::R11, disp, Gpr::Rax),
                        }
                        last_was_v128 = false;
                    }
                    13 => {
                        let lanes = r.read_bytes(16)?;
                        let lo = u64::from_le_bytes(lanes[0..8].try_into().unwrap());
                        let hi = u64::from_le_bytes(lanes[8..16].try_into().unwrap());
                        a.mov_rr64(Gpr::Rdi, Gpr::Rsp);
                        a.add_ri64(Gpr::Rdi, 16); // a_ptr (in-place out)
                        a.mov_rr64(Gpr::Rsi, Gpr::Rsp); // b_ptr
                        a.mov_ri64(Gpr::Rdx, lo);
                        a.mov_ri64(Gpr::Rcx, hi);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(simd::simd_shuffle as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        a.add_ri64(Gpr::Rsp, 16);
                        stack_height = stack_height.saturating_sub(2);
                        prev_was_v128 = last_was_v128;
                        last_was_v128 = true;
                    }
                    23 | 26 | 28 | 30 | 32 | 34 => {
                        let lane = r.read_u8()?;
                        a.pop(Gpr::Rdx); // val
                        a.mov_rr64(Gpr::Rcx, Gpr::Rsp); // ptr
                        a.mov_ri32(Gpr::Rsi, lane as i32);
                        a.mov_ri32(Gpr::Rdi, simd_op as i32);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(simd::simd_replace_lane as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        stack_height = stack_height.saturating_sub(1);
                        prev_was_v128 = last_was_v128;
                        last_was_v128 = true;
                    }
                    261..=264 | 275 => {
                        // Relaxed SIMD ternary ops: c at [rsp], b at [rsp+16], a at [rsp+32]
                        a.mov_ri32(Gpr::Rdi, simd_op as i32);
                        a.mov_rr64(Gpr::Rsi, Gpr::Rsp);
                        a.add_ri64(Gpr::Rsi, 32);
                        a.mov_rr64(Gpr::Rdx, Gpr::Rsp);
                        a.add_ri64(Gpr::Rdx, 16);
                        a.mov_rr64(Gpr::Rcx, Gpr::Rsp);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(simd::simd_ternary as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        a.add_ri64(Gpr::Rsp, 32);
                        stack_height = stack_height.saturating_sub(4);
                        prev_was_v128 = last_was_v128;
                        last_was_v128 = true;
                    }
                    82 | 265..=268 => {
                        // v128.bitselect / relaxed_laneselect: c at [rsp], b at [rsp+16], a at [rsp+32]
                        a.mov_rr64(Gpr::Rdi, Gpr::Rsp);
                        a.add_ri64(Gpr::Rdi, 32);
                        a.mov_rr64(Gpr::Rsi, Gpr::Rsp);
                        a.add_ri64(Gpr::Rsi, 16);
                        a.mov_rr64(Gpr::Rdx, Gpr::Rsp);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(simd::simd_bitselect as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        a.add_ri64(Gpr::Rsp, 32);
                        stack_height = stack_height.saturating_sub(4);
                        prev_was_v128 = last_was_v128;
                        last_was_v128 = true;
                    }
                    op if simd::is_supported_shift(op) => {
                        a.pop(Gpr::Rsi); // shift
                        a.mov_rr64(Gpr::Rdx, Gpr::Rsp); // ptr
                        a.mov_ri32(Gpr::Rdi, op as i32);
                        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                        a.call_external(simd::simd_shift as *const () as usize);
                        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
                        stack_height = stack_height.saturating_sub(1);
                        prev_was_v128 = last_was_v128;
                        last_was_v128 = true;
                    }
                    other => return Err(format!("unsupported simd128 opcode 0xFD {}", other)),
                }
            }
            other => return Err(format!("unsupported Wasm opcode 0x{:02X}", other)),
        }
    }

    // Epilogue: pop return value(s) into registers or TLS multi-return buffer
    if ftype.results.first() == Some(&ValType::V128) {
        a.pop(Gpr::Rax);
        a.pop(Gpr::Rdx);
    } else if !ftype.results.is_empty() && ftype.results.len() <= 4 {
        let ret_regs = [Gpr::Rax, Gpr::Rdx, Gpr::Rcx, Gpr::R8];
        for &reg in ret_regs[..ftype.results.len()].iter().rev() {
            a.pop(reg);
        }
    } else if ftype.results.len() > 4 {
        let nr = ftype.results.len();
        a.mov_rr64(Gpr::Rdi, Gpr::Rsp);
        a.mov_ri32(Gpr::Rsi, nr as i32);
        a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
        a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
        a.call_external(wasm_x32_multi_ret_store as *const () as usize);
        a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
        a.xor_rr32(Gpr::Rax, Gpr::Rax);
    } else {
        a.xor_rr32(Gpr::Rax, Gpr::Rax);
    }
    a.mov_rm64(Gpr::Rbx, Gpr::Rbp, -8);
    a.mov_rr64(Gpr::Rsp, Gpr::Rbp);
    a.pop(Gpr::Rbp);
    a.ret();

    if need_oob_stub {
        a.bind_label(trap_oob);
        a.ud2(TrapCode::MemoryOob);
    }
    if need_overflow_stub {
        a.bind_label(trap_overflow);
        a.ud2(TrapCode::IntOverflow);
    }
    if need_indirect_stub {
        a.bind_label(trap_indirect);
        a.ud2(TrapCode::Unreachable);
    }
    for pad in exn_pads {
        a.bind_label(pad.pad_label);
        let target_off = frame_size + (pad.target_frame.stack_height as i32) * 8;
        a.mov_rr64(Gpr::Rsp, Gpr::Rbp);
        if target_off > 0 {
            a.sub_ri64(Gpr::Rsp, target_off);
        }
        if pad.outer_try_depth > pad.target_frame.try_depth {
            a.mov_ri32(Gpr::Rdi, (pad.outer_try_depth - pad.target_frame.try_depth) as i32);
            a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
            a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
            a.call_external(wasm_x32_exn_pop_n as *const () as usize);
            a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
        }
        if pad.kind == 0 || pad.kind == 1 {
            let n_words: usize = module.tag_type_of(pad.tag_idx)
                .map(|ft| ft.params.iter().map(|v| if *v == ValType::V128 { 2 } else { 1 }).sum())
                .unwrap_or(0);
            if n_words > 0 {
                a.sub_ri64(Gpr::Rsp, (n_words * 8) as i32);
                a.mov_rr64(Gpr::Rdi, Gpr::Rsp);
                a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
                a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
                a.call_external(wasm_x32_exn_copy_payload as *const () as usize);
                a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
            }
        }
        if pad.kind == 1 || pad.kind == 3 {
            a.mov_rr64(Gpr::Rbx, Gpr::Rsp);
            a.emit_u8(0x48); a.emit_u8(0x83); a.emit_u8(0xE4); a.emit_u8(0xF0);
            a.call_external(wasm_x32_exn_get_ref as *const () as usize);
            a.mov_rr64(Gpr::Rsp, Gpr::Rbx);
            a.push(Gpr::Rax);
        }
        let target_label = match pad.target_frame.kind {
            BlockKind::Loop => pad.target_frame.start_label,
            _ => pad.target_frame.end_label,
        };
        a.jmp(target_label);
    }

    a.finalize();
    let machine_code_len = a.code.len();
    let trap_count = a.traps.len();
    let code = ExecutableCode::allocate_and_seal(&a.code, &a.traps, &a.relocs)?;
    Ok(CompiledFunction {
        code,
        machine_code_len,
        trap_count,
        callees,
        indirect_type_hashes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasm_x32_frontend::parse_module;
    use wasm_x32_runtime::{invoke_jit_i64, LinearMemory};
    use wasm_x32_simdutf::SimdUtfHelperTable;

    fn build_sum_loop_wasm() -> Vec<u8> {
        // (func (export "sum") (param $n i32) (result i32)
        //   (local $i i32) (local $acc i32)
        //   (block (loop
        //     local.get $i; local.get $n; i32.ge_u; br_if 1
        //     local.get $acc; local.get $i; i32.add; local.set $acc
        //     local.get $i; i32.const 1; i32.add; local.set $i
        //     br 0
        //   ))
        //   local.get $acc)
        let body = vec![
            0x01, 0x02, 0x7F, // 2 i32 locals ($i=1, $acc=2)
            0x02, 0x40, // block
            0x03, 0x40, // loop
            0x20, 0x01, 0x20, 0x00, 0x4F, 0x0D, 0x01, // i >=u n -> br_if 1
            0x20, 0x02, 0x20, 0x01, 0x6A, 0x21, 0x02, // acc += i
            0x20, 0x01, 0x41, 0x01, 0x6A, 0x21, 0x01, // i += 1
            0x0C, 0x00, // br 0
            0x0B, // end loop
            0x0B, // end block
            0x20, 0x02, // local.get $acc
            0x0B, // end func
        ];
        let mut w = vec![0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00];
        // Type 0: (i32) -> i32
        w.extend_from_slice(&[0x01, 0x06, 0x01, 0x60, 0x01, 0x7F, 0x01, 0x7F]);
        // Func 0: type 0
        w.extend_from_slice(&[0x03, 0x02, 0x01, 0x00]);
        // Export "sum" -> func 0
        w.extend_from_slice(&[0x07, 0x07, 0x01, 0x03, b's', b'u', b'm', 0x00, 0x00]);
        // Code section
        let sec_len = (1 + 1 + body.len()) as u8;
        w.extend_from_slice(&[0x0A, sec_len, 0x01, body.len() as u8]);
        w.extend_from_slice(&body);
        w
    }

    fn build_simdutf_intrinsic_wasm() -> Vec<u8> {
        // Imports env::utf8_validate(ptr: i32, len: i32) -> i32 as func 0
        // Exports check(ptr: i32, len: i32) -> i32 as func 1
        let mut w = vec![0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00];
        // Type 0: (i32, i32) -> i32
        w.extend_from_slice(&[0x01, 0x07, 0x01, 0x60, 0x02, 0x7F, 0x7F, 0x01, 0x7F]);
        // Import section: "env"."utf8_validate" func type 0
        let imp = b"\x01\x03env\x0dutf8_validate\x00\x00";
        w.push(0x02);
        w.push(imp.len() as u8);
        w.extend_from_slice(imp);
        // Func section: 1 local func of type 0 (func index 1)
        w.extend_from_slice(&[0x03, 0x02, 0x01, 0x00]);
        // Memory section: 1 page
        w.extend_from_slice(&[0x05, 0x03, 0x01, 0x00, 0x01]);
        // Export "check" -> func 1
        w.extend_from_slice(&[0x07, 0x09, 0x01, 0x05, b'c', b'h', b'e', b'c', b'k', 0x00, 0x01]);
        // Code: local.get 0, local.get 1, call 0, end
        let body = [0x00, 0x20, 0x00, 0x20, 0x01, 0x10, 0x00, 0x0B];
        w.extend_from_slice(&[0x0A, (2 + body.len()) as u8, 0x01, body.len() as u8]);
        w.extend_from_slice(&body);
        w
    }

    #[test]
    fn baseline_jit_executes_loop_with_upper_bit_poisoning() {
        let wasm = build_sum_loop_wasm();
        let m = parse_module(&wasm).unwrap();
        let cf = compile_function(
            &wasm,
            &m,
            FuncIdx(0),
            CompileOptions {
                poison_upper_bits: true,
            },
        )
        .unwrap();
        let tbl = SimdUtfHelperTable::resolve();
        let mut vmctx = VMContext::new(None, core::ptr::null_mut(), &tbl);
        let res = unsafe { invoke_jit_i64(cf.code.entry_ptr(), &mut vmctx, 100, 0) }.unwrap();
        assert_eq!(res as i32, 4950);
    }

    #[test]
    fn baseline_jit_direct_simdutf_intrinsic_and_oob_trap() {
        let wasm = build_simdutf_intrinsic_wasm();
        let m = parse_module(&wasm).unwrap();
        let cf = compile_function(
            &wasm,
            &m,
            FuncIdx(1),
            CompileOptions {
                poison_upper_bits: true,
            },
        )
        .unwrap();

        let mut mem = LinearMemory::new(1, Some(1)).unwrap();
        let valid = "Hello x32 JIT + simdutf 🚀!";
        mem.as_mut_slice()[64..64 + valid.len()].copy_from_slice(valid.as_bytes());
        mem.as_mut_slice()[256..258].copy_from_slice(&[0xFF, 0xFE]);

        let tbl = SimdUtfHelperTable::resolve();
        let mut vmctx = VMContext::new(Some(&mem), core::ptr::null_mut(), &tbl);

        let ok = unsafe {
            invoke_jit_i64(cf.code.entry_ptr(), &mut vmctx, 64, valid.len() as i64)
        }
        .unwrap();
        assert_eq!(ok, 1);

        let bad = unsafe { invoke_jit_i64(cf.code.entry_ptr(), &mut vmctx, 256, 2) }.unwrap();
        assert_eq!(bad, 0);

        // OOB must trap BEFORE entering C++ simdutf!
        let oob = unsafe { invoke_jit_i64(cf.code.entry_ptr(), &mut vmctx, 65530, 16) };
        assert_eq!(oob, Err(TrapCode::MemoryOob));
    }

    #[test]
    fn baseline_jit_executes_simd128_i32x4_add() {
        // v128.const [10,20,30,40], v128.const [32,22,12,2], i32x4.add, i32x4.extract_lane 0 -> 42
        let mut body = vec![0x00]; // 0 locals
        body.extend_from_slice(&[0xFD, 12]); // v128.const
        for v in [10i32, 20, 30, 40] { body.extend_from_slice(&v.to_le_bytes()); }
        body.extend_from_slice(&[0xFD, 12]); // v128.const
        for v in [32i32, 22, 12, 2] { body.extend_from_slice(&v.to_le_bytes()); }
        body.extend_from_slice(&[0xFD, 0xAE, 0x01]); // i32x4.add (174 = 0xAE 0x01 LEB128)
        body.extend_from_slice(&[0xFD, 27, 0]); // i32x4.extract_lane 0
        body.push(0x0B); // end

        let mut w = vec![0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00];
        w.extend_from_slice(&[0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7F]); // () -> i32
        w.extend_from_slice(&[0x03, 0x02, 0x01, 0x00]);
        w.extend_from_slice(&[0x07, 0x08, 0x01, 0x04, b's', b'i', b'm', b'd', 0x00, 0x00]);
        w.extend_from_slice(&[0x0A, (2 + body.len()) as u8, 0x01, body.len() as u8]);
        w.extend_from_slice(&body);

        let m = parse_module(&w).unwrap();
        assert!(m.any_simd128);
        let cf = compile_function(&w, &m, FuncIdx(0), CompileOptions::default()).unwrap();
        let tbl = SimdUtfHelperTable::resolve();
        let mut vmctx = VMContext::new(None, core::ptr::null_mut(), &tbl);
        let res = unsafe { invoke_jit_i64(cf.code.entry_ptr(), &mut vmctx, 0, 0) }.unwrap();
        assert_eq!(res as i32, 42);
    }

    fn run_single_fn(params: &[ValType], results: &[ValType], body: &[u8], arg0: i64, arg1: i64) -> Result<i64, TrapCode> {
        let mut w = vec![0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00];
        let vt_byte = |v: &ValType| match v {
            ValType::I32 => 0x7F,
            ValType::I64 => 0x7E,
            ValType::F32 => 0x7D,
            ValType::F64 => 0x7C,
            ValType::V128 => 0x7B,
            _ => 0x7F,
        };
        let mut tsec = vec![0x01, 0x60, params.len() as u8];
        tsec.extend(params.iter().map(vt_byte));
        tsec.push(results.len() as u8);
        tsec.extend(results.iter().map(vt_byte));
        w.push(0x01);
        w.push(tsec.len() as u8);
        w.extend_from_slice(&tsec);
        w.extend_from_slice(&[0x03, 0x02, 0x01, 0x00]);
        w.extend_from_slice(&[0x05, 0x03, 0x01, 0x00, 0x01]); // 1 page memory
        w.extend_from_slice(&[0x07, 0x05, 0x01, 0x01, b'f', 0x00, 0x00]);
        w.push(0x0A);
        w.push((2 + body.len()) as u8);
        w.push(0x01);
        w.push(body.len() as u8);
        w.extend_from_slice(body);

        let m = parse_module(&w).unwrap();
        let cf = compile_function(&w, &m, FuncIdx(0), CompileOptions { poison_upper_bits: true }).unwrap();
        let mem = LinearMemory::new(1, Some(1)).unwrap();
        let tbl = SimdUtfHelperTable::resolve();
        let mut vmctx = VMContext::new(Some(&mem), core::ptr::null_mut(), &tbl);
        unsafe { invoke_jit_i64(cf.code.entry_ptr(), &mut vmctx, arg0, arg1) }
    }

    #[test]
    fn wasm2_spec_opcodes_i32_i64_f32_f64_mem_control() {
        // i32.clz(0x000F_0000) == 12
        assert_eq!(run_single_fn(&[ValType::I32], &[ValType::I32], &[0x00, 0x20, 0x00, 0x67, 0x0B], 0x000F_0000, 0).unwrap() as i32, 12);
        // i32.ctz(0x0008_0000) == 19
        assert_eq!(run_single_fn(&[ValType::I32], &[ValType::I32], &[0x00, 0x20, 0x00, 0x68, 0x0B], 0x0008_0000, 0).unwrap() as i32, 19);
        // i32.popcnt(0xF0F0_5555) == 16
        assert_eq!(run_single_fn(&[ValType::I32], &[ValType::I32], &[0x00, 0x20, 0x00, 0x69, 0x0B], 0xF0F0_5555u32 as i64, 0).unwrap() as i32, 16);
        // i32.rotl(0x8000_0001, 1) == 3
        assert_eq!(run_single_fn(&[ValType::I32, ValType::I32], &[ValType::I32], &[0x00, 0x20, 0x00, 0x20, 0x01, 0x77, 0x0B], 0x8000_0001u32 as i64, 1).unwrap() as i32, 3);
        // i32.extend8_s(0x80) == -128
        assert_eq!(run_single_fn(&[ValType::I32], &[ValType::I32], &[0x00, 0x20, 0x00, 0xC0, 0x0B], 0x80, 0).unwrap() as i32, -128);

        // i64.rem_s(-100, 7) == -2
        assert_eq!(run_single_fn(&[ValType::I64, ValType::I64], &[ValType::I64], &[0x00, 0x20, 0x00, 0x20, 0x01, 0x81, 0x0B], -100, 7).unwrap(), -2);
        // i64.gt_s(-1, -5) == 1
        assert_eq!(run_single_fn(&[ValType::I64, ValType::I64], &[ValType::I32], &[0x00, 0x20, 0x00, 0x20, 0x01, 0x55, 0x0B], -1, -5).unwrap() as i32, 1);

        // select(10, 20, 0) == 20, select(10, 20, 1) == 10
        let sel_body = [0x00, 0x41, 10, 0x41, 20, 0x20, 0x00, 0x1B, 0x0B];
        assert_eq!(run_single_fn(&[ValType::I32], &[ValType::I32], &sel_body, 0, 0).unwrap() as i32, 20);
        assert_eq!(run_single_fn(&[ValType::I32], &[ValType::I32], &sel_body, 1, 0).unwrap() as i32, 10);

        // br_table dispatch: 0->100, 1->200, default->300
        let brt = [
            0x00,
            0x02, 0x40, // outer block (depth 2 -> default)
              0x02, 0x40, // mid block (depth 1 -> case 1)
                0x02, 0x40, // inner block (depth 0 -> case 0)
                  0x20, 0x00,
                  0x0E, 0x02, 0x00, 0x01, 0x02, // br_table [0, 1] default 2
                0x0B,
                0x41, 0xE4, 0x00, 0x0F, // return 100
              0x0B,
              0x41, 0xC8, 0x01, 0x0F, // return 200
            0x0B,
            0x41, 0xAC, 0x02, // 300
            0x0B,
        ];
        assert_eq!(run_single_fn(&[ValType::I32], &[ValType::I32], &brt, 0, 0).unwrap() as i32, 100);
        assert_eq!(run_single_fn(&[ValType::I32], &[ValType::I32], &brt, 1, 0).unwrap() as i32, 200);
        assert_eq!(run_single_fn(&[ValType::I32], &[ValType::I32], &brt, 99, 0).unwrap() as i32, 300);

        // f64.sqrt(9.0) + f64(3.5) -> i32.trunc_f64_s == 6
        let mut f64_body = vec![0x00, 0x44];
        f64_body.extend_from_slice(&9.0f64.to_le_bytes());
        f64_body.push(0x9F); // f64.sqrt
        f64_body.push(0x44);
        f64_body.extend_from_slice(&3.5f64.to_le_bytes());
        f64_body.extend_from_slice(&[0xA0, 0xAA, 0x0B]); // f64.add, i32.trunc_f64_s, end
        assert_eq!(run_single_fn(&[], &[ValType::I32], &f64_body, 0, 0).unwrap() as i32, 6);

        // memory.size == 1, i32.store8(0, 0xFE) + i32.load8_s(0) == -2
        let mem_body = [
            0x00,
            0x41, 0x00, 0x41, 0xFE, 0x01, 0x3A, 0x00, 0x00, // i32.store8
            0x41, 0x00, 0x2C, 0x00, 0x00,                   // i32.load8_s
            0x3F, 0x00, 0x6A,                               // + memory.size -> -1
            0x0B,
        ];
        assert_eq!(run_single_fn(&[], &[ValType::I32], &mem_body, 0, 0).unwrap() as i32, -1);
    }
}
