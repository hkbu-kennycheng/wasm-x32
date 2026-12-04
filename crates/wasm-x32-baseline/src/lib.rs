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
use wasm_x32_runtime::{ExecutableCode, VMContext};
use wasm_x32_simdutf::x32_simdutf_validate_utf8;

#[derive(Debug, Clone, Copy, Default)]
pub struct CompileOptions {
    /// Inject `0xDEAD_BEEF_0000_0000` into upper 32 bits of caller-saved integer args
    /// in the prologue to catch missing zero-extensions before 64-bit addressing.
    pub poison_upper_bits: bool,
}

pub struct CompiledFunction {
    pub code: ExecutableCode,
    pub machine_code_len: usize,
    pub trap_count: usize,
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
}

/// Compile a single function in `module` using the Tier-1 single-pass baseline JIT.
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
            _ => ValType::I64,
        };
        for _ in 0..count {
            locals.push(vt);
        }
    }

    // Check if any import is `env::utf8_validate` for direct JIT simdutf intrinsic lowering
    let mut utf8_validate_import: Option<u32> = None;
    let mut imp_fi = 0u32;
    for imp in &module.imports {
        if let ImportKind::Func(_) = imp.kind {
            if module.name(imp.module) == "env" && module.name(imp.field) == "utf8_validate" {
                utf8_validate_import = Some(imp_fi);
            }
            imp_fi += 1;
        }
    }

    let mut a = Assembler::new();
    let num_locals = locals.len();
    // 8 bytes per scalar local (16-byte aligned frame)
    let frame_size = (((num_locals * 8) + 15) & !15) as i32;
    let local_off = |idx: u32| -> i32 { -(((idx as i32) + 1) * 8) };

    // Prologue
    a.push(Gpr::Rbp);
    a.mov_rr64(Gpr::Rbp, Gpr::Rsp);
    if frame_size > 0 {
        a.sub_ri64(Gpr::Rsp, frame_size);
    }

    // Optional upper-bit poisoning for differential fuzzing of 32-bit guest indices
    if opts.poison_upper_bits {
        a.mov_ri64(Gpr::R11, 0xDEAD_BEEF_0000_0000u64);
        if !ftype.params.is_empty() && ftype.params[0] == ValType::I32 {
            a.or_rr64(Gpr::Rdi, Gpr::R11);
        }
        if ftype.params.len() >= 2 && ftype.params[1] == ValType::I32 {
            a.or_rr64(Gpr::Rsi, Gpr::R11);
        }
    }

    // Store incoming parameters (System V: rdi=arg0, rsi=arg1) into local slots
    if !ftype.params.is_empty() {
        a.mov_mr64(Gpr::Rbp, local_off(0), Gpr::Rdi);
    }
    if ftype.params.len() >= 2 {
        a.mov_mr64(Gpr::Rbp, local_off(1), Gpr::Rsi);
    }
    // Zero-initialize non-param locals
    if num_locals > ftype.params.len() {
        a.xor_rr32(Gpr::Rax, Gpr::Rax);
        for i in ftype.params.len()..num_locals {
            a.mov_mr64(Gpr::Rbp, local_off(i as u32), Gpr::Rax);
        }
    }

    let fn_end = a.create_label();
    let fn_start = a.create_label();
    a.bind_label(fn_start);
    let mut ctrl: Vec<ControlFrame> = vec![ControlFrame {
        kind: BlockKind::Function,
        start_label: fn_start,
        end_label: fn_end,
    }];
    let trap_oob = a.create_label();
    let mut need_oob_stub = false;
    // Track XMM virtual stack for v128 ops (xmm0..xmm14)
    let mut xmm_depth: u8 = 0;

    while r.remaining() > 0 {
        let op = r.read_u8()?;
        match op {
            0x00 => {
                // unreachable
                a.ud2(TrapCode::Unreachable);
            }
            0x01 => {
                // nop
            }
            0x02 => {
                // block
                let _bt = r.read_u8()?;
                let s = a.create_label();
                let e = a.create_label();
                a.bind_label(s);
                ctrl.push(ControlFrame {
                    kind: BlockKind::Block,
                    start_label: s,
                    end_label: e,
                });
            }
            0x03 => {
                // loop
                let _bt = r.read_u8()?;
                let s = a.create_label();
                let e = a.create_label();
                a.bind_label(s);
                ctrl.push(ControlFrame {
                    kind: BlockKind::Loop,
                    start_label: s,
                    end_label: e,
                });
            }
            0x04 => {
                // if
                let _bt = r.read_u8()?;
                let s = a.create_label();
                let else_l = a.create_label();
                let e = a.create_label();
                a.pop(Gpr::Rax);
                a.test_rr32(Gpr::Rax, Gpr::Rax);
                a.jcc(Cond::E, else_l);
                a.bind_label(s);
                ctrl.push(ControlFrame {
                    kind: BlockKind::If {
                        else_label: Some(else_l),
                    },
                    start_label: s,
                    end_label: e,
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
                }
            }
            0x0B => {
                // end
                if let Some(frame) = ctrl.pop() {
                    if let BlockKind::If {
                        else_label: Some(el),
                    } = frame.kind
                    {
                        a.bind_label(el);
                    }
                    a.bind_label(frame.end_label);
                }
            }
            0x0C => {
                // br depth
                let depth = r.read_u32_leb()? as usize;
                let idx = ctrl.len().saturating_sub(1 + depth);
                let target = match ctrl[idx].kind {
                    BlockKind::Loop => ctrl[idx].start_label,
                    _ => ctrl[idx].end_label,
                };
                a.jmp(target);
            }
            0x0D => {
                // br_if depth
                let depth = r.read_u32_leb()? as usize;
                let idx = ctrl.len().saturating_sub(1 + depth);
                let target = match ctrl[idx].kind {
                    BlockKind::Loop => ctrl[idx].start_label,
                    _ => ctrl[idx].end_label,
                };
                a.pop(Gpr::Rax);
                a.test_rr32(Gpr::Rax, Gpr::Rax);
                a.jcc(Cond::Ne, target);
            }
            0x0F => {
                // return
                a.jmp(fn_end);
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
                } else {
                    return Err(format!("unsupported direct call target {}", target_fn));
                }
            }
            0x1A => {
                // drop
                a.pop(Gpr::Rax);
            }
            0x20 => {
                // local.get
                let idx = r.read_u32_leb()?;
                a.mov_rm64(Gpr::Rax, Gpr::Rbp, local_off(idx));
                a.push(Gpr::Rax);
            }
            0x21 => {
                // local.set
                let idx = r.read_u32_leb()?;
                a.pop(Gpr::Rax);
                a.mov_mr64(Gpr::Rbp, local_off(idx), Gpr::Rax);
            }
            0x22 => {
                // local.tee
                let idx = r.read_u32_leb()?;
                a.mov_rm64(Gpr::Rax, Gpr::Rsp, 0);
                a.mov_mr64(Gpr::Rbp, local_off(idx), Gpr::Rax);
            }
            0x23 => {
                // global.get
                let idx = r.read_u32_leb()?;
                a.mov_rm64(Gpr::R11, Gpr::R12, VMContext::OFF_GLOBALS_PTR);
                a.mov_rm64(Gpr::Rax, Gpr::R11, (idx * 8) as i32);
                a.push(Gpr::Rax);
            }
            0x24 => {
                // global.set
                let idx = r.read_u32_leb()?;
                a.pop(Gpr::Rax);
                a.mov_rm64(Gpr::R11, Gpr::R12, VMContext::OFF_GLOBALS_PTR);
                a.mov_mr64(Gpr::R11, (idx * 8) as i32, Gpr::Rax);
            }
            0x28 => {
                // i32.load
                let _align = r.read_u32_leb()?;
                let offset = r.read_u32_leb()?;
                a.pop(Gpr::R11);
                a.mov_rr32(Gpr::R11, Gpr::R11); // zero-extend guest idx32 -> u64!
                if (offset as u64) + 4 <= 65_536 {
                    // Fast path: micro-guard covers [0..65536] past mem0_len
                    a.cmp_rr32(Gpr::R11, Gpr::R15);
                    a.jcc(Cond::Ae, trap_oob);
                    need_oob_stub = true;
                    a.mov_rm32_idx(Gpr::Rax, Gpr::R14, Gpr::R11, offset as i32);
                } else {
                    a.mov_ri64(Gpr::Rdx, (offset as u64) + 4);
                    a.add_rr64(Gpr::Rdx, Gpr::R11);
                    a.cmp_rr64(Gpr::Rdx, Gpr::R15);
                    a.jcc(Cond::A, trap_oob);
                    need_oob_stub = true;
                    a.mov_rm32_idx(Gpr::Rax, Gpr::R14, Gpr::R11, offset as i32);
                }
                a.push(Gpr::Rax);
            }
            0x29 => {
                // i64.load
                let _align = r.read_u32_leb()?;
                let offset = r.read_u32_leb()?;
                a.pop(Gpr::R11);
                a.mov_rr32(Gpr::R11, Gpr::R11);
                a.cmp_rr32(Gpr::R11, Gpr::R15);
                a.jcc(Cond::Ae, trap_oob);
                need_oob_stub = true;
                a.mov_rm64_idx(Gpr::Rax, Gpr::R14, Gpr::R11, offset as i32);
                a.push(Gpr::Rax);
            }
            0x36 => {
                // i32.store
                let _align = r.read_u32_leb()?;
                let offset = r.read_u32_leb()?;
                a.pop(Gpr::Rax); // value
                a.pop(Gpr::R11); // addr
                a.mov_rr32(Gpr::R11, Gpr::R11);
                a.cmp_rr32(Gpr::R11, Gpr::R15);
                a.jcc(Cond::Ae, trap_oob);
                need_oob_stub = true;
                a.mov_mr32_idx(Gpr::R14, Gpr::R11, offset as i32, Gpr::Rax);
            }
            0x37 => {
                // i64.store
                let _align = r.read_u32_leb()?;
                let offset = r.read_u32_leb()?;
                a.pop(Gpr::Rax);
                a.pop(Gpr::R11);
                a.mov_rr32(Gpr::R11, Gpr::R11);
                a.cmp_rr32(Gpr::R11, Gpr::R15);
                a.jcc(Cond::Ae, trap_oob);
                need_oob_stub = true;
                a.mov_mr64_idx(Gpr::R14, Gpr::R11, offset as i32, Gpr::Rax);
            }
            0x41 => {
                // i32.const
                let v = r.read_i32_leb()?;
                a.mov_ri32(Gpr::Rax, v);
                a.push(Gpr::Rax);
            }
            0x42 => {
                // i64.const
                let v = r.read_i64_leb()?;
                a.mov_ri64(Gpr::Rax, v as u64);
                a.push(Gpr::Rax);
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
            }
            0x6A => {
                // i32.add
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.add_rr32(Gpr::Rax, Gpr::Rcx);
                a.push(Gpr::Rax);
            }
            0x6B => {
                // i32.sub
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.sub_rr32(Gpr::Rax, Gpr::Rcx);
                a.push(Gpr::Rax);
            }
            0x6C => {
                // i32.mul
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.imul_rr32(Gpr::Rax, Gpr::Rcx);
                a.push(Gpr::Rax);
            }
            0x6D => {
                // i32.div_s
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.cdq();
                a.idiv32(Gpr::Rcx);
                a.push(Gpr::Rax);
            }
            0x6E => {
                // i32.div_u
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.xor_rr32(Gpr::Rdx, Gpr::Rdx);
                a.div32(Gpr::Rcx);
                a.push(Gpr::Rax);
            }
            0x71 => {
                // i32.and
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.and_rr32(Gpr::Rax, Gpr::Rcx);
                a.push(Gpr::Rax);
            }
            0x72 => {
                // i32.or
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.or_rr32(Gpr::Rax, Gpr::Rcx);
                a.push(Gpr::Rax);
            }
            0x73 => {
                // i32.xor
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.xor_rr32(Gpr::Rax, Gpr::Rcx);
                a.push(Gpr::Rax);
            }
            0x74 => {
                // i32.shl
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.shl_cl32(Gpr::Rax);
                a.push(Gpr::Rax);
            }
            0x75 => {
                // i32.shr_s
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.sar_cl32(Gpr::Rax);
                a.push(Gpr::Rax);
            }
            0x76 => {
                // i32.shr_u
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.shr_cl32(Gpr::Rax);
                a.push(Gpr::Rax);
            }
            0x7C => {
                // i64.add
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.add_rr64(Gpr::Rax, Gpr::Rcx);
                a.push(Gpr::Rax);
            }
            0x7D => {
                // i64.sub
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.sub_rr64(Gpr::Rax, Gpr::Rcx);
                a.push(Gpr::Rax);
            }
            0x7E => {
                // i64.mul
                a.pop(Gpr::Rcx);
                a.pop(Gpr::Rax);
                a.imul_rr64(Gpr::Rax, Gpr::Rcx);
                a.push(Gpr::Rax);
            }
            0xAD => {
                // i64.extend_i32_u: 32-bit mov zero-extends into 64-bit register
                a.pop(Gpr::Rax);
                a.mov_rr32(Gpr::Rax, Gpr::Rax);
                a.push(Gpr::Rax);
            }
            0xFD => {
                // SIMD128 prefix
                let simd_op = r.read_u32_leb()?;
                let xmm_reg = |d: u8| -> Xmm {
                    match d {
                        0 => Xmm::Xmm0,
                        1 => Xmm::Xmm1,
                        2 => Xmm::Xmm2,
                        3 => Xmm::Xmm3,
                        4 => Xmm::Xmm4,
                        5 => Xmm::Xmm5,
                        6 => Xmm::Xmm6,
                        7 => Xmm::Xmm7,
                        _ => Xmm::Xmm8,
                    }
                };
                match simd_op {
                    0 => {
                        // v128.load
                        let _align = r.read_u32_leb()?;
                        let offset = r.read_u32_leb()?;
                        a.pop(Gpr::R11);
                        a.mov_rr32(Gpr::R11, Gpr::R11);
                        a.cmp_rr32(Gpr::R11, Gpr::R15);
                        a.jcc(Cond::Ae, trap_oob);
                        need_oob_stub = true;
                        let dst = xmm_reg(xmm_depth);
                        a.movdqu_load_idx(dst, Gpr::R14, Gpr::R11, offset as i32);
                        xmm_depth += 1;
                    }
                    11 => {
                        // v128.store
                        let _align = r.read_u32_leb()?;
                        let offset = r.read_u32_leb()?;
                        xmm_depth = xmm_depth.saturating_sub(1);
                        let src = xmm_reg(xmm_depth);
                        a.pop(Gpr::R11);
                        a.mov_rr32(Gpr::R11, Gpr::R11);
                        a.cmp_rr32(Gpr::R11, Gpr::R15);
                        a.jcc(Cond::Ae, trap_oob);
                        need_oob_stub = true;
                        a.movdqu_store_idx(Gpr::R14, Gpr::R11, offset as i32, src);
                    }
                    12 => {
                        // v128.const (16 immediate bytes)
                        let imm: [u8; 16] = r.read_bytes(16)?.try_into().unwrap();
                        let dst = xmm_reg(xmm_depth);
                        a.movdqa_const(dst, imm);
                        xmm_depth += 1;
                    }
                    14 => {
                        // i8x16.swizzle -> pshufb
                        xmm_depth = xmm_depth.saturating_sub(1);
                        let rhs = xmm_reg(xmm_depth);
                        let lhs = xmm_reg(xmm_depth - 1);
                        a.pshufb(lhs, rhs);
                    }
                    27 => {
                        // i32x4.extract_lane
                        let _lane = r.read_u8()?;
                        xmm_depth = xmm_depth.saturating_sub(1);
                        let src = xmm_reg(xmm_depth);
                        a.movd_gpr_xmm(Gpr::Rax, src);
                        a.push(Gpr::Rax);
                    }
                    174 => {
                        // i32x4.add
                        xmm_depth = xmm_depth.saturating_sub(1);
                        let rhs = xmm_reg(xmm_depth);
                        let lhs = xmm_reg(xmm_depth - 1);
                        a.paddd(lhs, rhs);
                    }
                    177 => {
                        // i32x4.sub
                        xmm_depth = xmm_depth.saturating_sub(1);
                        let rhs = xmm_reg(xmm_depth);
                        let lhs = xmm_reg(xmm_depth - 1);
                        a.psubd(lhs, rhs);
                    }
                    181 => {
                        // i32x4.mul
                        xmm_depth = xmm_depth.saturating_sub(1);
                        let rhs = xmm_reg(xmm_depth);
                        let lhs = xmm_reg(xmm_depth - 1);
                        a.pmulld(lhs, rhs);
                    }
                    228 => {
                        // f32x4.add
                        xmm_depth = xmm_depth.saturating_sub(1);
                        let rhs = xmm_reg(xmm_depth);
                        let lhs = xmm_reg(xmm_depth - 1);
                        a.addps(lhs, rhs);
                    }
                    230 => {
                        // f32x4.mul
                        xmm_depth = xmm_depth.saturating_sub(1);
                        let rhs = xmm_reg(xmm_depth);
                        let lhs = xmm_reg(xmm_depth - 1);
                        a.mulps(lhs, rhs);
                    }
                    other => return Err(format!("unsupported simd128 opcode 0xFD {}", other)),
                }
            }
            other => return Err(format!("unsupported Wasm opcode 0x{:02X}", other)),
        }
    }

    // Epilogue: pop return value into rax (if function returns a value)
    if !ftype.results.is_empty() {
        a.pop(Gpr::Rax);
    } else {
        a.xor_rr32(Gpr::Rax, Gpr::Rax);
    }
    a.mov_rr64(Gpr::Rsp, Gpr::Rbp);
    a.pop(Gpr::Rbp);
    a.ret();

    if need_oob_stub {
        a.bind_label(trap_oob);
        a.ud2(TrapCode::MemoryOob);
    }

    a.finalize();
    let machine_code_len = a.code.len();
    let trap_count = a.traps.len();
    let code = ExecutableCode::allocate_and_seal(&a.code, &a.traps, &a.relocs)?;
    Ok(CompiledFunction {
        code,
        machine_code_len,
        trap_count,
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
}
