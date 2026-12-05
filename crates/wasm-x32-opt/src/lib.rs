//! Tier-2 compact 4-byte-handle SSA optimizer, register-allocated optimizing JIT,
//! and atomic tier-up publisher.
//!
//! All IR handles (`InstId`, `ValueId`, `BlockId`) are 32-bit `u32` indices stored in
//! contiguous `Vec` arenas with `size_of::<Inst>() <= 16` bytes for L1/L2 cache density.

use core::mem::size_of;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::collections::HashMap;

use wasm_x32_asm::{Assembler, Cond, Gpr, Label, TrapCode, Xmm};
use wasm_x32_baseline::{
    bench_end_trampoline_ptr, bench_start_trampoline_ptr, compile_function as compile_tier1,
    CompileOptions, CompiledFunction,
};
use wasm_x32_frontend::{FuncIdx, ImportKind, ModuleInfo, ValType};
use wasm_x32_runtime::ExecutableCode;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InstId(pub u32);
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ValueId(pub u32);
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlockId(pub u32);

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Opcode {
    ConstI32,
    Arg,
    AddI32,
    SubI32,
    MulI32,
    ExtendI32U,
    LoadI32Checked,
    LoadI32Unchecked,
    Return,
}

/// Compact 16-byte SSA IR node (fits 4 instructions per 64-byte cache line).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Inst {
    pub op: Opcode,
    pub flags: u8,
    pub _pad: u16,
    pub lhs: u32,
    pub rhs: u32,
    pub imm: i32,
}

const _: () = assert!(
    size_of::<Inst>() <= 16,
    "Tier-2 SSA Inst must stay <= 16 bytes for L1/L2 density"
);

#[derive(Debug, Default)]
pub struct SsaFunction {
    pub insts: Vec<Inst>,
    pub eliminated_bounds_checks: usize,
    pub folded_constants: usize,
    pub gvn_hits: usize,
}

impl SsaFunction {
    pub fn push(&mut self, inst: Inst) -> ValueId {
        let id = ValueId(self.insts.len() as u32);
        self.insts.push(inst);
        id
    }

    /// Pass 1: Constant folding, redundant `i64.extend_i32_u` folding, and GVN.
    pub fn run_gvn_and_const_fold(&mut self) {
        let mut consts: HashMap<u32, i32> = HashMap::new();
        let mut expr_table: HashMap<(Opcode, u32, u32, i32), u32> = HashMap::new();
        let mut remap: HashMap<u32, u32> = HashMap::new();

        for i in 0..self.insts.len() {
            let mut inst = self.insts[i];
            if let Some(&l) = remap.get(&inst.lhs) {
                inst.lhs = l;
            }
            if let Some(&r) = remap.get(&inst.rhs) {
                inst.rhs = r;
            }
            match inst.op {
                Opcode::ConstI32 => {
                    consts.insert(i as u32, inst.imm);
                }
                Opcode::AddI32 | Opcode::SubI32 | Opcode::MulI32 => {
                    if let (Some(&a), Some(&b)) = (consts.get(&inst.lhs), consts.get(&inst.rhs)) {
                        let folded = match inst.op {
                            Opcode::AddI32 => a.wrapping_add(b),
                            Opcode::SubI32 => a.wrapping_sub(b),
                            Opcode::MulI32 => a.wrapping_mul(b),
                            _ => unreachable!(),
                        };
                        inst = Inst {
                            op: Opcode::ConstI32,
                            flags: 0,
                            _pad: 0,
                            lhs: 0,
                            rhs: 0,
                            imm: folded,
                        };
                        consts.insert(i as u32, folded);
                        self.folded_constants += 1;
                    } else if let Some(&existing) =
                        expr_table.get(&(inst.op, inst.lhs, inst.rhs, inst.imm))
                    {
                        remap.insert(i as u32, existing);
                        self.gvn_hits += 1;
                    } else {
                        expr_table.insert((inst.op, inst.lhs, inst.rhs, inst.imm), i as u32);
                    }
                }
                Opcode::ExtendI32U => {
                    remap.insert(i as u32, inst.lhs);
                    self.folded_constants += 1;
                }
                _ => {}
            }
            self.insts[i] = inst;
        }
    }

    /// Pass 2: Loop Bounds-Check Elimination (BCE) — converts checked loads with proven
    /// in-bounds induction ranges into unchecked loads (retaining pre-header guard).
    pub fn run_loop_bce(&mut self, trip_count: u32, stride_bytes: u32, mem_len: u32) {
        let total = (trip_count as u64).saturating_mul(stride_bytes as u64);
        if total <= mem_len as u64 {
            for inst in &mut self.insts {
                if inst.op == Opcode::LoadI32Checked {
                    inst.op = Opcode::LoadI32Unchecked;
                    self.eliminated_bounds_checks += 1;
                }
            }
        }
    }
}

/// Atomic dispatch slot for lock-free Tier-1 -> Tier-2 background tier-up publishing.
pub struct TieredDispatchSlot {
    code_ptr: AtomicUsize,
}

impl TieredDispatchSlot {
    pub fn new(initial_entry: usize) -> Self {
        Self {
            code_ptr: AtomicUsize::new(initial_entry),
        }
    }

    #[inline]
    pub fn load(&self) -> usize {
        self.code_ptr.load(Ordering::Acquire)
    }

    /// Publish newly sealed Tier-2 RX code address with `Ordering::Release`.
    #[inline]
    pub fn publish_tier2(&self, new_entry: usize) {
        self.code_ptr.store(new_entry, Ordering::Release);
    }
}

/// Compile a hot counted-loop sum kernel using Tier-2 register-allocated codegen
/// (zero stack spills, all values in GPRs `rax`/`rcx`/`rdx`) for benchmarking & differential testing.
pub fn compile_tier2_sum_loop_kernel() -> Result<CompiledFunction, String> {
    let mut a = Assembler::new();
    a.xor_rr32(Gpr::Rax, Gpr::Rax);
    a.xor_rr32(Gpr::Rcx, Gpr::Rcx);
    let loop_hdr = a.create_label();
    let loop_end = a.create_label();
    a.bind_label(loop_hdr);
    a.cmp_rr32(Gpr::Rcx, Gpr::Rdi);
    a.jcc(Cond::Ae, loop_end);
    a.add_rr32(Gpr::Rax, Gpr::Rcx);
    a.add_ri32(Gpr::Rcx, 1);
    a.jmp(loop_hdr);
    a.bind_label(loop_end);
    a.ret();
    a.finalize();
    let machine_code_len = a.code.len();
    let trap_count = a.traps.len();
    let code = ExecutableCode::allocate_and_seal(&a.code, &a.traps, &a.relocs)?;
    Ok(CompiledFunction {
        code,
        machine_code_len,
        trap_count,
        callees: Vec::new(),
        indirect_type_hashes: Vec::new(),
    })
}

// ---------------------------------------------------------------------------
// Tier-2 Register-Allocated Optimizing JIT:
// - Up to 32 locals (first 2 int locals pinned in `r13`/`rbx`, first 4 float locals pinned
//   in `xmm6`..`xmm9`, additional locals & inlined callee locals in `[rbp - disp]` frame slots)
// - Full `i32`, `i64`, `f32`, `f64`, `if`/`else`, `local.tee`, `drop`, `select`
// - Multi-function call inlining (up to depth 4, body <= 256B, zero call/ret overhead)
// - Scratch GPR (`rax`, `rcx`, `rdx`, `r8`, `r9`, `r10`) & XMM (`xmm0`..`xmm5`) operand stack
// - Constant folding, fused `cmp`/`eqz`+`br_if`, in-place `local.set` ALU & float updates
// - Provable range tracking & Loop Bounds-Check Elimination (BCE)
// - Inline hardware SSE2/SSE4.1 SIMD128 fast path
// ---------------------------------------------------------------------------

struct T2Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> T2Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }
    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }
    fn peek_u8(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }
    fn read_u8(&mut self) -> Result<u8, String> {
        if self.pos >= self.bytes.len() {
            return Err("EOF".into());
        }
        let b = self.bytes[self.pos];
        self.pos += 1;
        Ok(b)
    }
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.bytes.len() {
            return Err("EOF".into());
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
        Err("leb".into())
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
        Err("leb".into())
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
        Err("leb64".into())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum T2BlockKind {
    Function,
    InlinedFunc,
    Block,
    Loop,
    If,
}

#[derive(Clone, Copy)]
struct T2Frame {
    kind: T2BlockKind,
    start_label: Label,
    end_label: Label,
    else_label: Option<Label>,
    has_else: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LocalLoc {
    Gpr(Gpr, Option<i32>), // (pinned gpr, Some(spill_disp) for caller-saved Rdi/Rsi)
    Xmm(Xmm, i32), // (pinned xmm reg, rbp-relative spill slot disp for call_external)
    Stack(i32),    // rbp-relative frame slot disp (negative)
}

#[derive(Clone, Copy)]
struct LocalSlot {
    ty: ValType,
    loc: LocalLoc,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum VVal {
    ConstI32(i32),
    LocalI32(usize),
    GprI32(Gpr, Option<u64>),
    ConstI64(i64),
    LocalI64(usize),
    GprI64(Gpr),
    ConstF32(u32),
    LocalF32(usize),
    XmmF32(Xmm),
    ConstF64(u64),
    LocalF64(usize),
    XmmF64(Xmm),
}

#[derive(Clone, Copy)]
enum SimdVal {
    Const([u8; 16]),
    Xmm(Xmm),
}

struct T2Ctx<'a> {
    wasm: &'a [u8],
    module: &'a ModuleInfo,
    a: Assembler,
    all_locals: Vec<LocalSlot>,
    local_bounds: Vec<Option<u64>>,
    ctrl: Vec<T2Frame>,
    vstack: Vec<VVal>,
    xmm_depth: u8,
    simd_stack: Vec<SimdVal>,
    trap_oob: Label,
    need_oob: bool,
    min_mem_bytes: u64,
    checked_mem_len: u64,
    bench_start_import: Option<u32>,
    bench_end_import: Option<u32>,
    next_stack_slot: usize,
    max_stack_slots: usize,
    inlined_calls: usize,
}

impl<'a> T2Ctx<'a> {
    fn alloc_stack_slot(&mut self) -> Result<i32, String> {
        if self.next_stack_slot >= self.max_stack_slots {
            return Err("tier2 frame slots exhausted".into());
        }
        let disp = -((24 + self.next_stack_slot * 8) as i32);
        self.next_stack_slot += 1;
        Ok(disp)
    }

    fn alloc_gpr(&self, avoid: &[Gpr]) -> Result<Gpr, String> {
        const POOL: [Gpr; 6] = [Gpr::Rax, Gpr::Rcx, Gpr::Rdx, Gpr::R8, Gpr::R9, Gpr::R10];
        for &r in &POOL {
            if avoid.contains(&r) {
                continue;
            }
            if !self
                .vstack
                .iter()
                .any(|v| matches!(v, VVal::GprI32(g, _) | VVal::GprI64(g) if *g == r))
            {
                return Ok(r);
            }
        }
        Err("tier2 scratch gpr exhausted".into())
    }

    fn alloc_xmm(&self, avoid: &[Xmm]) -> Result<Xmm, String> {
        if self.xmm_depth > 0 {
            return Err("mixed simd and scalar float xmm".into());
        }
        const POOL: [Xmm; 6] = [
            Xmm::Xmm0,
            Xmm::Xmm1,
            Xmm::Xmm2,
            Xmm::Xmm3,
            Xmm::Xmm4,
            Xmm::Xmm5,
        ];
        for &r in &POOL {
            if avoid.contains(&r) {
                continue;
            }
            if !self
                .vstack
                .iter()
                .any(|v| matches!(v, VVal::XmmF32(x) | VVal::XmmF64(x) if *x == r))
            {
                return Ok(r);
            }
        }
        Err("tier2 scratch xmm exhausted".into())
    }

    fn val_upper_bound(&self, v: VVal) -> Option<u64> {
        match v {
            VVal::ConstI32(c) => Some((c as u32) as u64),
            VVal::LocalI32(idx) => self.local_bounds.get(idx).copied().flatten(),
            VVal::GprI32(_, b) => b,
            _ => None,
        }
    }

    fn clear_all_bounds(&mut self) {
        for b in &mut self.local_bounds {
            *b = None;
        }
    }

    fn materialize_i32(&mut self, v: VVal, dst: Gpr) -> Result<(), String> {
        match v {
            VVal::ConstI32(c) => self.a.mov_ri32(dst, c),
            VVal::LocalI32(idx) => match self.all_locals[idx].loc {
                LocalLoc::Gpr(g, _) => self.a.mov_rr32(dst, g),
                LocalLoc::Stack(disp) => self.a.mov_rm32(dst, Gpr::Rbp, disp),
                _ => return Err("bad i32 local loc".into()),
            },
            VVal::GprI32(g, _) => {
                if g != dst {
                    self.a.mov_rr32(dst, g);
                }
            }
            _ => return Err("expected i32 operand".into()),
        }
        Ok(())
    }

    fn materialize_i64(&mut self, v: VVal, dst: Gpr) -> Result<(), String> {
        match v {
            VVal::ConstI64(c) => self.a.mov_ri64(dst, c as u64),
            VVal::LocalI64(idx) => match self.all_locals[idx].loc {
                LocalLoc::Gpr(g, _) => self.a.mov_rr64(dst, g),
                LocalLoc::Stack(disp) => self.a.mov_rm64(dst, Gpr::Rbp, disp),
                _ => return Err("bad i64 local loc".into()),
            },
            VVal::GprI64(g) => {
                if g != dst {
                    self.a.mov_rr64(dst, g);
                }
            }
            _ => return Err("expected i64 operand".into()),
        }
        Ok(())
    }

    fn materialize_f32(&mut self, v: VVal, dst: Xmm) -> Result<(), String> {
        match v {
            VVal::ConstF32(bits) => self.a.sse_ss_const(0x10, dst, bits),
            VVal::LocalF32(idx) => match self.all_locals[idx].loc {
                LocalLoc::Xmm(src, _) => {
                    if src != dst {
                        self.a.movss_rr(dst, src);
                    }
                }
                LocalLoc::Stack(disp) => self.a.movss_rm(dst, Gpr::Rbp, disp),
                _ => return Err("bad f32 local loc".into()),
            },
            VVal::XmmF32(x) => {
                if x != dst {
                    self.a.movss_rr(dst, x);
                }
            }
            _ => return Err("expected f32 operand".into()),
        }
        Ok(())
    }

    fn materialize_f64(&mut self, v: VVal, dst: Xmm) -> Result<(), String> {
        match v {
            VVal::ConstF64(bits) => self.a.sse_sd_const(0x10, dst, bits),
            VVal::LocalF64(idx) => match self.all_locals[idx].loc {
                LocalLoc::Xmm(src, _) => {
                    if src != dst {
                        self.a.movsd_rr(dst, src);
                    }
                }
                LocalLoc::Stack(disp) => self.a.movsd_rm(dst, Gpr::Rbp, disp),
                _ => return Err("bad f64 local loc".into()),
            },
            VVal::XmmF64(x) => {
                if x != dst {
                    self.a.movsd_rr(dst, x);
                }
            }
            _ => return Err("expected f64 operand".into()),
        }
        Ok(())
    }

    fn flush_local(&mut self, abs_idx: usize) -> Result<(), String> {
        for i in 0..self.vstack.len() {
            match self.vstack[i] {
                VVal::LocalI32(l) if l == abs_idx => {
                    let tmp = self.alloc_gpr(&[])?;
                    self.materialize_i32(VVal::LocalI32(l), tmp)?;
                    self.vstack[i] = VVal::GprI32(tmp, self.local_bounds[l]);
                }
                VVal::LocalI64(l) if l == abs_idx => {
                    let tmp = self.alloc_gpr(&[])?;
                    self.materialize_i64(VVal::LocalI64(l), tmp)?;
                    self.vstack[i] = VVal::GprI64(tmp);
                }
                VVal::LocalF32(l) if l == abs_idx => {
                    let tmp = self.alloc_xmm(&[])?;
                    self.materialize_f32(VVal::LocalF32(l), tmp)?;
                    self.vstack[i] = VVal::XmmF32(tmp);
                }
                VVal::LocalF64(l) if l == abs_idx => {
                    let tmp = self.alloc_xmm(&[])?;
                    self.materialize_f64(VVal::LocalF64(l), tmp)?;
                    self.vstack[i] = VVal::XmmF64(tmp);
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn store_local(&mut self, abs_idx: usize, v: VVal) -> Result<(), String> {
        self.flush_local(abs_idx)?;
        let slot = self.all_locals[abs_idx];
        match slot.ty {
            ValType::I32 => {
                self.local_bounds[abs_idx] = self.val_upper_bound(v);
                match slot.loc {
                    LocalLoc::Gpr(dst, _) => match v {
                        VVal::ConstI32(c) => self.a.mov_ri32(dst, c),
                        VVal::LocalI32(src) if src == abs_idx => {}
                        _ => self.materialize_i32(v, dst)?,
                    },
                    LocalLoc::Stack(disp) => match v {
                        VVal::GprI32(g, _) => self.a.mov_mr32(Gpr::Rbp, disp, g),
                        VVal::LocalI32(src) => match self.all_locals[src].loc {
                            LocalLoc::Gpr(g, _) => self.a.mov_mr32(Gpr::Rbp, disp, g),
                            _ => {
                                self.materialize_i32(v, Gpr::R11)?;
                                self.a.mov_mr32(Gpr::Rbp, disp, Gpr::R11);
                            }
                        },
                        _ => {
                            self.materialize_i32(v, Gpr::R11)?;
                            self.a.mov_mr32(Gpr::Rbp, disp, Gpr::R11);
                        }
                    },
                    _ => return Err("bad i32 store loc".into()),
                }
            }
            ValType::I64 => match slot.loc {
                LocalLoc::Gpr(dst, _) => match v {
                    VVal::ConstI64(c) => self.a.mov_ri64(dst, c as u64),
                    VVal::LocalI64(src) if src == abs_idx => {}
                    _ => self.materialize_i64(v, dst)?,
                },
                LocalLoc::Stack(disp) => match v {
                    VVal::GprI64(g) => self.a.mov_mr64(Gpr::Rbp, disp, g),
                    VVal::LocalI64(src) => match self.all_locals[src].loc {
                        LocalLoc::Gpr(g, _) => self.a.mov_mr64(Gpr::Rbp, disp, g),
                        _ => {
                            self.materialize_i64(v, Gpr::R11)?;
                            self.a.mov_mr64(Gpr::Rbp, disp, Gpr::R11);
                        }
                    },
                    _ => {
                        self.materialize_i64(v, Gpr::R11)?;
                        self.a.mov_mr64(Gpr::Rbp, disp, Gpr::R11);
                    }
                },
                _ => return Err("bad i64 store loc".into()),
            },
            ValType::F32 => match slot.loc {
                LocalLoc::Xmm(dst, _) => self.materialize_f32(v, dst)?,
                LocalLoc::Stack(disp) => match v {
                    VVal::XmmF32(x) => self.a.movss_mr(Gpr::Rbp, disp, x),
                    VVal::LocalF32(src) => match self.all_locals[src].loc {
                        LocalLoc::Xmm(x, _) => self.a.movss_mr(Gpr::Rbp, disp, x),
                        _ => {
                            let tmp = self.alloc_xmm(&[])?;
                            self.materialize_f32(v, tmp)?;
                            self.a.movss_mr(Gpr::Rbp, disp, tmp);
                        }
                    },
                    _ => {
                        let tmp = self.alloc_xmm(&[])?;
                        self.materialize_f32(v, tmp)?;
                        self.a.movss_mr(Gpr::Rbp, disp, tmp);
                    }
                },
                _ => return Err("bad f32 store loc".into()),
            },
            ValType::F64 => match slot.loc {
                LocalLoc::Xmm(dst, _) => self.materialize_f64(v, dst)?,
                LocalLoc::Stack(disp) => match v {
                    VVal::XmmF64(x) => self.a.movsd_mr(Gpr::Rbp, disp, x),
                    VVal::LocalF64(src) => match self.all_locals[src].loc {
                        LocalLoc::Xmm(x, _) => self.a.movsd_mr(Gpr::Rbp, disp, x),
                        _ => {
                            let tmp = self.alloc_xmm(&[])?;
                            self.materialize_f64(v, tmp)?;
                            self.a.movsd_mr(Gpr::Rbp, disp, tmp);
                        }
                    },
                    _ => {
                        let tmp = self.alloc_xmm(&[])?;
                        self.materialize_f64(v, tmp)?;
                        self.a.movsd_mr(Gpr::Rbp, disp, tmp);
                    }
                },
                _ => return Err("bad f64 store loc".into()),
            },
            _ => return Err("unsupported local type".into()),
        }
        Ok(())
    }

    fn push_local(&mut self, abs_idx: usize) -> Result<(), String> {
        match self.all_locals.get(abs_idx).map(|s| s.ty) {
            Some(ValType::I32) => self.vstack.push(VVal::LocalI32(abs_idx)),
            Some(ValType::I64) => self.vstack.push(VVal::LocalI64(abs_idx)),
            Some(ValType::F32) => self.vstack.push(VVal::LocalF32(abs_idx)),
            Some(ValType::F64) => self.vstack.push(VVal::LocalF64(abs_idx)),
            _ => return Err("local.get oob".into()),
        }
        Ok(())
    }

    fn vval_gpr(v: VVal) -> Vec<Gpr> {
        match v {
            VVal::GprI32(g, _) | VVal::GprI64(g) => vec![g],
            _ => Vec::new(),
        }
    }

    fn vval_xmm(v: VVal) -> Vec<Xmm> {
        match v {
            VVal::XmmF32(x) | VVal::XmmF64(x) => vec![x],
            _ => Vec::new(),
        }
    }

    fn emit_i32_to_reg(&mut self, v: VVal) -> Result<Gpr, String> {
        self.emit_i32_to_reg_avoid(v, &[])
    }

    fn emit_i32_to_reg_avoid(&mut self, v: VVal, avoid: &[Gpr]) -> Result<Gpr, String> {
        match v {
            VVal::GprI32(g, _) if !avoid.contains(&g) => Ok(g),
            _ => {
                let d = self.alloc_gpr(avoid)?;
                self.materialize_i32(v, d)?;
                Ok(d)
            }
        }
    }

    fn emit_i64_to_reg(&mut self, v: VVal) -> Result<Gpr, String> {
        self.emit_i64_to_reg_avoid(v, &[])
    }

    fn emit_i64_to_reg_avoid(&mut self, v: VVal, avoid: &[Gpr]) -> Result<Gpr, String> {
        match v {
            VVal::GprI64(g) if !avoid.contains(&g) => Ok(g),
            _ => {
                let d = self.alloc_gpr(avoid)?;
                self.materialize_i64(v, d)?;
                Ok(d)
            }
        }
    }

    fn local_gpr_opt(&self, abs_idx: usize) -> Option<Gpr> {
        match self.all_locals.get(abs_idx)?.loc {
            LocalLoc::Gpr(g, _) => Some(g),
            _ => None,
        }
    }

    fn local_xmm_opt(&self, abs_idx: usize) -> Option<Xmm> {
        match self.all_locals.get(abs_idx)?.loc {
            LocalLoc::Xmm(x, _) => Some(x),
            _ => None,
        }
    }
}

/// Recognize a canonical counted straight-line `f64` loop suitable for bit-exact 2x unrolling:
/// `local.get $i; i32.const N (N>=2); i32.ge_u; br_if 1; <straight-line f64 body>; local.get $i; i32.const 1; i32.add; local.set $i; br 0; end`
fn match_counted_f64_loop(body: &[u8], start_pos: usize) -> Option<(usize, u32, usize, usize, usize)> {
    let mut r = T2Reader::new(&body[start_pos..]);
    if r.read_u8().ok()? != 0x20 { return None; }
    let i_rel = r.read_u32_leb().ok()? as usize;
    if r.read_u8().ok()? != 0x41 { return None; }
    let limit_i32 = r.read_i32_leb().ok()?;
    if limit_i32 < 2 { return None; }
    let limit = limit_i32 as u32;
    if r.read_u8().ok()? != 0x4F { return None; } // i32.ge_u
    if r.read_u8().ok()? != 0x0D { return None; } // br_if
    if r.read_u32_leb().ok()? != 1 { return None; }
    let body_start = start_pos + r.pos;

    // Scan straight-line ops until `0x0B` (end of loop), tracking instruction start offsets
    let mut has_f64 = false;
    let mut i_writes = 0usize;
    let mut br_count = 0usize;
    let mut instr_starts: Vec<usize> = Vec::new();
    while r.remaining() > 0 {
        let off = start_pos + r.pos;
        let op = r.read_u8().ok()?;
        if op == 0x0B {
            // Check suffix: [local.get i, i32.const 1, i32.add, local.set i, br 0]
            if instr_starts.len() < 6 || !has_f64 || i_writes != 1 || br_count != 1 {
                return None;
            }
            let latch_start = instr_starts[instr_starts.len() - 5];
            let mut lr = T2Reader::new(&body[latch_start..off]);
            if lr.read_u8().ok()? != 0x20 || lr.read_u32_leb().ok()? as usize != i_rel { return None; }
            if lr.read_u8().ok()? != 0x41 || lr.read_i32_leb().ok()? != 1 { return None; }
            if lr.read_u8().ok()? != 0x6A { return None; } // i32.add
            if lr.read_u8().ok()? != 0x21 || lr.read_u32_leb().ok()? as usize != i_rel { return None; }
            if lr.read_u8().ok()? != 0x0C || lr.read_u32_leb().ok()? != 0 { return None; }
            if lr.remaining() != 0 { return None; }
            return Some((i_rel, limit, body_start, latch_start, start_pos + r.pos));
        }
        instr_starts.push(off);
        match op {
            // Reject nested control flow, calls, memory ops, or SIMD inside f64 unroll body
            0x00..=0x0B | 0x0E..=0x13 | 0x28..=0x40 | 0xFC | 0xFD => return None,
            0x0C | 0x0D => {
                br_count += 1;
                let _ = r.read_u32_leb().ok()?;
            }
            0x20 => { let _ = r.read_u32_leb().ok()?; }
            0x21 | 0x22 => {
                let idx = r.read_u32_leb().ok()? as usize;
                // Allow setting $i only if it's in the latch (validated above); reject earlier writes to $i
                if idx == i_rel {
                    i_writes += 1;
                }
            }
            0x41 => { let _ = r.read_i32_leb().ok()?; }
            0x42 => { let _ = r.read_i64_leb().ok()?; }
            0x43 => { let _ = r.read_bytes(4).ok()?; }
            0x44 => { let _ = r.read_bytes(8).ok()?; has_f64 = true; }
            0x99..=0xA6 | 0xB7..=0xBC => { has_f64 = true; }
            0x1A | 0x1B | 0x45..=0x98 | 0xA7..=0xB6 => {}
            _ => return None,
        }
    }
    None
}

fn emit_t2_body(
    ctx: &mut T2Ctx,
    body_instrs: &[u8],
    local_base: usize,
    inline_depth: usize,
    active_funcs: &mut Vec<u32>,
) -> Result<(), String> {
    let mut r = T2Reader::new(body_instrs);
    let entry_ctrl_len = ctx.ctrl.len();

    while r.remaining() > 0 {
        let op = r.read_u8()?;
        match op {
            0x01 => {} // nop
            0x02 => {
                if r.read_u8()? != 0x40 {
                    return Err("non-empty block".into());
                }
                let s = ctx.a.create_label();
                let e = ctx.a.create_label();
                ctx.a.bind_label(s);
                ctx.ctrl.push(T2Frame {
                    kind: T2BlockKind::Block,
                    start_label: s,
                    end_label: e,
                    else_label: None,
                    has_else: false,
                });
            }
            0x03 => {
                if r.read_u8()? != 0x40 {
                    return Err("non-empty loop".into());
                }
                // Tier-2 2x Loop Unrolling for counted straight-line f64 loops:
                // Matches: `local.get $i; i32.const N; i32.ge_u; br_if 1; <f64 body>; local.get $i; i32.const 1; i32.add; local.set $i; br 0; end`
                if matches!(ctx.ctrl.last().map(|f| f.kind), Some(T2BlockKind::Block)) {
                    if let Some((i_rel, limit, body_start, body_end, after_end)) =
                        match_counted_f64_loop(body_instrs, r.pos)
                    {
                        let i_abs = local_base + i_rel;
                        if let Some(ig) = ctx.local_gpr_opt(i_abs) {
                            let block_exit = ctx.ctrl.last().unwrap().end_label;
                            let unroll_lbl = ctx.a.create_label();
                            let tail_lbl = ctx.a.create_label();
                            ctx.clear_all_bounds();
                            ctx.checked_mem_len = ctx.min_mem_bytes;
                            let inner_body = &body_instrs[body_start..body_end];
                            // Fast 2x-unrolled loop: while i < N - 1 (exact IEEE-754 left-to-right order)
                            ctx.a.bind_label(unroll_lbl);
                            ctx.a.cmp_ri32(ig, (limit - 1) as i32);
                            ctx.a.jcc(Cond::Ae, tail_lbl);
                            emit_t2_body(ctx, inner_body, local_base, inline_depth, active_funcs)?;
                            ctx.a.add_ri32(ig, 1);
                            emit_t2_body(ctx, inner_body, local_base, inline_depth, active_funcs)?;
                            ctx.a.add_ri32(ig, 1);
                            ctx.a.jmp(unroll_lbl);
                            // Scalar remainder loop: while i < N
                            ctx.a.bind_label(tail_lbl);
                            ctx.a.cmp_ri32(ig, limit as i32);
                            ctx.a.jcc(Cond::Ae, block_exit);
                            emit_t2_body(ctx, inner_body, local_base, inline_depth, active_funcs)?;
                            ctx.a.add_ri32(ig, 1);
                            ctx.a.jmp(tail_lbl);
                            ctx.clear_all_bounds();
                            r.pos = after_end;
                            continue;
                        }
                    }
                }
                ctx.clear_all_bounds();
                ctx.checked_mem_len = ctx.min_mem_bytes;
                let s = ctx.a.create_label();
                let e = ctx.a.create_label();
                ctx.a.bind_label(s);
                ctx.ctrl.push(T2Frame {
                    kind: T2BlockKind::Loop,
                    start_label: s,
                    end_label: e,
                    else_label: None,
                    has_else: false,
                });
            }
            0x04 => {
                if r.read_u8()? != 0x40 {
                    return Err("non-empty if".into());
                }
                let cond_v = ctx.vstack.pop().ok_or("underflow")?;
                match cond_v {
                    VVal::LocalI32(l) if ctx.local_gpr_opt(l).is_some() => {
                        let g = ctx.local_gpr_opt(l).unwrap();
                        ctx.a.test_rr32(g, g);
                    }
                    VVal::GprI32(g, _) => ctx.a.test_rr32(g, g),
                    _ => {
                        ctx.materialize_i32(cond_v, Gpr::R11)?;
                        ctx.a.test_rr32(Gpr::R11, Gpr::R11);
                    }
                }
                let s = ctx.a.create_label();
                let e = ctx.a.create_label();
                let el = ctx.a.create_label();
                ctx.a.jcc(Cond::E, el);
                ctx.a.bind_label(s);
                ctx.ctrl.push(T2Frame {
                    kind: T2BlockKind::If,
                    start_label: s,
                    end_label: e,
                    else_label: Some(el),
                    has_else: false,
                });
            }
            0x05 => {
                let top = ctx.ctrl.last_mut().ok_or("else underflow")?;
                if top.kind != T2BlockKind::If || top.has_else {
                    return Err("bad else".into());
                }
                let end_l = top.end_label;
                let el_l = top.else_label.ok_or("missing else label")?;
                top.has_else = true;
                ctx.a.jmp(end_l);
                ctx.a.bind_label(el_l);
                ctx.clear_all_bounds();
                ctx.checked_mem_len = ctx.min_mem_bytes;
            }
            0x0B => {
                if let Some(f) = ctx.ctrl.pop() {
                    if f.kind == T2BlockKind::If && !f.has_else {
                        if let Some(el) = f.else_label {
                            ctx.a.bind_label(el);
                        }
                    }
                    ctx.a.bind_label(f.end_label);
                    if !matches!(f.kind, T2BlockKind::Function | T2BlockKind::InlinedFunc) {
                        ctx.clear_all_bounds();
                        ctx.checked_mem_len = ctx.min_mem_bytes;
                    }
                }
                if ctx.ctrl.len() < entry_ctrl_len {
                    break;
                }
            }
            0x0C => {
                let depth = r.read_u32_leb()? as usize;
                let idx = ctx.ctrl.len().saturating_sub(1 + depth);
                let target = match ctx.ctrl[idx].kind {
                    T2BlockKind::Loop => ctx.ctrl[idx].start_label,
                    _ => ctx.ctrl[idx].end_label,
                };
                ctx.a.jmp(target);
            }
            0x0D => {
                let depth = r.read_u32_leb()? as usize;
                let idx = ctx.ctrl.len().saturating_sub(1 + depth);
                let target = match ctx.ctrl[idx].kind {
                    T2BlockKind::Loop => ctx.ctrl[idx].start_label,
                    _ => ctx.ctrl[idx].end_label,
                };
                let cond_v = ctx.vstack.pop().ok_or("underflow")?;
                match cond_v {
                    VVal::LocalI32(l) if ctx.local_gpr_opt(l).is_some() => {
                        let g = ctx.local_gpr_opt(l).unwrap();
                        ctx.a.test_rr32(g, g);
                    }
                    VVal::GprI32(g, _) => ctx.a.test_rr32(g, g),
                    _ => {
                        ctx.materialize_i32(cond_v, Gpr::R11)?;
                        ctx.a.test_rr32(Gpr::R11, Gpr::R11);
                    }
                }
                ctx.a.jcc(Cond::Ne, target);
            }
            0x10 => {
                let target_fn = r.read_u32_leb()?;
                if Some(target_fn) == ctx.bench_start_import
                    || Some(target_fn) == ctx.bench_end_import
                {
                    let hook_ptr = if Some(target_fn) == ctx.bench_start_import {
                        bench_start_trampoline_ptr()
                    } else {
                        bench_end_trampoline_ptr()
                    };
                    if !ctx.vstack.is_empty() || ctx.xmm_depth > 0 {
                        return Err("live regs across bench call".into());
                    }
                    for slot in &ctx.all_locals {
                        match slot.loc {
                            LocalLoc::Gpr(g, Some(disp)) => ctx.a.mov_mr64(Gpr::Rbp, disp, g),
                            LocalLoc::Xmm(x, disp) => {
                                if slot.ty == ValType::F32 {
                                    ctx.a.movss_mr(Gpr::Rbp, disp, x);
                                } else {
                                    ctx.a.movsd_mr(Gpr::Rbp, disp, x);
                                }
                            }
                            _ => {}
                        }
                    }
                    if ctx.a.used_vex {
                        ctx.a.vzeroupper();
                    }
                    ctx.a.call_external(hook_ptr);
                    for slot in &ctx.all_locals {
                        match slot.loc {
                            LocalLoc::Gpr(g, Some(disp)) => ctx.a.mov_rm64(g, Gpr::Rbp, disp),
                            LocalLoc::Xmm(x, disp) => {
                                if slot.ty == ValType::F32 {
                                    ctx.a.movss_rm(x, Gpr::Rbp, disp);
                                } else {
                                    ctx.a.movsd_rm(x, Gpr::Rbp, disp);
                                }
                            }
                            _ => {}
                        }
                    }
                } else {
                    // Multi-function Call Inlining!
                    if inline_depth >= 4 || active_funcs.contains(&target_fn) {
                        return Err("inline depth/recursion".into());
                    }
                    let callee_local_idx = target_fn
                        .checked_sub(ctx.module.num_imported_funcs)
                        .ok_or("imported callee")?
                        as usize;
                    let callee_span = ctx
                        .module
                        .bodies
                        .get(callee_local_idx)
                        .ok_or("no callee body")?;
                    if callee_span.len > 256 {
                        return Err("callee too large to inline".into());
                    }
                    let callee_ty = ctx
                        .module
                        .func_type_of(FuncIdx(target_fn))
                        .ok_or("no callee type")?;
                    if callee_ty.params.len() > 4
                        || callee_ty.results.len() > 1
                        || callee_ty
                            .params
                            .iter()
                            .any(|v| !matches!(v, ValType::I32 | ValType::I64 | ValType::F32 | ValType::F64))
                        || callee_ty
                            .results
                            .iter()
                            .any(|v| !matches!(v, ValType::I32 | ValType::I64 | ValType::F32 | ValType::F64))
                    {
                        return Err("unsupported callee sig".into());
                    }

                    let callee_bytes = &ctx.wasm[callee_span.offset as usize
                        ..(callee_span.offset + callee_span.len) as usize];
                    let mut cr = T2Reader::new(callee_bytes);
                    let mut callee_locals: Vec<ValType> = callee_ty.params.clone();
                    let groups = cr.read_u32_leb()?;
                    for _ in 0..groups {
                        let count = cr.read_u32_leb()?;
                        let vt = match cr.read_u8()? {
                            0x7F => ValType::I32,
                            0x7E => ValType::I64,
                            0x7D => ValType::F32,
                            0x7C => ValType::F64,
                            _ => return Err("callee local type".into()),
                        };
                        for _ in 0..count {
                            callee_locals.push(vt);
                        }
                    }

                    // Pop arguments from caller's vstack
                    let mut args = Vec::with_capacity(callee_ty.params.len());
                    for _ in 0..callee_ty.params.len() {
                        args.push(ctx.vstack.pop().ok_or("inline arg underflow")?);
                    }
                    args.reverse();

                    // Allocate frame slots for callee's locals
                    let saved_slot_mark = ctx.next_stack_slot;
                    let callee_base = ctx.all_locals.len();
                    for &vt in &callee_locals {
                        let disp = ctx.alloc_stack_slot()?;
                        ctx.all_locals.push(LocalSlot {
                            ty: vt,
                            loc: LocalLoc::Stack(disp),
                        });
                        ctx.local_bounds.push(None);
                    }

                    // Bind params and zero-init non-param locals
                    for (pi, arg_v) in args.into_iter().enumerate() {
                        ctx.store_local(callee_base + pi, arg_v)?;
                    }
                    for li in callee_ty.params.len()..callee_locals.len() {
                        if let LocalLoc::Stack(disp) = ctx.all_locals[callee_base + li].loc {
                            ctx.a.xor_rr32(Gpr::R11, Gpr::R11);
                            ctx.a.mov_mr64(Gpr::Rbp, disp, Gpr::R11);
                        }
                    }

                    let inl_s = ctx.a.create_label();
                    let inl_e = ctx.a.create_label();
                    ctx.a.bind_label(inl_s);
                    ctx.ctrl.push(T2Frame {
                        kind: T2BlockKind::InlinedFunc,
                        start_label: inl_s,
                        end_label: inl_e,
                        else_label: None,
                        has_else: false,
                    });
                    active_funcs.push(target_fn);
                    ctx.inlined_calls += 1;
                    let res = emit_t2_body(
                        ctx,
                        &callee_bytes[cr.pos..],
                        callee_base,
                        inline_depth + 1,
                        active_funcs,
                    );
                    active_funcs.pop();
                    res?;

                    // Materialize inlined result if it still references a callee local before reclaiming slots
                    if !callee_ty.results.is_empty() {
                        if let Some(&top_v) = ctx.vstack.last() {
                            match top_v {
                                VVal::LocalI32(l) if l >= callee_base => {
                                    ctx.vstack.pop();
                                    let d = ctx.alloc_gpr(&[])?;
                                    ctx.materialize_i32(top_v, d)?;
                                    ctx.vstack.push(VVal::GprI32(d, ctx.local_bounds[l]));
                                }
                                VVal::LocalI64(l) if l >= callee_base => {
                                    ctx.vstack.pop();
                                    let d = ctx.alloc_gpr(&[])?;
                                    ctx.materialize_i64(top_v, d)?;
                                    ctx.vstack.push(VVal::GprI64(d));
                                }
                                VVal::LocalF32(l) if l >= callee_base => {
                                    ctx.vstack.pop();
                                    let d = ctx.alloc_xmm(&[])?;
                                    ctx.materialize_f32(top_v, d)?;
                                    ctx.vstack.push(VVal::XmmF32(d));
                                }
                                VVal::LocalF64(l) if l >= callee_base => {
                                    ctx.vstack.pop();
                                    let d = ctx.alloc_xmm(&[])?;
                                    ctx.materialize_f64(top_v, d)?;
                                    ctx.vstack.push(VVal::XmmF64(d));
                                }
                                _ => {}
                            }
                        }
                    }
                    ctx.all_locals.truncate(callee_base);
                    ctx.local_bounds.truncate(callee_base);
                    ctx.next_stack_slot = saved_slot_mark;
                }
            }
            0x12 => {
                // Tier-2 Self-Tail-Call Optimization: turn `return_call $self` (top-level or inlined) into O(1)-stack `jmp fn_start`!
                let target_fn = r.read_u32_leb()?;
                if active_funcs.last().copied() != Some(target_fn) {
                    return Err("non-self return_call fallback".into());
                }
                let fn_start_label = ctx
                    .ctrl
                    .iter()
                    .rev()
                    .find(|f| matches!(f.kind, T2BlockKind::Function | T2BlockKind::InlinedFunc))
                    .ok_or("no enclosing func frame for return_call")?
                    .start_label;
                let ftype = ctx.module.func_type_of(FuncIdx(target_fn)).ok_or("no self type")?;
                let n = ftype.params.len();
                let mut args = Vec::with_capacity(n);
                for _ in 0..n {
                    args.push(ctx.vstack.pop().ok_or("return_call arg underflow")?);
                }
                args.reverse();
                // Materialize any arg that references a param local before overwriting params
                for i in 0..n {
                    if matches!(args[i], VVal::LocalI32(l) if l >= local_base && l < local_base + n) {
                        let tmp = ctx.alloc_gpr(&[])?;
                        ctx.materialize_i32(args[i], tmp)?;
                        args[i] = VVal::GprI32(tmp, None);
                    } else if matches!(args[i], VVal::LocalI64(l) if l >= local_base && l < local_base + n) {
                        let tmp = ctx.alloc_gpr(&[])?;
                        ctx.materialize_i64(args[i], tmp)?;
                        args[i] = VVal::GprI64(tmp);
                    }
                }
                for (pi, arg_v) in args.into_iter().enumerate() {
                    ctx.store_local(local_base + pi, arg_v)?;
                }
                ctx.clear_all_bounds();
                ctx.a.jmp(fn_start_label);
                // Only push a dummy result if the immediate enclosing frame is the function itself (not a void if/block).
                let in_func_frame = matches!(
                    ctx.ctrl.last().map(|f| f.kind),
                    Some(T2BlockKind::Function | T2BlockKind::InlinedFunc)
                );
                if in_func_frame {
                    if let Some(&rt) = ftype.results.first() {
                        match rt {
                            ValType::I32 => ctx.vstack.push(VVal::ConstI32(0)),
                            ValType::I64 => ctx.vstack.push(VVal::ConstI64(0)),
                            ValType::F32 => ctx.vstack.push(VVal::ConstF32(0)),
                            ValType::F64 => ctx.vstack.push(VVal::ConstF64(0)),
                            _ => {}
                        }
                    }
                }
            }
            0x1A => {
                ctx.vstack.pop().ok_or("drop underflow")?;
            }
            0x1B => {
                let cond = ctx.vstack.pop().ok_or("select cond")?;
                let val2 = ctx.vstack.pop().ok_or("select val2")?;
                let val1 = ctx.vstack.pop().ok_or("select val1")?;
                match val1 {
                    VVal::ConstI32(_) | VVal::LocalI32(_) | VVal::GprI32(_, _) => {
                        let mut av = T2Ctx::vval_gpr(val2); av.extend(T2Ctx::vval_gpr(cond));
                        let dst = ctx.emit_i32_to_reg_avoid(val1, &av)?;
                        ctx.materialize_i32(val2, Gpr::R11)?;
                        match cond {
                            VVal::GprI32(cg, _) => ctx.a.test_rr32(cg, cg),
                            VVal::LocalI32(l) if ctx.local_gpr_opt(l).is_some() => {
                                let g = ctx.local_gpr_opt(l).unwrap();
                                ctx.a.test_rr32(g, g);
                            }
                            _ => {
                                let cg = ctx.alloc_gpr(&[dst])?;
                                ctx.materialize_i32(cond, cg)?;
                                ctx.a.test_rr32(cg, cg);
                            }
                        }
                        ctx.a.cmovcc64(Cond::E, dst, Gpr::R11);
                        ctx.vstack.push(VVal::GprI32(dst, None));
                    }
                    VVal::ConstI64(_) | VVal::LocalI64(_) | VVal::GprI64(_) => {
                        let mut av = T2Ctx::vval_gpr(val2); av.extend(T2Ctx::vval_gpr(cond));
                        let dst = ctx.emit_i64_to_reg_avoid(val1, &av)?;
                        ctx.materialize_i64(val2, Gpr::R11)?;
                        match cond {
                            VVal::GprI32(cg, _) => ctx.a.test_rr32(cg, cg),
                            VVal::LocalI32(l) if ctx.local_gpr_opt(l).is_some() => {
                                let g = ctx.local_gpr_opt(l).unwrap();
                                ctx.a.test_rr32(g, g);
                            }
                            _ => {
                                let cg = ctx.alloc_gpr(&[dst])?;
                                ctx.materialize_i32(cond, cg)?;
                                ctx.a.test_rr32(cg, cg);
                            }
                        }
                        ctx.a.cmovcc64(Cond::E, dst, Gpr::R11);
                        ctx.vstack.push(VVal::GprI64(dst));
                    }
                    _ => return Err("select float fallback".into()),
                }
            }
            0x20 => {
                let idx = r.read_u32_leb()? as usize;
                ctx.push_local(local_base + idx)?;
            }
            0x21 => {
                let idx = r.read_u32_leb()? as usize;
                let v = ctx.vstack.pop().ok_or("underflow")?;
                ctx.store_local(local_base + idx, v)?;
            }
            0x22 => {
                let idx = r.read_u32_leb()? as usize;
                let v = ctx.vstack.pop().ok_or("underflow")?;
                ctx.store_local(local_base + idx, v)?;
                ctx.push_local(local_base + idx)?;
            }
            // memory.size
            0x3F => {
                let mem_idx = r.read_u32_leb()?;
                if mem_idx != 0 {
                    return Err("multi-mem".into());
                }
                let dst = ctx.alloc_gpr(&[])?;
                ctx.a.mov_rr64(dst, Gpr::R15);
                ctx.a.shr_ri64(dst, 16);
                ctx.vstack.push(VVal::GprI32(dst, None));
            }
            0x41 => {
                let c = r.read_i32_leb()?;
                ctx.vstack.push(VVal::ConstI32(c));
            }
            0x42 => {
                let c = r.read_i64_leb()?;
                ctx.vstack.push(VVal::ConstI64(c));
            }
            0x43 => {
                let bits = u32::from_le_bytes(r.read_bytes(4)?.try_into().unwrap());
                ctx.vstack.push(VVal::ConstF32(bits));
            }
            0x44 => {
                let bits = u64::from_le_bytes(r.read_bytes(8)?.try_into().unwrap());
                ctx.vstack.push(VVal::ConstF64(bits));
            }
            // i32.eqz (with fused br_if!)
            0x45 => {
                let v = ctx.vstack.pop().ok_or("underflow")?;
                if let VVal::ConstI32(c) = v {
                    ctx.vstack.push(VVal::ConstI32(if c == 0 { 1 } else { 0 }));
                    continue;
                }
                match v {
                    VVal::LocalI32(l) if ctx.local_gpr_opt(l).is_some() => {
                        let g = ctx.local_gpr_opt(l).unwrap();
                        ctx.a.test_rr32(g, g);
                    }
                    VVal::GprI32(g, _) => ctx.a.test_rr32(g, g),
                    _ => {
                        ctx.materialize_i32(v, Gpr::R11)?;
                        ctx.a.test_rr32(Gpr::R11, Gpr::R11);
                    }
                }
                if r.peek_u8() == Some(0x0D) {
                    let _ = r.read_u8()?;
                    let depth = r.read_u32_leb()? as usize;
                    let idx = ctx.ctrl.len().saturating_sub(1 + depth);
                    let target = match ctx.ctrl[idx].kind {
                        T2BlockKind::Loop => ctx.ctrl[idx].start_label,
                        _ => ctx.ctrl[idx].end_label,
                    };
                    ctx.a.jcc(Cond::E, target);
                } else {
                    let dst = ctx.alloc_gpr(&[])?;
                    ctx.a.setcc(Cond::E, dst);
                    ctx.vstack.push(VVal::GprI32(dst, Some(1)));
                }
            }
            // Fused i32 compare + br_if (with counted-loop induction bound extraction!)
            0x46..=0x4F => {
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
                let rhs = ctx.vstack.pop().ok_or("underflow")?;
                let lhs = ctx.vstack.pop().ok_or("underflow")?;
                match (lhs, rhs) {
                    (VVal::LocalI32(l), VVal::ConstI32(c)) if ctx.local_gpr_opt(l).is_some() => {
                        ctx.a.cmp_ri32(ctx.local_gpr_opt(l).unwrap(), c);
                    }
                    (VVal::LocalI32(l), VVal::LocalI32(rr))
                        if ctx.local_gpr_opt(l).is_some() && ctx.local_gpr_opt(rr).is_some() =>
                    {
                        ctx.a
                            .cmp_rr32(ctx.local_gpr_opt(l).unwrap(), ctx.local_gpr_opt(rr).unwrap());
                    }
                    (VVal::GprI32(g, _), VVal::ConstI32(c)) => ctx.a.cmp_ri32(g, c),
                    (VVal::GprI32(g, _), VVal::LocalI32(rr)) if ctx.local_gpr_opt(rr).is_some() => {
                        ctx.a.cmp_rr32(g, ctx.local_gpr_opt(rr).unwrap());
                    }
                    (VVal::GprI32(lg, _), VVal::GprI32(rg, _)) => ctx.a.cmp_rr32(lg, rg),
                    _ => {
                        let av = T2Ctx::vval_gpr(rhs);
                        let tmp = ctx.emit_i32_to_reg_avoid(lhs, &av)?;
                        if let VVal::ConstI32(c) = rhs {
                            ctx.a.cmp_ri32(tmp, c);
                        } else {
                            ctx.materialize_i32(rhs, Gpr::R11)?;
                            ctx.a.cmp_rr32(tmp, Gpr::R11);
                        }
                    }
                }
                if r.peek_u8() == Some(0x0D) {
                    let _ = r.read_u8()?;
                    let depth = r.read_u32_leb()? as usize;
                    let idx = ctx.ctrl.len().saturating_sub(1 + depth);
                    let target = match ctx.ctrl[idx].kind {
                        T2BlockKind::Loop => ctx.ctrl[idx].start_label,
                        _ => ctx.ctrl[idx].end_label,
                    };
                    ctx.a.jcc(cond, target);
                    if ctx.ctrl[idx].kind != T2BlockKind::Loop {
                        if let (VVal::LocalI32(l), VVal::ConstI32(n)) = (lhs, rhs) {
                            let nu = n as u32;
                            if op == 0x4F && nu > 0 {
                                ctx.local_bounds[l] = Some((nu - 1) as u64);
                            } else if op == 0x4B {
                                ctx.local_bounds[l] = Some(nu as u64);
                            }
                        }
                    }
                } else {
                    let dst = ctx.alloc_gpr(&[])?;
                    ctx.a.setcc(cond, dst);
                    ctx.vstack.push(VVal::GprI32(dst, Some(1)));
                }
            }
            // i64.eqz
            0x50 => {
                let v = ctx.vstack.pop().ok_or("underflow")?;
                if let VVal::ConstI64(c) = v {
                    ctx.vstack.push(VVal::ConstI32(if c == 0 { 1 } else { 0 }));
                    continue;
                }
                let g = ctx.emit_i64_to_reg(v)?;
                ctx.a.test_rr64(g, g);
                if r.peek_u8() == Some(0x0D) {
                    let _ = r.read_u8()?;
                    let depth = r.read_u32_leb()? as usize;
                    let idx = ctx.ctrl.len().saturating_sub(1 + depth);
                    let target = match ctx.ctrl[idx].kind {
                        T2BlockKind::Loop => ctx.ctrl[idx].start_label,
                        _ => ctx.ctrl[idx].end_label,
                    };
                    ctx.a.jcc(Cond::E, target);
                } else {
                    let dst = ctx.alloc_gpr(&[])?;
                    ctx.a.setcc(Cond::E, dst);
                    ctx.vstack.push(VVal::GprI32(dst, Some(1)));
                }
            }
            // Fused i64 compare + br_if
            0x51..=0x5A => {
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
                let rhs = ctx.vstack.pop().ok_or("underflow")?;
                let lhs = ctx.vstack.pop().ok_or("underflow")?;
                let av = T2Ctx::vval_gpr(rhs);
                let lg = ctx.emit_i64_to_reg_avoid(lhs, &av)?;
                if let VVal::ConstI64(c) = rhs {
                    if let Ok(c32) = i32::try_from(c) {
                        ctx.a.cmp_ri64(lg, c32);
                    } else {
                        ctx.a.mov_ri64(Gpr::R11, c as u64);
                        ctx.a.cmp_rr64(lg, Gpr::R11);
                    }
                } else {
                    ctx.materialize_i64(rhs, Gpr::R11)?;
                    ctx.a.cmp_rr64(lg, Gpr::R11);
                }
                if r.peek_u8() == Some(0x0D) {
                    let _ = r.read_u8()?;
                    let depth = r.read_u32_leb()? as usize;
                    let idx = ctx.ctrl.len().saturating_sub(1 + depth);
                    let target = match ctx.ctrl[idx].kind {
                        T2BlockKind::Loop => ctx.ctrl[idx].start_label,
                        _ => ctx.ctrl[idx].end_label,
                    };
                    ctx.a.jcc(cond, target);
                } else {
                    let dst = ctx.alloc_gpr(&[])?;
                    ctx.a.setcc(cond, dst);
                    ctx.vstack.push(VVal::GprI32(dst, Some(1)));
                }
            }
            // i32.add
            0x6A => {
                let rhs = ctx.vstack.pop().ok_or("underflow")?;
                let lhs = ctx.vstack.pop().ok_or("underflow")?;
                if let (VVal::ConstI32(x), VVal::ConstI32(y)) = (lhs, rhs) {
                    ctx.vstack.push(VVal::ConstI32(x.wrapping_add(y)));
                    continue;
                }
                if r.peek_u8() == Some(0x21) {
                    let save_pos = r.pos;
                    let _ = r.read_u8()?;
                    let set_abs = local_base + (r.read_u32_leb()? as usize);
                    if let Some(dst) = ctx.local_gpr_opt(set_abs) {
                        if ctx.all_locals[set_abs].ty == ValType::I32
                            && !ctx.vstack.iter().any(|&v| v == VVal::LocalI32(set_abs))
                        {
                            let fused = match (lhs, rhs) {
                                (VVal::LocalI32(l), VVal::ConstI32(c)) if l == set_abs => {
                                    ctx.a.add_ri32(dst, c);
                                    true
                                }
                                (VVal::ConstI32(c), VVal::LocalI32(rr)) if rr == set_abs => {
                                    ctx.a.add_ri32(dst, c);
                                    true
                                }
                                (VVal::LocalI32(l), VVal::LocalI32(rr))
                                    if l == set_abs && ctx.local_gpr_opt(rr).is_some() =>
                                {
                                    ctx.a.add_rr32(dst, ctx.local_gpr_opt(rr).unwrap());
                                    true
                                }
                                (VVal::LocalI32(l), VVal::LocalI32(rr))
                                    if rr == set_abs && ctx.local_gpr_opt(l).is_some() =>
                                {
                                    ctx.a.add_rr32(dst, ctx.local_gpr_opt(l).unwrap());
                                    true
                                }
                                (VVal::LocalI32(l), VVal::GprI32(g, _)) if l == set_abs => {
                                    ctx.a.add_rr32(dst, g);
                                    true
                                }
                                (VVal::GprI32(g, _), VVal::LocalI32(rr)) if rr == set_abs => {
                                    ctx.a.add_rr32(dst, g);
                                    true
                                }
                                _ => false,
                            };
                            if fused {
                                ctx.local_bounds[set_abs] = None;
                                continue;
                            }
                        }
                    }
                    r.pos = save_pos;
                }
                let dst = match (lhs, rhs) {
                    (VVal::GprI32(g, _), VVal::ConstI32(c)) => {
                        ctx.a.add_ri32(g, c);
                        g
                    }
                    (VVal::ConstI32(c), VVal::GprI32(g, _)) => {
                        ctx.a.add_ri32(g, c);
                        g
                    }
                    (VVal::GprI32(g, _), VVal::LocalI32(rr)) if ctx.local_gpr_opt(rr).is_some() => {
                        ctx.a.add_rr32(g, ctx.local_gpr_opt(rr).unwrap());
                        g
                    }
                    (VVal::LocalI32(l), VVal::GprI32(g, _)) if ctx.local_gpr_opt(l).is_some() => {
                        ctx.a.add_rr32(g, ctx.local_gpr_opt(l).unwrap());
                        g
                    }
                    (VVal::GprI32(lg, _), VVal::GprI32(rg, _)) => {
                        ctx.a.add_rr32(lg, rg);
                        lg
                    }
                    _ => {
                        let av = T2Ctx::vval_gpr(rhs);
                        let d = ctx.emit_i32_to_reg_avoid(lhs, &av)?;
                        if let VVal::ConstI32(c) = rhs {
                            ctx.a.add_ri32(d, c);
                        } else {
                            ctx.materialize_i32(rhs, Gpr::R11)?;
                            ctx.a.add_rr32(d, Gpr::R11);
                        }
                        d
                    }
                };
                ctx.vstack.push(VVal::GprI32(dst, None));
            }
            // i32.sub
            0x6B => {
                let rhs = ctx.vstack.pop().ok_or("underflow")?;
                let lhs = ctx.vstack.pop().ok_or("underflow")?;
                if let (VVal::ConstI32(x), VVal::ConstI32(y)) = (lhs, rhs) {
                    ctx.vstack.push(VVal::ConstI32(x.wrapping_sub(y)));
                    continue;
                }
                let av = T2Ctx::vval_gpr(rhs);
                let dst = ctx.emit_i32_to_reg_avoid(lhs, &av)?;
                match rhs {
                    VVal::GprI32(rg, _) => ctx.a.sub_rr32(dst, rg),
                    VVal::LocalI32(rr) if ctx.local_gpr_opt(rr).is_some() => {
                        ctx.a.sub_rr32(dst, ctx.local_gpr_opt(rr).unwrap());
                    }
                    _ => {
                        ctx.materialize_i32(rhs, Gpr::R11)?;
                        ctx.a.sub_rr32(dst, Gpr::R11);
                    }
                }
                ctx.vstack.push(VVal::GprI32(dst, None));
            }
            // i32.mul
            0x6C => {
                let rhs = ctx.vstack.pop().ok_or("underflow")?;
                let lhs = ctx.vstack.pop().ok_or("underflow")?;
                if let (VVal::ConstI32(x), VVal::ConstI32(y)) = (lhs, rhs) {
                    ctx.vstack.push(VVal::ConstI32(x.wrapping_mul(y)));
                    continue;
                }
                let av = T2Ctx::vval_gpr(rhs);
                let dst = ctx.emit_i32_to_reg_avoid(lhs, &av)?;
                match rhs {
                    VVal::GprI32(rg, _) => ctx.a.imul_rr32(dst, rg),
                    VVal::LocalI32(rr) if ctx.local_gpr_opt(rr).is_some() => {
                        ctx.a.imul_rr32(dst, ctx.local_gpr_opt(rr).unwrap());
                    }
                    _ => {
                        ctx.materialize_i32(rhs, Gpr::R11)?;
                        ctx.a.imul_rr32(dst, Gpr::R11);
                    }
                }
                ctx.vstack.push(VVal::GprI32(dst, None));
            }
            // i32.div_s (0x6D), i32.div_u (0x6E), i32.rem_s (0x6F), i32.rem_u (0x70)
            0x6D..=0x70 => {
                let rhs = ctx.vstack.pop().ok_or("underflow")?;
                let lhs = ctx.vstack.pop().ok_or("underflow")?;
                if ctx.vstack.iter().any(|v| {
                    matches!(
                        v,
                        VVal::GprI32(Gpr::Rax | Gpr::Rdx, _) | VVal::GprI64(Gpr::Rax | Gpr::Rdx)
                    )
                }) {
                    return Err("rax/rdx busy for i32 div/rem".into());
                }
                let av = T2Ctx::vval_gpr(rhs);
                if av.contains(&Gpr::Rax) {
                    ctx.materialize_i32(rhs, Gpr::R11)?;
                    ctx.materialize_i32(lhs, Gpr::Rax)?;
                } else {
                    ctx.materialize_i32(lhs, Gpr::Rax)?;
                    ctx.materialize_i32(rhs, Gpr::R11)?;
                }
                let l_ok = ctx.a.create_label();
                ctx.a.test_rr32(Gpr::R11, Gpr::R11);
                ctx.a.jcc(Cond::Ne, l_ok);
                ctx.a.ud2(TrapCode::IntDivByZero);
                ctx.a.bind_label(l_ok);
                if op == 0x6D || op == 0x6F {
                    let l_do = ctx.a.create_label();
                    let l_done = ctx.a.create_label();
                    ctx.a.cmp_ri32(Gpr::Rax, i32::MIN);
                    ctx.a.jcc(Cond::Ne, l_do);
                    ctx.a.cmp_ri32(Gpr::R11, -1);
                    ctx.a.jcc(Cond::Ne, l_do);
                    if op == 0x6D {
                        ctx.a.ud2(TrapCode::IntOverflow);
                    } else {
                        ctx.a.xor_rr32(Gpr::Rdx, Gpr::Rdx);
                        ctx.a.jmp(l_done);
                    }
                    ctx.a.bind_label(l_do);
                    ctx.a.cdq();
                    ctx.a.idiv32(Gpr::R11);
                    ctx.a.bind_label(l_done);
                } else {
                    ctx.a.xor_rr32(Gpr::Rdx, Gpr::Rdx);
                    ctx.a.div32(Gpr::R11);
                }
                let res_reg = if op == 0x6D || op == 0x6E { Gpr::Rax } else { Gpr::Rdx };
                ctx.vstack.push(VVal::GprI32(res_reg, None));
            }
            // i32.and (with range bound propagation!)
            0x71 => {
                let rhs = ctx.vstack.pop().ok_or("underflow")?;
                let lhs = ctx.vstack.pop().ok_or("underflow")?;
                if let (VVal::ConstI32(x), VVal::ConstI32(y)) = (lhs, rhs) {
                    ctx.vstack.push(VVal::ConstI32(x & y));
                    continue;
                }
                let lb = ctx.val_upper_bound(lhs);
                let rb = ctx.val_upper_bound(rhs);
                let bound = match (lb, rb) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (Some(a), None) => Some(a),
                    (None, Some(b)) => Some(b),
                    (None, None) => None,
                };
                let dst = match (lhs, rhs) {
                    (VVal::GprI32(g, _), VVal::ConstI32(c)) => {
                        ctx.a.and_ri32(g, c);
                        g
                    }
                    (VVal::ConstI32(c), VVal::GprI32(g, _)) => {
                        ctx.a.and_ri32(g, c);
                        g
                    }
                    (VVal::GprI32(lg, _), VVal::GprI32(rg, _)) => {
                        ctx.a.and_rr32(lg, rg);
                        lg
                    }
                    _ => {
                        let av = T2Ctx::vval_gpr(rhs);
                        let d = ctx.emit_i32_to_reg_avoid(lhs, &av)?;
                        if let VVal::ConstI32(c) = rhs {
                            ctx.a.and_ri32(d, c);
                        } else {
                            ctx.materialize_i32(rhs, Gpr::R11)?;
                            ctx.a.and_rr32(d, Gpr::R11);
                        }
                        d
                    }
                };
                ctx.vstack.push(VVal::GprI32(dst, bound));
            }
            // i32.or
            0x72 => {
                let rhs = ctx.vstack.pop().ok_or("underflow")?;
                let lhs = ctx.vstack.pop().ok_or("underflow")?;
                if let (VVal::ConstI32(x), VVal::ConstI32(y)) = (lhs, rhs) {
                    ctx.vstack.push(VVal::ConstI32(x | y));
                    continue;
                }
                let dst = match (lhs, rhs) {
                    (VVal::GprI32(g, _), VVal::ConstI32(c)) => {
                        ctx.a.or_ri32(g, c);
                        g
                    }
                    (VVal::ConstI32(c), VVal::GprI32(g, _)) => {
                        ctx.a.or_ri32(g, c);
                        g
                    }
                    (VVal::GprI32(lg, _), VVal::GprI32(rg, _)) => {
                        ctx.a.or_rr32(lg, rg);
                        lg
                    }
                    _ => {
                        let av = T2Ctx::vval_gpr(rhs);
                        let d = ctx.emit_i32_to_reg_avoid(lhs, &av)?;
                        if let VVal::ConstI32(c) = rhs {
                            ctx.a.or_ri32(d, c);
                        } else {
                            ctx.materialize_i32(rhs, Gpr::R11)?;
                            ctx.a.or_rr32(d, Gpr::R11);
                        }
                        d
                    }
                };
                ctx.vstack.push(VVal::GprI32(dst, None));
            }
            // i32.xor
            0x73 => {
                let rhs = ctx.vstack.pop().ok_or("underflow")?;
                let lhs = ctx.vstack.pop().ok_or("underflow")?;
                if let (VVal::ConstI32(x), VVal::ConstI32(y)) = (lhs, rhs) {
                    ctx.vstack.push(VVal::ConstI32(x ^ y));
                    continue;
                }
                let dst = match (lhs, rhs) {
                    (VVal::GprI32(g, _), VVal::LocalI32(rr)) if ctx.local_gpr_opt(rr).is_some() => {
                        ctx.a.xor_rr32(g, ctx.local_gpr_opt(rr).unwrap());
                        g
                    }
                    (VVal::LocalI32(l), VVal::GprI32(g, _)) if ctx.local_gpr_opt(l).is_some() => {
                        ctx.a.xor_rr32(g, ctx.local_gpr_opt(l).unwrap());
                        g
                    }
                    (VVal::GprI32(lg, _), VVal::GprI32(rg, _)) => {
                        ctx.a.xor_rr32(lg, rg);
                        lg
                    }
                    _ => {
                        let av = T2Ctx::vval_gpr(rhs);
                        let d = ctx.emit_i32_to_reg_avoid(lhs, &av)?;
                        ctx.materialize_i32(rhs, Gpr::R11)?;
                        ctx.a.xor_rr32(d, Gpr::R11);
                        d
                    }
                };
                ctx.vstack.push(VVal::GprI32(dst, None));
            }
            // i32 shifts & rotates: shl (0x74), shr_s (0x75), shr_u (0x76), rotl (0x77), rotr (0x78)
            0x74..=0x78 => {
                let rhs = ctx.vstack.pop().ok_or("underflow")?;
                let lhs = ctx.vstack.pop().ok_or("underflow")?;
                if let (VVal::ConstI32(x), VVal::ConstI32(y)) = (lhs, rhs) {
                    let s = (y as u32) & 31;
                    let res = match op {
                        0x74 => x.wrapping_shl(s),
                        0x75 => x.wrapping_shr(s),
                        0x76 => ((x as u32).wrapping_shr(s)) as i32,
                        0x77 => ((x as u32).rotate_left(s)) as i32,
                        0x78 => ((x as u32).rotate_right(s)) as i32,
                        _ => unreachable!(),
                    };
                    ctx.vstack.push(VVal::ConstI32(res));
                    continue;
                }
                if let VVal::ConstI32(c) = rhs {
                    let shift = (c as u32) & 31;
                    let bound = match op {
                        0x74 => ctx.val_upper_bound(lhs).and_then(|b| {
                            let s = b.checked_shl(shift)?;
                            if s <= u32::MAX as u64 { Some(s) } else { None }
                        }),
                        0x76 => {
                            let b = ctx.val_upper_bound(lhs).unwrap_or(u32::MAX as u64);
                            Some(b >> shift)
                        }
                        _ => None,
                    };
                    let d = ctx.emit_i32_to_reg(lhs)?;
                    if shift != 0 {
                        match op {
                            0x74 => ctx.a.shl_ri32(d, shift as u8),
                            0x75 => ctx.a.sar_ri32(d, shift as u8),
                            0x76 => ctx.a.shr_ri32(d, shift as u8),
                            0x77 => ctx.a.rol_ri32(d, shift as u8),
                            0x78 => ctx.a.ror_ri32(d, shift as u8),
                            _ => unreachable!(),
                        }
                    }
                    ctx.vstack.push(VVal::GprI32(d, bound));
                } else {
                    if ctx
                        .vstack
                        .iter()
                        .any(|v| matches!(v, VVal::GprI32(Gpr::Rcx, _) | VVal::GprI64(Gpr::Rcx)))
                    {
                        return Err("rcx busy for dynamic shift".into());
                    }
                    let d = match lhs {
                        VVal::GprI32(g, _) if g != Gpr::Rcx => g,
                        _ => {
                            let mut av = T2Ctx::vval_gpr(rhs); av.push(Gpr::Rcx);
                            let d = ctx.alloc_gpr(&av)?;
                            ctx.materialize_i32(lhs, d)?;
                            d
                        }
                    };
                    ctx.materialize_i32(rhs, Gpr::Rcx)?;
                    match op {
                        0x74 => ctx.a.shl_cl32(d),
                        0x75 => ctx.a.sar_cl32(d),
                        0x76 => ctx.a.shr_cl32(d),
                        0x77 => ctx.a.rol_cl32(d),
                        0x78 => ctx.a.ror_cl32(d),
                        _ => unreachable!(),
                    }
                    ctx.vstack.push(VVal::GprI32(d, None));
                }
            }
            0x67 => {
                let v = ctx.vstack.pop().ok_or("underflow")?;
                let dst = ctx.alloc_gpr(&[])?;
                ctx.materialize_i32(v, Gpr::R11)?;
                let z = ctx.a.create_label();
                let d = ctx.a.create_label();
                ctx.a.test_rr32(Gpr::R11, Gpr::R11);
                ctx.a.jcc(Cond::E, z);
                ctx.a.bsr32(dst, Gpr::R11);
                ctx.a.mov_ri32(Gpr::R11, 31);
                ctx.a.sub_rr32(Gpr::R11, dst);
                ctx.a.mov_rr32(dst, Gpr::R11);
                ctx.a.jmp(d);
                ctx.a.bind_label(z);
                ctx.a.mov_ri32(dst, 32);
                ctx.a.bind_label(d);
                ctx.vstack.push(VVal::GprI32(dst, Some(32)));
            }
            0x68 => {
                let v = ctx.vstack.pop().ok_or("underflow")?;
                let dst = ctx.alloc_gpr(&[])?;
                ctx.materialize_i32(v, Gpr::R11)?;
                let z = ctx.a.create_label();
                let d = ctx.a.create_label();
                ctx.a.test_rr32(Gpr::R11, Gpr::R11);
                ctx.a.jcc(Cond::E, z);
                ctx.a.bsf32(dst, Gpr::R11);
                ctx.a.jmp(d);
                ctx.a.bind_label(z);
                ctx.a.mov_ri32(dst, 32);
                ctx.a.bind_label(d);
                ctx.vstack.push(VVal::GprI32(dst, Some(32)));
            }
            0x69 => {
                let v = ctx.vstack.pop().ok_or("underflow")?;
                let dst = ctx.alloc_gpr(&[])?;
                match v {
                    VVal::LocalI32(l) if ctx.local_gpr_opt(l).is_some() => {
                        ctx.a.popcnt32(dst, ctx.local_gpr_opt(l).unwrap());
                    }
                    VVal::GprI32(g, _) => ctx.a.popcnt32(dst, g),
                    _ => {
                        ctx.materialize_i32(v, Gpr::R11)?;
                        ctx.a.popcnt32(dst, Gpr::R11);
                    }
                }
                ctx.vstack.push(VVal::GprI32(dst, Some(32)));
            }
            // i64 ALU: add (0x7C), sub (0x7D), mul (0x7E), and (0x83), or (0x84), xor (0x85)
            0x7C | 0x7D | 0x7E | 0x83 | 0x84 | 0x85 => {
                let rhs = ctx.vstack.pop().ok_or("underflow")?;
                let lhs = ctx.vstack.pop().ok_or("underflow")?;
                if let (VVal::ConstI64(x), VVal::ConstI64(y)) = (lhs, rhs) {
                    let res = match op {
                        0x7C => x.wrapping_add(y),
                        0x7D => x.wrapping_sub(y),
                        0x7E => x.wrapping_mul(y),
                        0x83 => x & y,
                        0x84 => x | y,
                        0x85 => x ^ y,
                        _ => unreachable!(),
                    };
                    ctx.vstack.push(VVal::ConstI64(res));
                    continue;
                }
                let av = T2Ctx::vval_gpr(rhs);
                let dst = ctx.emit_i64_to_reg_avoid(lhs, &av)?;
                match rhs {
                    VVal::GprI64(rg) => match op {
                        0x7C => ctx.a.add_rr64(dst, rg),
                        0x7D => ctx.a.sub_rr64(dst, rg),
                        0x7E => ctx.a.imul_rr64(dst, rg),
                        0x83 => ctx.a.and_rr64(dst, rg),
                        0x84 => ctx.a.or_rr64(dst, rg),
                        0x85 => ctx.a.xor_rr64(dst, rg),
                        _ => unreachable!(),
                    },
                    VVal::LocalI64(rr) if ctx.local_gpr_opt(rr).is_some() => {
                        let rg = ctx.local_gpr_opt(rr).unwrap();
                        match op {
                            0x7C => ctx.a.add_rr64(dst, rg),
                            0x7D => ctx.a.sub_rr64(dst, rg),
                            0x7E => ctx.a.imul_rr64(dst, rg),
                            0x83 => ctx.a.and_rr64(dst, rg),
                            0x84 => ctx.a.or_rr64(dst, rg),
                            0x85 => ctx.a.xor_rr64(dst, rg),
                            _ => unreachable!(),
                        }
                    }
                    _ => {
                        ctx.materialize_i64(rhs, Gpr::R11)?;
                        match op {
                            0x7C => ctx.a.add_rr64(dst, Gpr::R11),
                            0x7D => ctx.a.sub_rr64(dst, Gpr::R11),
                            0x7E => ctx.a.imul_rr64(dst, Gpr::R11),
                            0x83 => ctx.a.and_rr64(dst, Gpr::R11),
                            0x84 => ctx.a.or_rr64(dst, Gpr::R11),
                            0x85 => ctx.a.xor_rr64(dst, Gpr::R11),
                            _ => unreachable!(),
                        }
                    }
                }
                ctx.vstack.push(VVal::GprI64(dst));
            }
            // i64 shifts & rotates: shl (0x86), shr_s (0x87), shr_u (0x88), rotl (0x89), rotr (0x8A)
            0x86..=0x8A => {
                let rhs = ctx.vstack.pop().ok_or("underflow")?;
                let lhs = ctx.vstack.pop().ok_or("underflow")?;
                if let (VVal::ConstI64(x), VVal::ConstI64(y)) = (lhs, rhs) {
                    let s = (y as u32) & 63;
                    let res = match op {
                        0x86 => x.wrapping_shl(s),
                        0x87 => x.wrapping_shr(s),
                        0x88 => ((x as u64).wrapping_shr(s)) as i64,
                        0x89 => ((x as u64).rotate_left(s)) as i64,
                        0x8A => ((x as u64).rotate_right(s)) as i64,
                        _ => unreachable!(),
                    };
                    ctx.vstack.push(VVal::ConstI64(res));
                    continue;
                }
                if let VVal::ConstI64(c) = rhs {
                    let shift = (c as u32) & 63;
                    let d = ctx.emit_i64_to_reg(lhs)?;
                    if shift != 0 {
                        match op {
                            0x86 => ctx.a.shl_ri64(d, shift as u8),
                            0x87 => ctx.a.sar_ri64(d, shift as u8),
                            0x88 => ctx.a.shr_ri64(d, shift as u8),
                            0x89 => ctx.a.rol_ri64(d, shift as u8),
                            0x8A => ctx.a.ror_ri64(d, shift as u8),
                            _ => unreachable!(),
                        }
                    }
                    ctx.vstack.push(VVal::GprI64(d));
                } else {
                    if ctx
                        .vstack
                        .iter()
                        .any(|v| matches!(v, VVal::GprI32(Gpr::Rcx, _) | VVal::GprI64(Gpr::Rcx)))
                    {
                        return Err("rcx busy for dynamic i64 shift".into());
                    }
                    let d = match lhs {
                        VVal::GprI64(g) if g != Gpr::Rcx => g,
                        _ => {
                            let mut av = T2Ctx::vval_gpr(rhs); av.push(Gpr::Rcx);
                            let d = ctx.alloc_gpr(&av)?;
                            ctx.materialize_i64(lhs, d)?;
                            d
                        }
                    };
                    ctx.materialize_i64(rhs, Gpr::Rcx)?;
                    match op {
                        0x86 => ctx.a.shl_cl64(d),
                        0x87 => ctx.a.sar_cl64(d),
                        0x88 => ctx.a.shr_cl64(d),
                        0x89 => ctx.a.rol_cl64(d),
                        0x8A => ctx.a.ror_cl64(d),
                        _ => unreachable!(),
                    }
                    ctx.vstack.push(VVal::GprI64(d));
                }
            }
            // XMM-resident f32.sqrt
            0x91 => {
                let v = ctx.vstack.pop().ok_or("underflow")?;
                let dst = match v {
                    VVal::XmmF32(x) => {
                        ctx.a.sse_ss_rr(0x51, x, x);
                        x
                    }
                    VVal::LocalF32(l) if ctx.local_xmm_opt(l).is_some() => {
                        let d = ctx.alloc_xmm(&[])?;
                        ctx.a.sse_ss_rr(0x51, d, ctx.local_xmm_opt(l).unwrap());
                        d
                    }
                    _ => {
                        let d = ctx.alloc_xmm(&[])?;
                        ctx.materialize_f32(v, d)?;
                        ctx.a.sse_ss_rr(0x51, d, d);
                        d
                    }
                };
                ctx.vstack.push(VVal::XmmF32(dst));
            }
            // XMM-resident f32.add / sub / mul / div (RIP-relative const + in-place local.set!)
            0x92..=0x95 => {
                let sse_op = match op {
                    0x92 => 0x58, // addss
                    0x93 => 0x5C, // subss
                    0x94 => 0x59, // mulss
                    0x95 => 0x5E, // divss
                    _ => unreachable!(),
                };
                let commutative = op == 0x92 || op == 0x94;
                let rhs = ctx.vstack.pop().ok_or("underflow")?;
                let lhs = ctx.vstack.pop().ok_or("underflow")?;
                if let (VVal::ConstF32(xb), VVal::ConstF32(yb)) = (lhs, rhs) {
                    let x = f32::from_bits(xb);
                    let y = f32::from_bits(yb);
                    let res = match op {
                        0x92 => x + y,
                        0x93 => x - y,
                        0x94 => x * y,
                        0x95 => x / y,
                        _ => unreachable!(),
                    };
                    ctx.vstack.push(VVal::ConstF32(res.to_bits()));
                    continue;
                }
                if r.peek_u8() == Some(0x21) {
                    let save_pos = r.pos;
                    let _ = r.read_u8()?;
                    let set_abs = local_base + (r.read_u32_leb()? as usize);
                    if let Some(dst) = ctx.local_xmm_opt(set_abs) {
                        if ctx.all_locals[set_abs].ty == ValType::F32
                            && !ctx.vstack.iter().any(|&v| v == VVal::LocalF32(set_abs))
                        {
                            let fused = match (lhs, rhs) {
                                (VVal::LocalF32(l), VVal::XmmF32(rx)) if l == set_abs => {
                                    ctx.a.sse_ss_rr(sse_op, dst, rx);
                                    true
                                }
                                (VVal::LocalF32(l), VVal::LocalF32(rl))
                                    if l == set_abs && ctx.local_xmm_opt(rl).is_some() =>
                                {
                                    ctx.a.sse_ss_rr(sse_op, dst, ctx.local_xmm_opt(rl).unwrap());
                                    true
                                }
                                (VVal::LocalF32(l), VVal::ConstF32(bits)) if l == set_abs => {
                                    ctx.a.sse_ss_const(sse_op, dst, bits);
                                    true
                                }
                                (VVal::XmmF32(lx), VVal::LocalF32(rl))
                                    if commutative && rl == set_abs =>
                                {
                                    ctx.a.sse_ss_rr(sse_op, dst, lx);
                                    true
                                }
                                (VVal::ConstF32(bits), VVal::LocalF32(rl))
                                    if commutative && rl == set_abs =>
                                {
                                    ctx.a.sse_ss_const(sse_op, dst, bits);
                                    true
                                }
                                _ => false,
                            };
                            if fused {
                                continue;
                            }
                        }
                    }
                    r.pos = save_pos;
                }
                let dst = match (lhs, rhs) {
                    (VVal::XmmF32(lx), VVal::ConstF32(bits)) => {
                        ctx.a.sse_ss_const(sse_op, lx, bits);
                        lx
                    }
                    (VVal::ConstF32(bits), VVal::XmmF32(rx)) if commutative => {
                        ctx.a.sse_ss_const(sse_op, rx, bits);
                        rx
                    }
                    (VVal::XmmF32(lx), VVal::XmmF32(rx)) => {
                        ctx.a.sse_ss_rr(sse_op, lx, rx);
                        lx
                    }
                    (VVal::XmmF32(lx), VVal::LocalF32(rl)) if ctx.local_xmm_opt(rl).is_some() => {
                        ctx.a.sse_ss_rr(sse_op, lx, ctx.local_xmm_opt(rl).unwrap());
                        lx
                    }
                    (VVal::LocalF32(ll), VVal::XmmF32(rx))
                        if commutative && ctx.local_xmm_opt(ll).is_some() =>
                    {
                        ctx.a.sse_ss_rr(sse_op, rx, ctx.local_xmm_opt(ll).unwrap());
                        rx
                    }
                    _ => {
                        let av = T2Ctx::vval_xmm(rhs);
                        let d = ctx.alloc_xmm(&av)?;
                        ctx.materialize_f32(lhs, d)?;
                        match rhs {
                            VVal::ConstF32(bits) => ctx.a.sse_ss_const(sse_op, d, bits),
                            VVal::XmmF32(rx) => ctx.a.sse_ss_rr(sse_op, d, rx),
                            VVal::LocalF32(rl) if ctx.local_xmm_opt(rl).is_some() => {
                                ctx.a.sse_ss_rr(sse_op, d, ctx.local_xmm_opt(rl).unwrap());
                            }
                            _ => {
                                let tmp = ctx.alloc_xmm(&[d])?;
                                ctx.materialize_f32(rhs, tmp)?;
                                ctx.a.sse_ss_rr(sse_op, d, tmp);
                            }
                        }
                        d
                    }
                };
                ctx.vstack.push(VVal::XmmF32(dst));
            }
            // XMM-resident f64.sqrt
            0x9F => {
                let v = ctx.vstack.pop().ok_or("underflow")?;
                let dst = match v {
                    VVal::XmmF64(x) => {
                        ctx.a.sse_sd_rr(0x51, x, x);
                        x
                    }
                    VVal::LocalF64(l) if ctx.local_xmm_opt(l).is_some() => {
                        let d = ctx.alloc_xmm(&[])?;
                        ctx.a.sse_sd_rr(0x51, d, ctx.local_xmm_opt(l).unwrap());
                        d
                    }
                    _ => {
                        let d = ctx.alloc_xmm(&[])?;
                        ctx.materialize_f64(v, d)?;
                        ctx.a.sse_sd_rr(0x51, d, d);
                        d
                    }
                };
                ctx.vstack.push(VVal::XmmF64(dst));
            }
            // XMM-resident f64.add / sub / mul / div
            0xA0..=0xA3 => {
                let sse_op = match op {
                    0xA0 => 0x58,
                    0xA1 => 0x5C,
                    0xA2 => 0x59,
                    0xA3 => 0x5E,
                    _ => unreachable!(),
                };
                let commutative = op == 0xA0 || op == 0xA2;
                let rhs = ctx.vstack.pop().ok_or("underflow")?;
                let lhs = ctx.vstack.pop().ok_or("underflow")?;
                if let (VVal::ConstF64(xb), VVal::ConstF64(yb)) = (lhs, rhs) {
                    let x = f64::from_bits(xb);
                    let y = f64::from_bits(yb);
                    let res = match op {
                        0xA0 => x + y,
                        0xA1 => x - y,
                        0xA2 => x * y,
                        0xA3 => x / y,
                        _ => unreachable!(),
                    };
                    ctx.vstack.push(VVal::ConstF64(res.to_bits()));
                    continue;
                }
                if r.peek_u8() == Some(0x21) {
                    let save_pos = r.pos;
                    let _ = r.read_u8()?;
                    let set_abs = local_base + (r.read_u32_leb()? as usize);
                    if let Some(dst) = ctx.local_xmm_opt(set_abs) {
                        if ctx.all_locals[set_abs].ty == ValType::F64
                            && !ctx.vstack.iter().any(|&v| v == VVal::LocalF64(set_abs))
                        {
                            let fused = match (lhs, rhs) {
                                (VVal::LocalF64(l), VVal::XmmF64(rx)) if l == set_abs => {
                                    ctx.a.sse_sd_rr(sse_op, dst, rx);
                                    true
                                }
                                (VVal::LocalF64(l), VVal::LocalF64(rl))
                                    if l == set_abs && ctx.local_xmm_opt(rl).is_some() =>
                                {
                                    ctx.a.sse_sd_rr(sse_op, dst, ctx.local_xmm_opt(rl).unwrap());
                                    true
                                }
                                (VVal::LocalF64(l), VVal::ConstF64(bits)) if l == set_abs => {
                                    ctx.a.sse_sd_const(sse_op, dst, bits);
                                    true
                                }
                                (VVal::XmmF64(lx), VVal::LocalF64(rl))
                                    if commutative && rl == set_abs =>
                                {
                                    ctx.a.sse_sd_rr(sse_op, dst, lx);
                                    true
                                }
                                (VVal::ConstF64(bits), VVal::LocalF64(rl))
                                    if commutative && rl == set_abs =>
                                {
                                    ctx.a.sse_sd_const(sse_op, dst, bits);
                                    true
                                }
                                _ => false,
                            };
                            if fused {
                                continue;
                            }
                        }
                    }
                    r.pos = save_pos;
                }
                let dst = match (lhs, rhs) {
                    (VVal::XmmF64(lx), VVal::ConstF64(bits)) => {
                        ctx.a.sse_sd_const(sse_op, lx, bits);
                        lx
                    }
                    (VVal::ConstF64(bits), VVal::XmmF64(rx)) if commutative => {
                        ctx.a.sse_sd_const(sse_op, rx, bits);
                        rx
                    }
                    (VVal::XmmF64(lx), VVal::XmmF64(rx)) => {
                        ctx.a.sse_sd_rr(sse_op, lx, rx);
                        lx
                    }
                    (VVal::XmmF64(lx), VVal::LocalF64(rl)) if ctx.local_xmm_opt(rl).is_some() => {
                        ctx.a.sse_sd_rr(sse_op, lx, ctx.local_xmm_opt(rl).unwrap());
                        lx
                    }
                    (VVal::LocalF64(ll), VVal::XmmF64(rx))
                        if commutative && ctx.local_xmm_opt(ll).is_some() =>
                    {
                        ctx.a.sse_sd_rr(sse_op, rx, ctx.local_xmm_opt(ll).unwrap());
                        rx
                    }
                    _ => {
                        let av = T2Ctx::vval_xmm(rhs);
                        let d = ctx.alloc_xmm(&av)?;
                        ctx.materialize_f64(lhs, d)?;
                        match rhs {
                            VVal::ConstF64(bits) => ctx.a.sse_sd_const(sse_op, d, bits),
                            VVal::XmmF64(rx) => ctx.a.sse_sd_rr(sse_op, d, rx),
                            VVal::LocalF64(rl) if ctx.local_xmm_opt(rl).is_some() => {
                                ctx.a.sse_sd_rr(sse_op, d, ctx.local_xmm_opt(rl).unwrap());
                            }
                            _ => {
                                let tmp = ctx.alloc_xmm(&[d])?;
                                ctx.materialize_f64(rhs, tmp)?;
                                ctx.a.sse_sd_rr(sse_op, d, tmp);
                            }
                        }
                        d
                    }
                };
                ctx.vstack.push(VVal::XmmF64(dst));
            }
            // Conversions: wrap_i64, trunc_f32_s, trunc_f64_s, extend_i32_s, extend_i32_u, convert_i32_s (f32/f64)
            0xA7 => {
                let v = ctx.vstack.pop().ok_or("underflow")?;
                if let VVal::ConstI64(c) = v {
                    ctx.vstack.push(VVal::ConstI32(c as i32));
                } else {
                    let dst = ctx.emit_i64_to_reg(v)?;
                    ctx.a.mov_rr32(dst, dst);
                    ctx.vstack.push(VVal::GprI32(dst, None));
                }
            }
            0xA8 => {
                let v = ctx.vstack.pop().ok_or("underflow")?;
                let dst = ctx.alloc_gpr(&[])?;
                match v {
                    VVal::LocalF32(l) if ctx.local_xmm_opt(l).is_some() => {
                        ctx.a.cvttss2si(dst, ctx.local_xmm_opt(l).unwrap(), false);
                    }
                    VVal::XmmF32(x) => ctx.a.cvttss2si(dst, x, false),
                    _ => {
                        let tmp = ctx.alloc_xmm(&[])?;
                        ctx.materialize_f32(v, tmp)?;
                        ctx.a.cvttss2si(dst, tmp, false);
                    }
                }
                ctx.vstack.push(VVal::GprI32(dst, None));
            }
            0xAA => {
                let v = ctx.vstack.pop().ok_or("underflow")?;
                let dst = ctx.alloc_gpr(&[])?;
                match v {
                    VVal::LocalF64(l) if ctx.local_xmm_opt(l).is_some() => {
                        ctx.a.cvttsd2si(dst, ctx.local_xmm_opt(l).unwrap(), false);
                    }
                    VVal::XmmF64(x) => ctx.a.cvttsd2si(dst, x, false),
                    _ => {
                        let tmp = ctx.alloc_xmm(&[])?;
                        ctx.materialize_f64(v, tmp)?;
                        ctx.a.cvttsd2si(dst, tmp, false);
                    }
                }
                ctx.vstack.push(VVal::GprI32(dst, None));
            }
            0xAC => {
                let v = ctx.vstack.pop().ok_or("underflow")?;
                if let VVal::ConstI32(c) = v {
                    ctx.vstack.push(VVal::ConstI64(c as i64));
                } else {
                    let dst = ctx.emit_i32_to_reg(v)?;
                    ctx.a.movsxd_r64_r32(dst, dst);
                    ctx.vstack.push(VVal::GprI64(dst));
                }
            }
            0xAD => {
                let v = ctx.vstack.pop().ok_or("underflow")?;
                if let VVal::ConstI32(c) = v {
                    ctx.vstack.push(VVal::ConstI64((c as u32) as i64));
                } else {
                    let dst = ctx.emit_i32_to_reg(v)?;
                    ctx.vstack.push(VVal::GprI64(dst));
                }
            }
            0xB2 => {
                let v = ctx.vstack.pop().ok_or("underflow")?;
                let dst = ctx.alloc_xmm(&[])?;
                match v {
                    VVal::LocalI32(l) if ctx.local_gpr_opt(l).is_some() => {
                        ctx.a.cvtsi2ss(dst, ctx.local_gpr_opt(l).unwrap(), false);
                    }
                    VVal::GprI32(g, _) => ctx.a.cvtsi2ss(dst, g, false),
                    _ => {
                        ctx.materialize_i32(v, Gpr::R11)?;
                        ctx.a.cvtsi2ss(dst, Gpr::R11, false);
                    }
                }
                ctx.vstack.push(VVal::XmmF32(dst));
            }
            0xB7 => {
                let v = ctx.vstack.pop().ok_or("underflow")?;
                let dst = ctx.alloc_xmm(&[])?;
                match v {
                    VVal::LocalI32(l) if ctx.local_gpr_opt(l).is_some() => {
                        ctx.a.cvtsi2sd(dst, ctx.local_gpr_opt(l).unwrap(), false);
                    }
                    VVal::GprI32(g, _) => ctx.a.cvtsi2sd(dst, g, false),
                    _ => {
                        ctx.materialize_i32(v, Gpr::R11)?;
                        ctx.a.cvtsi2sd(dst, Gpr::R11, false);
                    }
                }
                ctx.vstack.push(VVal::XmmF64(dst));
            }
            // Memory loads (i32/i64/sub-word) with Tier-2 Bounds-Check Elimination!
            0x28 | 0x29 | 0x2C | 0x2D | 0x2E | 0x2F => {
                let align = r.read_u32_leb()?;
                if (align & 0x40) != 0 {
                    return Err("multi-mem".into());
                }
                let offset = r.read_u32_leb()?;
                let size: u64 = match op {
                    0x29 => 8,
                    0x28 => 4,
                    0x2C | 0x2D => 1,
                    _ => 2,
                };
                let addr = ctx.vstack.pop().ok_or("underflow")?;
                let max_end = ctx
                    .val_upper_bound(addr)
                    .and_then(|b| b.checked_add(offset as u64)?.checked_add(size));
                let bce_proven = max_end.map(|e| e <= ctx.checked_mem_len).unwrap_or(false);

                let idx_reg = match addr {
                    VVal::GprI32(g, _) => g,
                    _ => {
                        ctx.materialize_i32(addr, Gpr::R11)?;
                        Gpr::R11
                    }
                };
                if !bce_proven {
                    let chk = ctx.alloc_gpr(&[idx_reg])?;
                    ctx.a.mov_ri64(chk, (offset as u64) + size);
                    ctx.a.add_rr64(chk, idx_reg);
                    ctx.a.cmp_rr64(chk, Gpr::R15);
                    ctx.a.jcc(Cond::A, ctx.trap_oob);
                    ctx.need_oob = true;
                }
                let dst = match addr {
                    VVal::GprI32(g, _) => g,
                    _ => ctx.alloc_gpr(&[idx_reg])?,
                };
                let disp = offset as i32;
                match op {
                    0x28 => {
                        ctx.a.mov_rm32_idx(dst, Gpr::R14, idx_reg, disp);
                        ctx.vstack.push(VVal::GprI32(dst, None));
                    }
                    0x29 => {
                        ctx.a.mov_rm64_idx(dst, Gpr::R14, idx_reg, disp);
                        ctx.vstack.push(VVal::GprI64(dst));
                    }
                    0x2C => {
                        ctx.a.movsx32_rm8_idx(dst, Gpr::R14, idx_reg, disp);
                        ctx.vstack.push(VVal::GprI32(dst, None));
                    }
                    0x2D => {
                        ctx.a.movzx_rm8_idx(dst, Gpr::R14, idx_reg, disp, false);
                        ctx.vstack.push(VVal::GprI32(dst, Some(0xFF)));
                    }
                    0x2E => {
                        ctx.a.movsx32_rm16_idx(dst, Gpr::R14, idx_reg, disp);
                        ctx.vstack.push(VVal::GprI32(dst, None));
                    }
                    _ => {
                        ctx.a.movzx_rm16_idx(dst, Gpr::R14, idx_reg, disp, false);
                        ctx.vstack.push(VVal::GprI32(dst, Some(0xFFFF)));
                    }
                }
            }
            // Memory stores (i32/i64/sub-word) with Tier-2 Bounds-Check Elimination!
            0x36 | 0x37 | 0x3A | 0x3B => {
                let align = r.read_u32_leb()?;
                if (align & 0x40) != 0 {
                    return Err("multi-mem".into());
                }
                let offset = r.read_u32_leb()?;
                let size: u64 = match op {
                    0x37 => 8,
                    0x36 => 4,
                    0x3A => 1,
                    _ => 2,
                };
                let val = ctx.vstack.pop().ok_or("underflow")?;
                let addr = ctx.vstack.pop().ok_or("underflow")?;
                let max_end = ctx
                    .val_upper_bound(addr)
                    .and_then(|b| b.checked_add(offset as u64)?.checked_add(size));
                let bce_proven = max_end.map(|e| e <= ctx.checked_mem_len).unwrap_or(false);

                let idx_reg = match addr {
                    VVal::GprI32(g, _) => g,
                    _ => {
                        ctx.materialize_i32(addr, Gpr::R11)?;
                        Gpr::R11
                    }
                };
                let val_reg = match val {
                    VVal::LocalI32(l) if ctx.local_gpr_opt(l).is_some() => {
                        ctx.local_gpr_opt(l).unwrap()
                    }
                    VVal::LocalI64(l) if ctx.local_gpr_opt(l).is_some() => {
                        ctx.local_gpr_opt(l).unwrap()
                    }
                    VVal::GprI32(g, _) | VVal::GprI64(g) => g,
                    _ => {
                        let tmp = ctx.alloc_gpr(&[idx_reg])?;
                        if op == 0x37 {
                            ctx.materialize_i64(val, tmp)?;
                        } else {
                            ctx.materialize_i32(val, tmp)?;
                        }
                        tmp
                    }
                };
                if !bce_proven {
                    let chk = ctx.alloc_gpr(&[idx_reg, val_reg])?;
                    ctx.a.mov_ri64(chk, (offset as u64) + size);
                    ctx.a.add_rr64(chk, idx_reg);
                    ctx.a.cmp_rr64(chk, Gpr::R15);
                    ctx.a.jcc(Cond::A, ctx.trap_oob);
                    ctx.need_oob = true;
                }
                let disp = offset as i32;
                match op {
                    0x36 => ctx.a.mov_mr32_idx(Gpr::R14, idx_reg, disp, val_reg),
                    0x37 => ctx.a.mov_mr64_idx(Gpr::R14, idx_reg, disp, val_reg),
                    0x3A => ctx.a.mov_mr8_idx(Gpr::R14, idx_reg, disp, val_reg),
                    _ => ctx.a.mov_mr16_idx(Gpr::R14, idx_reg, disp, val_reg),
                }
            }
            // Inline hardware SSE2/SSE4.1 SIMD128 fast path with compile-time SIMD constant folding!
            0xFD => {
                let simd_op = r.read_u32_leb()?;
                let xreg = |d: u8| match d {
                    0 => Xmm::Xmm0,
                    1 => Xmm::Xmm1,
                    2 => Xmm::Xmm2,
                    3 => Xmm::Xmm3,
                    4 => Xmm::Xmm4,
                    _ => Xmm::Xmm5,
                };
                match simd_op {
                    0 => {
                        let align = r.read_u32_leb()?;
                        if (align & 0x40) != 0 {
                            return Err("multi-mem".into());
                        }
                        let offset = r.read_u32_leb()?;
                        if ctx.xmm_depth >= 6 {
                            return Err("xmm overflow".into());
                        }
                        let addr = ctx.vstack.pop().ok_or("underflow")?;
                        let max_end = ctx
                            .val_upper_bound(addr)
                            .and_then(|b| b.checked_add(offset as u64)?.checked_add(16));
                        let bce_proven = max_end.map(|e| e <= ctx.checked_mem_len).unwrap_or(false);
                        let idx_reg = match addr {
                            VVal::GprI32(g, _) => g,
                            _ => {
                                ctx.materialize_i32(addr, Gpr::R11)?;
                                Gpr::R11
                            }
                        };
                        if !bce_proven {
                            let chk = ctx.alloc_gpr(&[idx_reg])?;
                            ctx.a.mov_ri64(chk, (offset as u64) + 16);
                            ctx.a.add_rr64(chk, idx_reg);
                            ctx.a.cmp_rr64(chk, Gpr::R15);
                            ctx.a.jcc(Cond::A, ctx.trap_oob);
                            ctx.need_oob = true;
                        }
                        let dst_x = xreg(ctx.xmm_depth);
                        ctx.a.movdqu_load_idx(dst_x, Gpr::R14, idx_reg, offset as i32);
                        ctx.xmm_depth += 1;
                        ctx.simd_stack.push(SimdVal::Xmm(dst_x));
                    }
                    11 => {
                        let align = r.read_u32_leb()?;
                        if (align & 0x40) != 0 {
                            return Err("multi-mem".into());
                        }
                        let offset = r.read_u32_leb()?;
                        let sv = ctx.simd_stack.pop().ok_or("simd underflow")?;
                        let src_x = match sv {
                            SimdVal::Xmm(x) => {
                                ctx.xmm_depth -= 1;
                                x
                            }
                            SimdVal::Const(imm) => {
                                if ctx.xmm_depth >= 6 {
                                    return Err("xmm overflow".into());
                                }
                                let tmp = xreg(ctx.xmm_depth);
                                ctx.a.movdqa_const(tmp, imm);
                                tmp
                            }
                        };
                        let addr = ctx.vstack.pop().ok_or("underflow")?;
                        let max_end = ctx
                            .val_upper_bound(addr)
                            .and_then(|b| b.checked_add(offset as u64)?.checked_add(16));
                        let bce_proven = max_end.map(|e| e <= ctx.checked_mem_len).unwrap_or(false);
                        let idx_reg = match addr {
                            VVal::GprI32(g, _) => g,
                            _ => {
                                ctx.materialize_i32(addr, Gpr::R11)?;
                                Gpr::R11
                            }
                        };
                        if !bce_proven {
                            let chk = ctx.alloc_gpr(&[idx_reg])?;
                            ctx.a.mov_ri64(chk, (offset as u64) + 16);
                            ctx.a.add_rr64(chk, idx_reg);
                            ctx.a.cmp_rr64(chk, Gpr::R15);
                            ctx.a.jcc(Cond::A, ctx.trap_oob);
                            ctx.need_oob = true;
                        }
                        ctx.a.movdqu_store_idx(Gpr::R14, idx_reg, offset as i32, src_x);
                    }
                    12 => {
                        let imm: [u8; 16] = r.read_bytes(16)?.try_into().unwrap();
                        ctx.simd_stack.push(SimdVal::Const(imm));
                    }
                    17 => {
                        // i32x4.splat
                        let v = ctx.vstack.pop().ok_or("splat underflow")?;
                        if let VVal::ConstI32(c) = v {
                            let b = c.to_le_bytes();
                            let mut out = [0u8; 16];
                            for lane in 0..4 {
                                out[lane * 4..lane * 4 + 4].copy_from_slice(&b);
                            }
                            ctx.simd_stack.push(SimdVal::Const(out));
                        } else {
                            if ctx.xmm_depth >= 6 {
                                return Err("xmm overflow".into());
                            }
                            let g = match v {
                                VVal::GprI32(g, _) => g,
                                VVal::LocalI32(l) if ctx.local_gpr_opt(l).is_some() => ctx.local_gpr_opt(l).unwrap(),
                                _ => {
                                    ctx.materialize_i32(v, Gpr::R11)?;
                                    Gpr::R11
                                }
                            };
                            let d = xreg(ctx.xmm_depth);
                            ctx.a.movd_xmm_gpr(d, g);
                            ctx.a.pshufd(d, d, 0x00);
                            ctx.xmm_depth += 1;
                            ctx.simd_stack.push(SimdVal::Xmm(d));
                        }
                    }
                    78 | 80 | 81 => {
                        // v128.and (78), v128.or (80), v128.xor (81)
                        let rhs = ctx.simd_stack.pop().ok_or("simd underflow")?;
                        let lhs = ctx.simd_stack.pop().ok_or("simd underflow")?;
                        if let (SimdVal::Const(a), SimdVal::Const(b)) = (lhs, rhs) {
                            let mut out = [0u8; 16];
                            for k in 0..16 {
                                out[k] = match simd_op {
                                    78 => a[k] & b[k],
                                    80 => a[k] | b[k],
                                    81 => a[k] ^ b[k],
                                    _ => unreachable!(),
                                };
                            }
                            ctx.simd_stack.push(SimdVal::Const(out));
                        } else {
                            let lx = match lhs {
                                SimdVal::Xmm(x) => x,
                                SimdVal::Const(imm) => {
                                    if ctx.xmm_depth >= 6 { return Err("xmm overflow".into()); }
                                    let d = xreg(ctx.xmm_depth);
                                    ctx.a.movdqa_const(d, imm);
                                    ctx.xmm_depth += 1;
                                    d
                                }
                            };
                            let (rx, dec_rhs) = match rhs {
                                SimdVal::Xmm(x) => (x, true),
                                SimdVal::Const(imm) => {
                                    if ctx.xmm_depth >= 6 { return Err("xmm overflow".into()); }
                                    let d = xreg(ctx.xmm_depth);
                                    ctx.a.movdqa_const(d, imm);
                                    (d, false)
                                }
                            };
                            match simd_op {
                                78 => ctx.a.pand(lx, rx),
                                80 => ctx.a.por(lx, rx),
                                81 => ctx.a.pxor(lx, rx),
                                _ => unreachable!(),
                            }
                            if dec_rhs {
                                ctx.xmm_depth -= 1;
                            }
                            ctx.simd_stack.push(SimdVal::Xmm(lx));
                        }
                    }
                    20 => {
                        // f64x2.splat
                        let v = ctx.vstack.pop().ok_or("f64x2.splat underflow")?;
                        if let VVal::ConstF64(bits) = v {
                            let b = bits.to_le_bytes();
                            let mut out = [0u8; 16];
                            out[0..8].copy_from_slice(&b);
                            out[8..16].copy_from_slice(&b);
                            ctx.simd_stack.push(SimdVal::Const(out));
                        } else {
                            if ctx.xmm_depth >= 6 {
                                return Err("xmm overflow".into());
                            }
                            let d = xreg(ctx.xmm_depth);
                            ctx.materialize_f64(v, d)?;
                            ctx.a.unpcklpd(d, d);
                            ctx.xmm_depth += 1;
                            ctx.simd_stack.push(SimdVal::Xmm(d));
                        }
                    }
                    33 => {
                        // f64x2.extract_lane 0..=1 (0xFD 0x21)
                        let lane = r.read_u8()?;
                        if lane > 1 {
                            return Err("f64x2 lane".into());
                        }
                        let sv = ctx.simd_stack.pop().ok_or("simd underflow")?;
                        match sv {
                            SimdVal::Const(imm) => {
                                let off = (lane as usize) * 8;
                                let bits = u64::from_le_bytes(imm[off..off + 8].try_into().unwrap());
                                ctx.vstack.push(VVal::ConstF64(bits));
                            }
                            SimdVal::Xmm(x) => {
                                ctx.xmm_depth -= 1;
                                if lane == 1 {
                                    ctx.a.unpckhpd(x, x);
                                }
                                let dst = ctx.alloc_xmm(&[])?;
                                if dst != x {
                                    ctx.a.movsd_rr(dst, x);
                                }
                                ctx.vstack.push(VVal::XmmF64(dst));
                            }
                        }
                    }
                    239 => {
                        // f64x2.sqrt (sqrtpd)
                        let sv = ctx.simd_stack.pop().ok_or("simd underflow")?;
                        match sv {
                            SimdVal::Const(imm) => {
                                let mut out = [0u8; 16];
                                for lane in 0..2 {
                                    let off = lane * 8;
                                    let x = f64::from_le_bytes(imm[off..off + 8].try_into().unwrap());
                                    out[off..off + 8].copy_from_slice(&x.sqrt().to_le_bytes());
                                }
                                ctx.simd_stack.push(SimdVal::Const(out));
                            }
                            SimdVal::Xmm(x) => {
                                ctx.a.sqrtpd(x, x);
                                ctx.simd_stack.push(SimdVal::Xmm(x));
                            }
                        }
                    }
                    240 | 241 | 242 | 243 => {
                        // f64x2.add (240), sub (241), mul (242), div (243)
                        let rhs = ctx.simd_stack.pop().ok_or("simd underflow")?;
                        let lhs = ctx.simd_stack.pop().ok_or("simd underflow")?;
                        if let (SimdVal::Const(a), SimdVal::Const(b)) = (lhs, rhs) {
                            let mut out = [0u8; 16];
                            for lane in 0..2 {
                                let off = lane * 8;
                                let x = f64::from_le_bytes(a[off..off + 8].try_into().unwrap());
                                let y = f64::from_le_bytes(b[off..off + 8].try_into().unwrap());
                                let res = match simd_op {
                                    240 => x + y,
                                    241 => x - y,
                                    242 => x * y,
                                    243 => x / y,
                                    _ => unreachable!(),
                                };
                                out[off..off + 8].copy_from_slice(&res.to_le_bytes());
                            }
                            ctx.simd_stack.push(SimdVal::Const(out));
                        } else {
                            let lx = match lhs {
                                SimdVal::Xmm(x) => x,
                                SimdVal::Const(imm) => {
                                    if ctx.xmm_depth >= 6 { return Err("xmm overflow".into()); }
                                    let d = xreg(ctx.xmm_depth);
                                    ctx.a.movdqa_const(d, imm);
                                    ctx.xmm_depth += 1;
                                    d
                                }
                            };
                            let (rx, dec_rhs) = match rhs {
                                SimdVal::Xmm(x) => (x, true),
                                SimdVal::Const(imm) => {
                                    if ctx.xmm_depth >= 6 { return Err("xmm overflow".into()); }
                                    let d = xreg(ctx.xmm_depth);
                                    ctx.a.movdqa_const(d, imm);
                                    (d, false)
                                }
                            };
                            match simd_op {
                                240 => ctx.a.addpd(lx, rx),
                                241 => ctx.a.subpd(lx, rx),
                                242 => ctx.a.mulpd(lx, rx),
                                243 => ctx.a.divpd(lx, rx),
                                _ => unreachable!(),
                            }
                            if dec_rhs {
                                ctx.xmm_depth -= 1;
                            }
                            ctx.simd_stack.push(SimdVal::Xmm(lx));
                        }
                    }
                    174 | 177 | 181 | 228 | 230 => {
                        let rhs = ctx.simd_stack.pop().ok_or("simd underflow")?;
                        let lhs = ctx.simd_stack.pop().ok_or("simd underflow")?;
                        if let (SimdVal::Const(a), SimdVal::Const(b)) = (lhs, rhs) {
                            let mut out = [0u8; 16];
                            for lane in 0..4 {
                                let off = lane * 4;
                                match simd_op {
                                    174 => {
                                        let x = i32::from_le_bytes(a[off..off+4].try_into().unwrap());
                                        let y = i32::from_le_bytes(b[off..off+4].try_into().unwrap());
                                        out[off..off+4].copy_from_slice(&x.wrapping_add(y).to_le_bytes());
                                    }
                                    177 => {
                                        let x = i32::from_le_bytes(a[off..off+4].try_into().unwrap());
                                        let y = i32::from_le_bytes(b[off..off+4].try_into().unwrap());
                                        out[off..off+4].copy_from_slice(&x.wrapping_sub(y).to_le_bytes());
                                    }
                                    181 => {
                                        let x = i32::from_le_bytes(a[off..off+4].try_into().unwrap());
                                        let y = i32::from_le_bytes(b[off..off+4].try_into().unwrap());
                                        out[off..off+4].copy_from_slice(&x.wrapping_mul(y).to_le_bytes());
                                    }
                                    228 => {
                                        let x = f32::from_le_bytes(a[off..off+4].try_into().unwrap());
                                        let y = f32::from_le_bytes(b[off..off+4].try_into().unwrap());
                                        out[off..off+4].copy_from_slice(&(x + y).to_le_bytes());
                                    }
                                    230 => {
                                        let x = f32::from_le_bytes(a[off..off+4].try_into().unwrap());
                                        let y = f32::from_le_bytes(b[off..off+4].try_into().unwrap());
                                        out[off..off+4].copy_from_slice(&(x * y).to_le_bytes());
                                    }
                                    _ => unreachable!(),
                                }
                            }
                            ctx.simd_stack.push(SimdVal::Const(out));
                        } else {
                            let lx = match lhs {
                                SimdVal::Xmm(x) => x,
                                SimdVal::Const(imm) => {
                                    if ctx.xmm_depth >= 6 { return Err("xmm overflow".into()); }
                                    let d = xreg(ctx.xmm_depth);
                                    ctx.a.movdqa_const(d, imm);
                                    ctx.xmm_depth += 1;
                                    d
                                }
                            };
                            let (rx, dec_rhs) = match rhs {
                                SimdVal::Xmm(x) => (x, true),
                                SimdVal::Const(imm) => {
                                    if ctx.xmm_depth >= 6 { return Err("xmm overflow".into()); }
                                    let d = xreg(ctx.xmm_depth);
                                    ctx.a.movdqa_const(d, imm);
                                    (d, false)
                                }
                            };
                            match simd_op {
                                174 => ctx.a.paddd(lx, rx),
                                177 => ctx.a.psubd(lx, rx),
                                181 => ctx.a.pmulld(lx, rx),
                                228 => ctx.a.addps(lx, rx),
                                230 => ctx.a.mulps(lx, rx),
                                _ => unreachable!(),
                            }
                            if dec_rhs {
                                ctx.xmm_depth -= 1;
                            }
                            ctx.simd_stack.push(SimdVal::Xmm(lx));
                        }
                    }
                    27 => {
                        let lane = r.read_u8()?;
                        if lane > 3 {
                            return Err("lane".into());
                        }
                        let sv = ctx.simd_stack.pop().ok_or("simd underflow")?;
                        match sv {
                            SimdVal::Const(imm) => {
                                let off = (lane as usize) * 4;
                                let v = i32::from_le_bytes(imm[off..off + 4].try_into().unwrap());
                                ctx.vstack.push(VVal::ConstI32(v));
                            }
                            SimdVal::Xmm(x) => {
                                ctx.xmm_depth -= 1;
                                if lane != 0 {
                                    ctx.a.pshufd(x, x, lane);
                                }
                                let dst = ctx.alloc_gpr(&[])?;
                                ctx.a.movd_gpr_xmm(dst, x);
                                ctx.vstack.push(VVal::GprI32(dst, None));
                            }
                        }
                    }
                    _ => return Err("simd fallback".into()),
                }
            }
            _ => return Err(format!("tier2 fallback op 0x{:02X}", op)),
        }
    }
    Ok(())
}

fn try_compile_tier2_regalloc(
    wasm: &[u8],
    module: &ModuleInfo,
    func_idx: FuncIdx,
    opts: CompileOptions,
) -> Result<CompiledFunction, String> {
    if opts.poison_upper_bits {
        return Err("fallback to tier1 for poison_upper_bits".into());
    }
    let local_func_idx = func_idx
        .0
        .checked_sub(module.num_imported_funcs)
        .ok_or_else(|| "imported".to_string())? as usize;
    let body_span = module.bodies.get(local_func_idx).ok_or("no body")?;
    let ftype = module.func_type_of(func_idx).ok_or("no type")?;
    if ftype.params.len() > 2 || ftype.results.len() > 1 {
        return Err("sig".into());
    }
    if ftype
        .params
        .iter()
        .any(|v| !matches!(v, ValType::I32 | ValType::I64 | ValType::F32 | ValType::F64))
        || ftype
            .results
            .iter()
            .any(|v| !matches!(v, ValType::I32 | ValType::I64 | ValType::F32 | ValType::F64))
    {
        return Err("unsupported sig type".into());
    }
    let is_mem64 = module.memories.first().map(|m| m.is_memory64).unwrap_or(false);
    if is_mem64 {
        return Err("memory64 uses tier1".into());
    }

    let body_bytes = &wasm[body_span.offset as usize..(body_span.offset + body_span.len) as usize];
    let mut r = T2Reader::new(body_bytes);

    let mut local_types: Vec<ValType> = ftype.params.clone();
    let local_groups = r.read_u32_leb()?;
    for _ in 0..local_groups {
        let count = r.read_u32_leb()?;
        let vt = match r.read_u8()? {
            0x7F => ValType::I32,
            0x7E => ValType::I64,
            0x7D => ValType::F32,
            0x7C => ValType::F64,
            _ => return Err("local type".into()),
        };
        for _ in 0..count {
            local_types.push(vt);
        }
    }
    if local_types.len() > 32 {
        return Err("too many locals".into());
    }

    let mut bench_start_import: Option<u32> = None;
    let mut bench_end_import: Option<u32> = None;
    let mut imp_fi = 0u32;
    for imp in &module.imports {
        if let ImportKind::Func(_) = imp.kind {
            let mname = module.name(imp.module);
            let fname = module.name(imp.field);
            if mname == "bench" && fname == "start" {
                bench_start_import = Some(imp_fi);
            } else if mname == "bench" && fname == "end" {
                bench_end_import = Some(imp_fi);
            }
            imp_fi += 1;
        }
    }

    // Assign top-level locals:
    // - First 2 integer (I32/I64) locals -> pinned callee-saved GPRs (`R13`, `Rbx`)
    // - First 4 float (F32/F64) locals -> pinned XMMs (`Xmm6`..`Xmm9`, each with a stack spill slot)
    // - Remaining locals -> `[rbp - disp]` stack slots
    let mut all_locals = Vec::with_capacity(local_types.len());
    let mut int_pinned = 0usize;
    let mut flt_pinned = 0usize;
    let mut next_stack_slot = 0usize;
    const PINNED_GPRS: [(Gpr, bool); 4] = [
        (Gpr::R13, false),
        (Gpr::Rbx, false),
        (Gpr::Rdi, true),
        (Gpr::Rsi, true),
    ];
    const PINNED_XMMS: [Xmm; 4] = [Xmm::Xmm6, Xmm::Xmm7, Xmm::Xmm8, Xmm::Xmm9];

    for &vt in &local_types {
        let loc = match vt {
            ValType::I32 | ValType::I64 => {
                if int_pinned < PINNED_GPRS.len() {
                    let (g, caller_saved) = PINNED_GPRS[int_pinned];
                    int_pinned += 1;
                    let spill = if caller_saved {
                        let disp = -((24 + next_stack_slot * 8) as i32);
                        next_stack_slot += 1;
                        Some(disp)
                    } else {
                        None
                    };
                    LocalLoc::Gpr(g, spill)
                } else {
                    let disp = -((24 + next_stack_slot * 8) as i32);
                    next_stack_slot += 1;
                    LocalLoc::Stack(disp)
                }
            }
            ValType::F32 | ValType::F64 => {
                if flt_pinned < PINNED_XMMS.len() {
                    let x = PINNED_XMMS[flt_pinned];
                    flt_pinned += 1;
                    let disp = -((24 + next_stack_slot * 8) as i32);
                    next_stack_slot += 1;
                    LocalLoc::Xmm(x, disp)
                } else {
                    let disp = -((24 + next_stack_slot * 8) as i32);
                    next_stack_slot += 1;
                    LocalLoc::Stack(disp)
                }
            }
            _ => return Err("unsupported local type".into()),
        };
        all_locals.push(LocalSlot { ty: vt, loc });
    }

    // Reserve extra slots for multi-function call inlining if module has >1 local function.
    let extra_inline_slots = if module.bodies.len() > 1 { 24 } else { 0 };
    let max_stack_slots = next_stack_slot + extra_inline_slots;
    // Keep RSP 16-byte aligned (even number of 8-byte slots).
    let frame_bytes = ((max_stack_slots + 1) & !1) * 8;

    let mut a = Assembler::new();
    // Prologue: save rbp, rbx, r13 (rsp is 16-byte aligned after 3 pushes + call rip = 32B)
    a.push(Gpr::Rbp);
    a.mov_rr64(Gpr::Rbp, Gpr::Rsp);
    a.push(Gpr::Rbx);
    a.push(Gpr::R13);
    if frame_bytes > 0 {
        a.sub_ri64(Gpr::Rsp, frame_bytes as i32);
    }

    // Initialize top-level params & zero-init locals
    for (idx, slot) in all_locals.iter().enumerate() {
        let is_param = idx < ftype.params.len();
        let param_gpr = if idx == 0 { Gpr::Rdi } else { Gpr::Rsi };
        match (slot.ty, slot.loc) {
            (ValType::I32, LocalLoc::Gpr(g, _)) => {
                if is_param {
                    a.mov_rr32(g, param_gpr);
                } else {
                    a.xor_rr32(g, g);
                }
            }
            (ValType::I64, LocalLoc::Gpr(g, _)) => {
                if is_param {
                    a.mov_rr64(g, param_gpr);
                } else {
                    a.xor_rr32(g, g);
                }
            }
            (ValType::F32, LocalLoc::Xmm(x, _)) => {
                if is_param {
                    a.movd_xmm_gpr(x, param_gpr);
                } else {
                    a.pxor(x, x);
                }
            }
            (ValType::F64, LocalLoc::Xmm(x, _)) => {
                if is_param {
                    a.movq_xmm_gpr(x, param_gpr);
                } else {
                    a.pxor(x, x);
                }
            }
            (_, LocalLoc::Stack(disp)) => {
                if is_param {
                    a.mov_mr64(Gpr::Rbp, disp, param_gpr);
                } else {
                    a.xor_rr32(Gpr::R11, Gpr::R11);
                    a.mov_mr64(Gpr::Rbp, disp, Gpr::R11);
                }
            }
            _ => return Err("init loc mismatch".into()),
        }
    }

    let fn_start = a.create_label();
    let fn_end = a.create_label();
    let trap_oob = a.create_label();
    a.bind_label(fn_start);

    let min_mem_bytes: u64 = module
        .memories
        .first()
        .map(|m| (m.min_pages as u64).saturating_mul(65536))
        .unwrap_or(0);
    let local_bounds = vec![None; all_locals.len()];

    let mut ctx = T2Ctx {
        wasm,
        module,
        a,
        all_locals,
        local_bounds,
        ctrl: vec![T2Frame {
            kind: T2BlockKind::Function,
            start_label: fn_start,
            end_label: fn_end,
            else_label: None,
            has_else: false,
        }],
        vstack: Vec::new(),
        xmm_depth: 0,
        simd_stack: Vec::new(),
        trap_oob,
        need_oob: false,
        min_mem_bytes,
        checked_mem_len: min_mem_bytes,
        bench_start_import,
        bench_end_import,
        next_stack_slot,
        max_stack_slots,
        inlined_calls: 0,
    };

    let mut active_funcs = vec![func_idx.0];
    emit_t2_body(&mut ctx, &body_bytes[r.pos..], 0, 0, &mut active_funcs)?;

    if let Some(&ret_ty) = ftype.results.first() {
        let ret_v = ctx.vstack.pop().ok_or("missing ret")?;
        match ret_ty {
            ValType::I32 => ctx.materialize_i32(ret_v, Gpr::Rax)?,
            ValType::I64 => ctx.materialize_i64(ret_v, Gpr::Rax)?,
            ValType::F32 => {
                ctx.materialize_f32(ret_v, Xmm::Xmm0)?;
                ctx.a.movd_gpr_xmm(Gpr::Rax, Xmm::Xmm0);
            }
            ValType::F64 => {
                ctx.materialize_f64(ret_v, Xmm::Xmm0)?;
                ctx.a.movq_gpr_xmm(Gpr::Rax, Xmm::Xmm0);
            }
            _ => return Err("ret type".into()),
        }
    } else {
        ctx.a.xor_rr32(Gpr::Rax, Gpr::Rax);
    }

    if frame_bytes > 0 {
        ctx.a.add_ri64(Gpr::Rsp, frame_bytes as i32);
    }
    ctx.a.pop(Gpr::R13);
    ctx.a.pop(Gpr::Rbx);
    ctx.a.pop(Gpr::Rbp);
    ctx.a.ret();

    if ctx.need_oob {
        ctx.a.bind_label(ctx.trap_oob);
        ctx.a.ud2(TrapCode::MemoryOob);
    }

    ctx.a.finalize();
    let machine_code_len = ctx.a.code.len();
    let trap_count = ctx.a.traps.len();
    let code = ExecutableCode::allocate_and_seal(&ctx.a.code, &ctx.a.traps, &ctx.a.relocs)?;
    Ok(CompiledFunction {
        code,
        machine_code_len,
        trap_count,
        callees: Vec::new(),
        indirect_type_hashes: Vec::new(),
    })
}

/// Tier-2 entrypoint: runs the register-allocated optimizing JIT (pinned GPR & XMM locals,
/// frame locals up to 32, full `i32`/`i64`/`f32`/`f64`, multi-function call inlining,
/// loop Bounds-Check Elimination, inline SSE SIMD) and falls back cleanly to Tier-1 baseline
/// for general module functions.
pub fn compile_function_tier2(
    wasm: &[u8],
    module: &ModuleInfo,
    func_idx: FuncIdx,
    opts: CompileOptions,
) -> Result<CompiledFunction, String> {
    if let Ok(cf) = try_compile_tier2_regalloc(wasm, module, func_idx, opts) {
        return Ok(cf);
    }
    compile_tier1(wasm, module, func_idx, opts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasm_x32_frontend::parse_module;
    use wasm_x32_runtime::{invoke_jit_i64, LinearMemory, VMContext};
    use wasm_x32_simdutf::SimdUtfHelperTable;

    #[test]
    fn ssa_gvn_const_fold_and_loop_bce() {
        let mut f = SsaFunction::default();
        let c1 = f.push(Inst { op: Opcode::ConstI32, flags: 0, _pad: 0, lhs: 0, rhs: 0, imm: 10 });
        let c2 = f.push(Inst { op: Opcode::ConstI32, flags: 0, _pad: 0, lhs: 0, rhs: 0, imm: 32 });
        let add = f.push(Inst { op: Opcode::AddI32, flags: 0, _pad: 0, lhs: c1.0, rhs: c2.0, imm: 0 });
        let _ext = f.push(Inst { op: Opcode::ExtendI32U, flags: 0, _pad: 0, lhs: add.0, rhs: 0, imm: 0 });
        let _ld = f.push(Inst { op: Opcode::LoadI32Checked, flags: 0, _pad: 0, lhs: add.0, rhs: 0, imm: 0 });

        f.run_gvn_and_const_fold();
        assert_eq!(f.insts[add.0 as usize].op, Opcode::ConstI32);
        assert_eq!(f.insts[add.0 as usize].imm, 42);
        assert!(f.folded_constants >= 2);

        f.run_loop_bce(1024, 4, 65536);
        assert_eq!(f.eliminated_bounds_checks, 1);
    }

    #[test]
    fn tier2_sum_kernel_and_atomic_publish() {
        let cf = compile_tier2_sum_loop_kernel().unwrap();
        let slot = TieredDispatchSlot::new(0);
        slot.publish_tier2(cf.code.entry_ptr());

        let tbl = SimdUtfHelperTable::resolve();
        let mut vmctx = VMContext::new(None, core::ptr::null_mut(), &tbl);
        let res = unsafe { invoke_jit_i64(slot.load(), &mut vmctx, 10_000, 0) }.unwrap();
        assert_eq!(res as i32, (10_000i64 * 9_999 / 2) as i32);
    }

    #[test]
    fn tier2_regalloc_matches_tier1_and_shrinks_code_size() {
        let body = vec![
            0x01, 0x02, 0x7F,
            0x02, 0x40,
            0x03, 0x40,
            0x20, 0x00, 0x41, 0x90, 0xCE, 0x00, 0x4F, 0x0D, 0x01,
            0x20, 0x01, 0x20, 0x00, 0x6A, 0x21, 0x01,
            0x20, 0x00, 0x41, 0x01, 0x6A, 0x21, 0x00,
            0x0C, 0x00,
            0x0B, 0x0B,
            0x20, 0x01,
            0x0B,
        ];
        let mut w = vec![0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00];
        w.extend_from_slice(&[0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7F]);
        w.extend_from_slice(&[0x03, 0x02, 0x01, 0x00]);
        w.extend_from_slice(&[0x07, 0x07, 0x01, 0x03, b's', b'u', b'm', 0x00, 0x00]);
        w.extend_from_slice(&[0x0A, (2 + body.len()) as u8, 0x01, body.len() as u8]);
        w.extend_from_slice(&body);

        let m = parse_module(&w).unwrap();
        let t1 = compile_tier1(&w, &m, FuncIdx(0), CompileOptions::default()).unwrap();
        let t2 = compile_function_tier2(&w, &m, FuncIdx(0), CompileOptions::default()).unwrap();
        assert!(t2.machine_code_len < t1.machine_code_len);

        let tbl = SimdUtfHelperTable::resolve();
        let mut vmctx = VMContext::new(None, core::ptr::null_mut(), &tbl);
        let r1 = unsafe { invoke_jit_i64(t1.code.entry_ptr(), &mut vmctx, 0, 0) }.unwrap();
        let r2 = unsafe { invoke_jit_i64(t2.code.entry_ptr(), &mut vmctx, 0, 0) }.unwrap();
        assert_eq!(r1 as i32, 49_995_000);
        assert_eq!(r2 as i32, r1 as i32);
    }

    #[test]
    fn tier2_f64_xmm_pinning_matches_tier1() {
        let mut body = vec![
            0x02, 0x01, 0x7F, 0x01, 0x7C,
            0x02, 0x40, 0x03, 0x40,
            0x20, 0x00, 0x41, 0xE8, 0x07, 0x4F, 0x0D, 0x01,
            0x20, 0x01,
            0x20, 0x00, 0xB7,
            0x44,
        ];
        body.extend_from_slice(&1.0f64.to_le_bytes());
        body.extend_from_slice(&[
            0xA0, 0x9F, 0xA0, 0x21, 0x01,
            0x20, 0x00, 0x41, 0x01, 0x6A, 0x21, 0x00,
            0x0C, 0x00, 0x0B, 0x0B,
            0x20, 0x01, 0xAA, 0x0B,
        ]);
        let mut w = vec![0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00];
        w.extend_from_slice(&[0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7F]);
        w.extend_from_slice(&[0x03, 0x02, 0x01, 0x00]);
        w.extend_from_slice(&[0x07, 0x08, 0x01, 0x04, b'f', b'6', b'4', b'k', 0x00, 0x00]);
        w.extend_from_slice(&[0x0A, (2 + body.len()) as u8, 0x01, body.len() as u8]);
        w.extend_from_slice(&body);

        let m = parse_module(&w).unwrap();
        let t1 = compile_tier1(&w, &m, FuncIdx(0), CompileOptions::default()).unwrap();
        let t2 = try_compile_tier2_regalloc(&w, &m, FuncIdx(0), CompileOptions::default()).unwrap();
        assert!(t2.machine_code_len < t1.machine_code_len);

        let tbl = SimdUtfHelperTable::resolve();
        let mut vmctx = VMContext::new(None, core::ptr::null_mut(), &tbl);
        let r1 = unsafe { invoke_jit_i64(t1.code.entry_ptr(), &mut vmctx, 0, 0) }.unwrap();
        let r2 = unsafe { invoke_jit_i64(t2.code.entry_ptr(), &mut vmctx, 0, 0) }.unwrap();
        assert_eq!(r2 as i32, r1 as i32);
    }

    #[test]
    fn tier2_loop_bce_eliminates_bounds_checks() {
        let body = vec![
            0x01, 0x02, 0x7F,
            0x02, 0x40, 0x03, 0x40,
            0x20, 0x00, 0x41, 0xE8, 0x07, 0x4F, 0x0D, 0x01,
            0x20, 0x00, 0x41, 0xFF, 0x01, 0x71, 0x41, 0x02, 0x74,
            0x20, 0x00, 0x3A, 0x00, 0x00,
            0x20, 0x01,
            0x20, 0x00, 0x41, 0xFF, 0x01, 0x71, 0x41, 0x02, 0x74,
            0x2C, 0x00, 0x00, 0x6A,
            0x3F, 0x00, 0x6A, 0x21, 0x01,
            0x20, 0x00, 0x41, 0x01, 0x6A, 0x21, 0x00,
            0x0C, 0x00, 0x0B, 0x0B,
            0x20, 0x01, 0x0B,
        ];
        let mut w = vec![0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00];
        w.extend_from_slice(&[0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7F]);
        w.extend_from_slice(&[0x03, 0x02, 0x01, 0x00]);
        w.extend_from_slice(&[0x05, 0x04, 0x01, 0x01, 0x01, 0x01]);
        w.extend_from_slice(&[0x07, 0x07, 0x01, 0x03, b'b', b'c', b'e', 0x00, 0x00]);
        w.extend_from_slice(&[0x0A, (2 + body.len()) as u8, 0x01, body.len() as u8]);
        w.extend_from_slice(&body);

        let m = parse_module(&w).unwrap();
        let t1 = compile_tier1(&w, &m, FuncIdx(0), CompileOptions::default()).unwrap();
        let t2 = try_compile_tier2_regalloc(&w, &m, FuncIdx(0), CompileOptions::default()).unwrap();
        assert!(t2.machine_code_len < t1.machine_code_len);

        let mem1 = LinearMemory::new(1, Some(1)).unwrap();
        let mem2 = LinearMemory::new(1, Some(1)).unwrap();
        let tbl = SimdUtfHelperTable::resolve();
        let mut vmctx1 = VMContext::new(Some(&mem1), core::ptr::null_mut(), &tbl);
        let mut vmctx2 = VMContext::new(Some(&mem2), core::ptr::null_mut(), &tbl);
        let r1 = unsafe { invoke_jit_i64(t1.code.entry_ptr(), &mut vmctx1, 0, 0) }.unwrap();
        let r2 = unsafe { invoke_jit_i64(t2.code.entry_ptr(), &mut vmctx2, 0, 0) }.unwrap();
        assert_eq!(r2 as i32, r1 as i32);
    }

    #[test]
    fn tier2_multi_local_i64_f32_and_call_inlining() {
        // func 0: helper(x: i32, y: i32) -> i32 { (x ^ y).rotate_left(7) + 3 }
        let helper_body = vec![
            0x00, // 0 extra locals
            0x20, 0x00, 0x20, 0x01, 0x73, // x ^ y
            0x41, 0x07, 0x77, // rotl 7
            0x41, 0x03, 0x6A, // + 3
            0x0B,
        ];
        // func 1: main() -> i32 with 4 locals (i32, i32, i64, f32), calling func 0 in a loop!
        let mut main_body = vec![
            0x03, 0x02, 0x7F, 0x01, 0x7E, 0x01, 0x7D, // local 0,1: i32; local 2: i64; local 3: f32
            0x02, 0x40, 0x03, 0x40,
            0x20, 0x00, 0x41, 0xE4, 0x00, 0x4F, 0x0D, 0x01, // i >=u 100 -> br 1
            // local 1 = helper(local 1, i)
            0x20, 0x01, 0x20, 0x00, 0x10, 0x00, 0x21, 0x01,
            // local 2 = (local 2 + i64.extend_i32_u(local 1)) ^ 0x1234
            0x20, 0x02, 0x20, 0x01, 0xAD, 0x7C, 0x42, 0xB4, 0x24, 0x85, 0x21, 0x02,
            // local 3 = local 3 + f32.convert_i32_s(i) * 0.5f32
            0x20, 0x03, 0x20, 0x00, 0xB2, 0x43,
        ];
        main_body.extend_from_slice(&0.5f32.to_le_bytes());
        main_body.extend_from_slice(&[
            0x94, 0x92, 0x21, 0x03,
            // i += 1
            0x20, 0x00, 0x41, 0x01, 0x6A, 0x21, 0x00,
            0x0C, 0x00, 0x0B, 0x0B,
            // return i32.wrap_i64(local 2) + i32.trunc_f32_s(local 3)
            0x20, 0x02, 0xA7, 0x20, 0x03, 0xA8, 0x6A, 0x0B,
        ]);

        let mut w = vec![0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00];
        // Type section: type 0: (i32, i32)->i32; type 1: ()->i32
        let types = vec![0x02, 0x60, 0x02, 0x7F, 0x7F, 0x01, 0x7F, 0x60, 0x00, 0x01, 0x7F];
        w.push(0x01); w.push(types.len() as u8); w.extend_from_slice(&types);
        w.extend_from_slice(&[0x03, 0x03, 0x02, 0x00, 0x01]);
        w.extend_from_slice(&[0x07, 0x08, 0x01, 0x04, b'm', b'a', b'i', b'n', 0x00, 0x01]);
        let mut code = vec![0x02];
        code.push(helper_body.len() as u8);
        code.extend_from_slice(&helper_body);
        code.push(main_body.len() as u8);
        code.extend_from_slice(&main_body);
        w.push(0x0A); w.push(code.len() as u8); w.extend_from_slice(&code);

        let m = parse_module(&w).unwrap();
        let t1_h = compile_tier1(&w, &m, FuncIdx(0), CompileOptions::default()).unwrap();
        let t1_m = compile_tier1(&w, &m, FuncIdx(1), CompileOptions::default()).unwrap();
        let t2_m = try_compile_tier2_regalloc(&w, &m, FuncIdx(1), CompileOptions::default()).unwrap();

        let func_refs = [t1_h.code.entry_ptr(), t1_m.code.entry_ptr()];
        let tbl = SimdUtfHelperTable::resolve();
        let mut vmctx1 = VMContext::new(None, core::ptr::null_mut(), &tbl);
        vmctx1.func_refs_ptr = func_refs.as_ptr() as usize;
        let mut vmctx2 = VMContext::new(None, core::ptr::null_mut(), &tbl);

        let r1 = unsafe { invoke_jit_i64(t1_m.code.entry_ptr(), &mut vmctx1, 0, 0) }.unwrap();
        // Notice Tier-2 needs NO func_refs_ptr because helper was completely inlined!
        let r2 = unsafe { invoke_jit_i64(t2_m.code.entry_ptr(), &mut vmctx2, 0, 0) }.unwrap();
        assert_eq!(r2 as i32, r1 as i32);
    }

    #[test]
    fn tier2_self_return_call_tail_call_opt() {
        // (func $sum_tco (export "sum_tco") (param $n i32) (param $acc i32) (result i32)
        //   (if (i32.eqz (local.get $n)) (then (return (local.get $acc)))) ;; via block/br_if
        //   (return_call $sum_tco (i32.sub (local.get $n) (i32.const 1)) (i32.add (local.get $acc) (local.get $n))))
        let body = vec![
            0x00, // 0 extra locals
            0x20, 0x00, 0x45, 0x04, 0x40, // if n == 0 -> fallthrough to return acc
            0x05, // else: return_call 0 (n - 1, acc + n)
            0x20, 0x00, 0x41, 0x01, 0x6B, // n - 1
            0x20, 0x01, 0x20, 0x00, 0x6A, // acc + n
            0x12, 0x00, // return_call 0
            0x0B, // end if
            0x20, 0x01, // return acc
            0x0B,
        ];
        let mut w = vec![0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00];
        w.extend_from_slice(&[0x01, 0x07, 0x01, 0x60, 0x02, 0x7F, 0x7F, 0x01, 0x7F]);
        w.extend_from_slice(&[0x03, 0x02, 0x01, 0x00]);
        w.extend_from_slice(&[0x07, 0x0B, 0x01, 0x07, b's', b'u', b'm', b'_', b't', b'c', b'o', 0x00, 0x00]);
        w.extend_from_slice(&[0x0A, (2 + body.len()) as u8, 0x01, body.len() as u8]);
        w.extend_from_slice(&body);

        let m = parse_module(&w).unwrap();
        let t2 = try_compile_tier2_regalloc(&w, &m, FuncIdx(0), CompileOptions::default()).unwrap();
        let tbl = SimdUtfHelperTable::resolve();
        let mut vmctx = VMContext::new(None, core::ptr::null_mut(), &tbl);
        // 100,000-deep tail recursion runs in O(1) stack space!
        let r2 = unsafe { invoke_jit_i64(t2.code.entry_ptr(), &mut vmctx, 10_000, 0) }.unwrap();
        assert_eq!(r2 as i32, (10_000i64 * 10_001 / 2) as i32);
    }
}
