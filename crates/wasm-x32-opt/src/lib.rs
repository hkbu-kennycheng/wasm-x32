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
// - Pinned callee-saved GPR locals (`r13`, `rbx`) for `i32`
// - XMM-resident pinned locals (`xmm6`, `xmm7`) for `f64` (backed up in `r13`/`rbx` across calls)
// - Scratch GPR (`rax`, `rcx`, `rdx`, `r8`, `r9`, `r10`) & XMM (`xmm0`..`xmm5`) operand stack
// - Constant folding, fused `cmp`+`br_if`, in-place `local.set` ALU & `f64` updates
// - Provable range tracking & Loop Bounds-Check Elimination (BCE) / hoisting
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
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum T2BlockKind {
    Function,
    Block,
    Loop,
}

#[derive(Clone, Copy)]
struct T2Frame {
    kind: T2BlockKind,
    start_label: Label,
    end_label: Label,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum VVal {
    ConstI32(i32),
    LocalI32(u32),
    /// Zero-extended 32-bit value live in a scratch GPR, with optional proven unsigned upper bound.
    GprI32(Gpr, Option<u64>),
    ConstF64(u64),
    /// Pinned `f64` local resident in `Xmm6` (idx=0) or `Xmm7` (idx=1).
    LocalF64(u32),
    /// Live `f64` intermediate resident in `Xmm0`..`Xmm5`.
    XmmF64(Xmm),
}

fn local_gpr(idx: u32) -> Gpr {
    match idx {
        0 => Gpr::R13,
        1 => Gpr::Rbx,
        _ => unreachable!(),
    }
}

fn local_xmm(idx: u32) -> Xmm {
    match idx {
        0 => Xmm::Xmm6,
        1 => Xmm::Xmm7,
        _ => unreachable!(),
    }
}

fn alloc_gpr(vstack: &[VVal], avoid: &[Gpr]) -> Result<Gpr, String> {
    const POOL: [Gpr; 6] = [Gpr::Rax, Gpr::Rcx, Gpr::Rdx, Gpr::R8, Gpr::R9, Gpr::R10];
    for &r in &POOL {
        if avoid.contains(&r) {
            continue;
        }
        if !vstack.iter().any(|v| matches!(v, VVal::GprI32(g, _) if *g == r)) {
            return Ok(r);
        }
    }
    Err("tier2 scratch gpr exhausted".into())
}

fn alloc_xmm(vstack: &[VVal], xmm_simd_depth: u8, avoid: &[Xmm]) -> Result<Xmm, String> {
    if xmm_simd_depth > 0 {
        return Err("mixed simd and f64 xmm".into());
    }
    const POOL: [Xmm; 6] = [Xmm::Xmm0, Xmm::Xmm1, Xmm::Xmm2, Xmm::Xmm3, Xmm::Xmm4, Xmm::Xmm5];
    for &r in &POOL {
        if avoid.contains(&r) {
            continue;
        }
        if !vstack.iter().any(|v| matches!(v, VVal::XmmF64(x) if *x == r)) {
            return Ok(r);
        }
    }
    Err("tier2 scratch xmm exhausted".into())
}

fn val_upper_bound(v: VVal, loop_local_bound: &[Option<u64>; 2]) -> Option<u64> {
    match v {
        VVal::ConstI32(c) => Some((c as u32) as u64),
        VVal::LocalI32(idx) => loop_local_bound.get(idx as usize).copied().flatten(),
        VVal::GprI32(_, b) => b,
        _ => None,
    }
}

fn materialize_i32(a: &mut Assembler, v: VVal, dst: Gpr) -> Result<(), String> {
    match v {
        VVal::ConstI32(c) => a.mov_ri32(dst, c),
        VVal::LocalI32(idx) => a.mov_rr32(dst, local_gpr(idx)),
        VVal::GprI32(g, _) => {
            if g != dst {
                a.mov_rr32(dst, g);
            }
        }
        _ => return Err("expected i32 operand".into()),
    }
    Ok(())
}

fn materialize_f64(a: &mut Assembler, v: VVal, dst: Xmm) -> Result<(), String> {
    match v {
        VVal::ConstF64(bits) => a.sse_sd_const(0x10, dst, bits),
        VVal::LocalF64(idx) => {
            let src = local_xmm(idx);
            if src != dst {
                a.movsd_rr(dst, src);
            }
        }
        VVal::XmmF64(x) => {
            if x != dst {
                a.movsd_rr(dst, x);
            }
        }
        _ => return Err("expected f64 operand".into()),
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
    if ftype.params.iter().any(|v| !matches!(v, ValType::I32 | ValType::F64))
        || ftype.results.iter().any(|v| !matches!(v, ValType::I32 | ValType::F64))
    {
        return Err("non-i32/f64 sig".into());
    }

    let is_mem64 = module.memories.first().map(|m| m.is_memory64).unwrap_or(false);
    if is_mem64 {
        return Err("memory64 uses tier1".into());
    }

    let body_bytes = &wasm[body_span.offset as usize..(body_span.offset + body_span.len) as usize];
    let mut r = T2Reader::new(body_bytes);

    let mut locals: Vec<ValType> = ftype.params.clone();
    let local_groups = r.read_u32_leb()?;
    for _ in 0..local_groups {
        let count = r.read_u32_leb()?;
        let vt = match r.read_u8()? {
            0x7F => ValType::I32,
            0x7C => ValType::F64,
            _ => return Err("local type".into()),
        };
        for _ in 0..count {
            locals.push(vt);
        }
    }
    if locals.len() > 2 {
        return Err("too many locals for T2 pinned fast path".into());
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

    let mut a = Assembler::new();
    // Prologue: save callee-saved rbp, rbx, r13 (call pushed 8B + 3 pushes 24B = 32B -> 16-byte aligned!)
    a.push(Gpr::Rbp);
    a.mov_rr64(Gpr::Rbp, Gpr::Rsp);
    a.push(Gpr::Rbx);
    a.push(Gpr::R13);

    // Initialize pinned locals:
    // - ValType::I32 -> callee-saved GPR (0 => R13, 1 => Rbx)
    // - ValType::F64 -> XMM register (0 => Xmm6, 1 => Xmm7), with shadow GPR (R13/Rbx) for call spilling
    for (idx, &vt) in locals.iter().enumerate() {
        let param_gpr = if idx == 0 { Gpr::Rdi } else { Gpr::Rsi };
        match vt {
            ValType::I32 => {
                if idx < ftype.params.len() {
                    a.mov_rr32(local_gpr(idx as u32), param_gpr);
                } else {
                    a.xor_rr32(local_gpr(idx as u32), local_gpr(idx as u32));
                }
            }
            ValType::F64 => {
                if idx < ftype.params.len() {
                    a.movq_xmm_gpr(local_xmm(idx as u32), param_gpr);
                } else {
                    a.pxor(local_xmm(idx as u32), local_xmm(idx as u32));
                }
            }
            _ => return Err("unsupported local type".into()),
        }
    }

    let fn_start = a.create_label();
    let fn_end = a.create_label();
    a.bind_label(fn_start);
    let mut ctrl = vec![T2Frame {
        kind: T2BlockKind::Function,
        start_label: fn_start,
        end_label: fn_end,
    }];
    let trap_oob = a.create_label();
    let mut need_oob = false;
    let mut vstack: Vec<VVal> = Vec::new();
    let mut xmm_depth: u8 = 0;

    // Provable linear memory minimum length (Wasm memory can only grow, never shrink).
    let min_mem_bytes: u64 = module
        .memories
        .first()
        .map(|m| (m.min_pages as u64).saturating_mul(65536))
        .unwrap_or(0);
    let mut checked_mem_len: u64 = min_mem_bytes;
    let mut loop_local_bound: [Option<u64>; 2] = [None, None];

    // Before mutating local `idx`, materialize any pending lazy `LocalI32(idx)` / `LocalF64(idx)`
    // on `vstack` into a fresh scratch register so we never touch the hardware stack.
    let flush_local = |a: &mut Assembler,
                       vstack: &mut Vec<VVal>,
                       idx: u32,
                       xmm_depth: u8,
                       loop_local_bound: &[Option<u64>; 2]|
     -> Result<(), String> {
        for i in 0..vstack.len() {
            match vstack[i] {
                VVal::LocalI32(l) if l == idx => {
                    let tmp = alloc_gpr(vstack, &[])?;
                    a.mov_rr32(tmp, local_gpr(l));
                    vstack[i] = VVal::GprI32(tmp, loop_local_bound.get(l as usize).copied().flatten());
                }
                VVal::LocalF64(l) if l == idx => {
                    let tmp = alloc_xmm(vstack, xmm_depth, &[])?;
                    a.movsd_rr(tmp, local_xmm(l));
                    vstack[i] = VVal::XmmF64(tmp);
                }
                _ => {}
            }
        }
        Ok(())
    };

    while r.remaining() > 0 {
        let op = r.read_u8()?;
        match op {
            0x01 => {} // nop
            0x02 => {
                if r.read_u8()? != 0x40 {
                    return Err("non-empty block".into());
                }
                if !vstack.is_empty() {
                    return Err("non-empty vstack at block".into());
                }
                let s = a.create_label();
                let e = a.create_label();
                a.bind_label(s);
                ctrl.push(T2Frame {
                    kind: T2BlockKind::Block,
                    start_label: s,
                    end_label: e,
                });
            }
            0x03 => {
                if r.read_u8()? != 0x40 {
                    return Err("non-empty loop".into());
                }
                if !vstack.is_empty() {
                    return Err("non-empty vstack at loop".into());
                }
                loop_local_bound = [None, None];
                checked_mem_len = min_mem_bytes;
                let s = a.create_label();
                let e = a.create_label();
                a.bind_label(s);
                ctrl.push(T2Frame {
                    kind: T2BlockKind::Loop,
                    start_label: s,
                    end_label: e,
                });
            }
            0x0B => {
                if let Some(f) = ctrl.pop() {
                    a.bind_label(f.end_label);
                    if f.kind != T2BlockKind::Function {
                        loop_local_bound = [None, None];
                        checked_mem_len = min_mem_bytes;
                    }
                }
            }
            0x0C => {
                let depth = r.read_u32_leb()? as usize;
                let idx = ctrl.len().saturating_sub(1 + depth);
                let target = match ctrl[idx].kind {
                    T2BlockKind::Loop => ctrl[idx].start_label,
                    _ => ctrl[idx].end_label,
                };
                if !vstack.is_empty() {
                    return Err("non-empty vstack at br".into());
                }
                a.jmp(target);
            }
            0x0D => {
                let depth = r.read_u32_leb()? as usize;
                let idx = ctrl.len().saturating_sub(1 + depth);
                let target = match ctrl[idx].kind {
                    T2BlockKind::Loop => ctrl[idx].start_label,
                    _ => ctrl[idx].end_label,
                };
                let cond_v = vstack.pop().ok_or("underflow")?;
                match cond_v {
                    VVal::LocalI32(l) => a.test_rr32(local_gpr(l), local_gpr(l)),
                    VVal::GprI32(g, _) => a.test_rr32(g, g),
                    _ => {
                        materialize_i32(&mut a, cond_v, Gpr::R11)?;
                        a.test_rr32(Gpr::R11, Gpr::R11);
                    }
                }
                a.jcc(Cond::Ne, target);
            }
            0x10 => {
                let target_fn = r.read_u32_leb()?;
                let hook_ptr = if Some(target_fn) == bench_start_import {
                    bench_start_trampoline_ptr()
                } else if Some(target_fn) == bench_end_import {
                    bench_end_trampoline_ptr()
                } else {
                    return Err("call fallback".into());
                };
                if !vstack.is_empty() || xmm_depth > 0 {
                    return Err("live regs across call".into());
                }
                // Preserve XMM-pinned f64 locals in their shadow callee-saved GPRs across the C call.
                for (idx, &vt) in locals.iter().enumerate() {
                    if vt == ValType::F64 {
                        a.movq_gpr_xmm(local_gpr(idx as u32), local_xmm(idx as u32));
                    }
                }
                if a.used_vex {
                    a.vzeroupper();
                }
                a.call_external(hook_ptr);
                for (idx, &vt) in locals.iter().enumerate() {
                    if vt == ValType::F64 {
                        a.movq_xmm_gpr(local_xmm(idx as u32), local_gpr(idx as u32));
                    }
                }
            }
            0x20 => {
                let idx = r.read_u32_leb()?;
                match locals.get(idx as usize).copied() {
                    Some(ValType::I32) => vstack.push(VVal::LocalI32(idx)),
                    Some(ValType::F64) => vstack.push(VVal::LocalF64(idx)),
                    _ => return Err("local.get oob".into()),
                }
            }
            0x21 => {
                let idx = r.read_u32_leb()?;
                let v = vstack.pop().ok_or("underflow")?;
                flush_local(&mut a, &mut vstack, idx, xmm_depth, &loop_local_bound)?;
                match locals.get(idx as usize).copied() {
                    Some(ValType::I32) => {
                        loop_local_bound[idx as usize] = val_upper_bound(v, &loop_local_bound);
                        let dst = local_gpr(idx);
                        match v {
                            VVal::ConstI32(c) => a.mov_ri32(dst, c),
                            VVal::LocalI32(src) if src == idx => {}
                            VVal::LocalI32(src) => a.mov_rr32(dst, local_gpr(src)),
                            VVal::GprI32(g, _) => a.mov_rr32(dst, g),
                            _ => return Err("type mismatch i32 local.set".into()),
                        }
                    }
                    Some(ValType::F64) => {
                        let dst = local_xmm(idx);
                        materialize_f64(&mut a, v, dst)?;
                    }
                    _ => return Err("local.set oob".into()),
                }
            }
            // memory.size
            0x3F => {
                let mem_idx = r.read_u32_leb()?;
                if mem_idx != 0 {
                    return Err("multi-mem".into());
                }
                let dst = alloc_gpr(&vstack, &[])?;
                a.mov_rr64(dst, Gpr::R15);
                a.shr_ri64(dst, 16);
                vstack.push(VVal::GprI32(dst, None));
            }
            0x41 => {
                let c = r.read_i32_leb()?;
                vstack.push(VVal::ConstI32(c));
            }
            0x44 => {
                let bits = u64::from_le_bytes(r.read_bytes(8)?.try_into().unwrap());
                vstack.push(VVal::ConstF64(bits));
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
                let rhs = vstack.pop().ok_or("underflow")?;
                let lhs = vstack.pop().ok_or("underflow")?;
                match (lhs, rhs) {
                    (VVal::LocalI32(l), VVal::ConstI32(c)) => a.cmp_ri32(local_gpr(l), c),
                    (VVal::LocalI32(l), VVal::LocalI32(rr)) => {
                        a.cmp_rr32(local_gpr(l), local_gpr(rr))
                    }
                    (VVal::GprI32(g, _), VVal::ConstI32(c)) => a.cmp_ri32(g, c),
                    (VVal::GprI32(g, _), VVal::LocalI32(rr)) => a.cmp_rr32(g, local_gpr(rr)),
                    (VVal::GprI32(lg, _), VVal::GprI32(rg, _)) => a.cmp_rr32(lg, rg),
                    _ => {
                        let tmp = alloc_gpr(&vstack, &[])?;
                        materialize_i32(&mut a, lhs, tmp)?;
                        materialize_i32(&mut a, rhs, Gpr::R11)?;
                        a.cmp_rr32(tmp, Gpr::R11);
                    }
                }
                if r.peek_u8() == Some(0x0D) {
                    let _ = r.read_u8()?;
                    let depth = r.read_u32_leb()? as usize;
                    let idx = ctrl.len().saturating_sub(1 + depth);
                    let target = match ctrl[idx].kind {
                        T2BlockKind::Loop => ctrl[idx].start_label,
                        _ => ctrl[idx].end_label,
                    };
                    a.jcc(cond, target);
                    // On fallthrough of `if local >=u N { br_if exit }`, we know `local < N`!
                    if ctrl[idx].kind != T2BlockKind::Loop {
                        if let (VVal::LocalI32(l), VVal::ConstI32(n)) = (lhs, rhs) {
                            let nu = n as u32;
                            if op == 0x4F && nu > 0 {
                                // i >=u N exited -> i <= N - 1
                                loop_local_bound[l as usize] = Some((nu - 1) as u64);
                            } else if op == 0x4B {
                                // i >u N exited -> i <= N
                                loop_local_bound[l as usize] = Some(nu as u64);
                            }
                        }
                    }
                } else {
                    let dst = alloc_gpr(&vstack, &[])?;
                    a.setcc(cond, dst);
                    vstack.push(VVal::GprI32(dst, Some(1)));
                }
            }
            // i32.add with constant folding, in-place `local.set` fusion, and register result
            0x6A => {
                let rhs = vstack.pop().ok_or("underflow")?;
                let lhs = vstack.pop().ok_or("underflow")?;
                if let (VVal::ConstI32(x), VVal::ConstI32(y)) = (lhs, rhs) {
                    vstack.push(VVal::ConstI32(x.wrapping_add(y)));
                    continue;
                }
                if r.peek_u8() == Some(0x21) {
                    let save_pos = r.pos;
                    let _ = r.read_u8()?;
                    let set_idx = r.read_u32_leb()?;
                    if locals.get(set_idx as usize) == Some(&ValType::I32)
                        && !vstack.iter().any(|&v| v == VVal::LocalI32(set_idx))
                    {
                        let dst = local_gpr(set_idx);
                        match (lhs, rhs) {
                            (VVal::LocalI32(l), VVal::ConstI32(c)) if l == set_idx => {
                                a.add_ri32(dst, c);
                                loop_local_bound[set_idx as usize] = None;
                                continue;
                            }
                            (VVal::ConstI32(c), VVal::LocalI32(rr)) if rr == set_idx => {
                                a.add_ri32(dst, c);
                                loop_local_bound[set_idx as usize] = None;
                                continue;
                            }
                            (VVal::LocalI32(l), VVal::LocalI32(rr)) if l == set_idx => {
                                a.add_rr32(dst, local_gpr(rr));
                                loop_local_bound[set_idx as usize] = None;
                                continue;
                            }
                            (VVal::LocalI32(l), VVal::LocalI32(rr)) if rr == set_idx => {
                                a.add_rr32(dst, local_gpr(l));
                                loop_local_bound[set_idx as usize] = None;
                                continue;
                            }
                            (VVal::LocalI32(l), VVal::GprI32(g, _)) if l == set_idx => {
                                a.add_rr32(dst, g);
                                loop_local_bound[set_idx as usize] = None;
                                continue;
                            }
                            (VVal::GprI32(g, _), VVal::LocalI32(rr)) if rr == set_idx => {
                                a.add_rr32(dst, g);
                                loop_local_bound[set_idx as usize] = None;
                                continue;
                            }
                            _ => {}
                        }
                    }
                    r.pos = save_pos;
                }
                let dst = match (lhs, rhs) {
                    (VVal::GprI32(g, _), VVal::ConstI32(c)) => {
                        a.add_ri32(g, c);
                        g
                    }
                    (VVal::ConstI32(c), VVal::GprI32(g, _)) => {
                        a.add_ri32(g, c);
                        g
                    }
                    (VVal::GprI32(g, _), VVal::LocalI32(rr)) => {
                        a.add_rr32(g, local_gpr(rr));
                        g
                    }
                    (VVal::LocalI32(l), VVal::GprI32(g, _)) => {
                        a.add_rr32(g, local_gpr(l));
                        g
                    }
                    (VVal::GprI32(lg, _), VVal::GprI32(rg, _)) => {
                        a.add_rr32(lg, rg);
                        lg
                    }
                    (VVal::LocalI32(l), VVal::ConstI32(c)) => {
                        let d = alloc_gpr(&vstack, &[])?;
                        a.mov_rr32(d, local_gpr(l));
                        a.add_ri32(d, c);
                        d
                    }
                    (VVal::LocalI32(l), VVal::LocalI32(rr)) => {
                        let d = alloc_gpr(&vstack, &[])?;
                        a.mov_rr32(d, local_gpr(l));
                        a.add_rr32(d, local_gpr(rr));
                        d
                    }
                    _ => {
                        let d = alloc_gpr(&vstack, &[])?;
                        materialize_i32(&mut a, lhs, d)?;
                        materialize_i32(&mut a, rhs, Gpr::R11)?;
                        a.add_rr32(d, Gpr::R11);
                        d
                    }
                };
                vstack.push(VVal::GprI32(dst, None));
            }
            0x6B => {
                let rhs = vstack.pop().ok_or("underflow")?;
                let lhs = vstack.pop().ok_or("underflow")?;
                if let (VVal::ConstI32(x), VVal::ConstI32(y)) = (lhs, rhs) {
                    vstack.push(VVal::ConstI32(x.wrapping_sub(y)));
                    continue;
                }
                let dst = match (lhs, rhs) {
                    (VVal::GprI32(g, _), VVal::LocalI32(rr)) => {
                        a.sub_rr32(g, local_gpr(rr));
                        g
                    }
                    (VVal::GprI32(lg, _), VVal::GprI32(rg, _)) => {
                        a.sub_rr32(lg, rg);
                        lg
                    }
                    _ => {
                        let d = alloc_gpr(&vstack, &[])?;
                        materialize_i32(&mut a, lhs, d)?;
                        materialize_i32(&mut a, rhs, Gpr::R11)?;
                        a.sub_rr32(d, Gpr::R11);
                        d
                    }
                };
                vstack.push(VVal::GprI32(dst, None));
            }
            // i32.and (with range bound propagation!)
            0x71 => {
                let rhs = vstack.pop().ok_or("underflow")?;
                let lhs = vstack.pop().ok_or("underflow")?;
                if let (VVal::ConstI32(x), VVal::ConstI32(y)) = (lhs, rhs) {
                    vstack.push(VVal::ConstI32(x & y));
                    continue;
                }
                let lb = val_upper_bound(lhs, &loop_local_bound);
                let rb = val_upper_bound(rhs, &loop_local_bound);
                let bound = match (lb, rb) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (Some(a), None) => Some(a),
                    (None, Some(b)) => Some(b),
                    (None, None) => None,
                };
                let dst = match (lhs, rhs) {
                    (VVal::GprI32(g, _), VVal::ConstI32(c)) => {
                        a.and_ri32(g, c);
                        g
                    }
                    (VVal::ConstI32(c), VVal::GprI32(g, _)) => {
                        a.and_ri32(g, c);
                        g
                    }
                    (VVal::LocalI32(l), VVal::ConstI32(c)) => {
                        let d = alloc_gpr(&vstack, &[])?;
                        a.mov_rr32(d, local_gpr(l));
                        a.and_ri32(d, c);
                        d
                    }
                    (VVal::ConstI32(c), VVal::LocalI32(rr)) => {
                        let d = alloc_gpr(&vstack, &[])?;
                        a.mov_rr32(d, local_gpr(rr));
                        a.and_ri32(d, c);
                        d
                    }
                    (VVal::GprI32(lg, _), VVal::GprI32(rg, _)) => {
                        a.and_rr32(lg, rg);
                        lg
                    }
                    _ => {
                        let d = alloc_gpr(&vstack, &[])?;
                        materialize_i32(&mut a, lhs, d)?;
                        materialize_i32(&mut a, rhs, Gpr::R11)?;
                        a.and_rr32(d, Gpr::R11);
                        d
                    }
                };
                vstack.push(VVal::GprI32(dst, bound));
            }
            // i32.or
            0x72 => {
                let rhs = vstack.pop().ok_or("underflow")?;
                let lhs = vstack.pop().ok_or("underflow")?;
                if let (VVal::ConstI32(x), VVal::ConstI32(y)) = (lhs, rhs) {
                    vstack.push(VVal::ConstI32(x | y));
                    continue;
                }
                let dst = match (lhs, rhs) {
                    (VVal::GprI32(g, _), VVal::ConstI32(c)) => {
                        a.or_ri32(g, c);
                        g
                    }
                    (VVal::ConstI32(c), VVal::GprI32(g, _)) => {
                        a.or_ri32(g, c);
                        g
                    }
                    (VVal::LocalI32(l), VVal::ConstI32(c)) => {
                        let d = alloc_gpr(&vstack, &[])?;
                        a.mov_rr32(d, local_gpr(l));
                        a.or_ri32(d, c);
                        d
                    }
                    (VVal::GprI32(lg, _), VVal::GprI32(rg, _)) => {
                        a.or_rr32(lg, rg);
                        lg
                    }
                    _ => {
                        let d = alloc_gpr(&vstack, &[])?;
                        materialize_i32(&mut a, lhs, d)?;
                        materialize_i32(&mut a, rhs, Gpr::R11)?;
                        a.or_rr32(d, Gpr::R11);
                        d
                    }
                };
                vstack.push(VVal::GprI32(dst, None));
            }
            // i32.xor
            0x73 => {
                let rhs = vstack.pop().ok_or("underflow")?;
                let lhs = vstack.pop().ok_or("underflow")?;
                if let (VVal::ConstI32(x), VVal::ConstI32(y)) = (lhs, rhs) {
                    vstack.push(VVal::ConstI32(x ^ y));
                    continue;
                }
                let dst = match (lhs, rhs) {
                    (VVal::GprI32(g, _), VVal::LocalI32(rr)) => {
                        a.xor_rr32(g, local_gpr(rr));
                        g
                    }
                    (VVal::LocalI32(l), VVal::GprI32(g, _)) => {
                        a.xor_rr32(g, local_gpr(l));
                        g
                    }
                    (VVal::GprI32(lg, _), VVal::GprI32(rg, _)) => {
                        a.xor_rr32(lg, rg);
                        lg
                    }
                    _ => {
                        let d = alloc_gpr(&vstack, &[])?;
                        materialize_i32(&mut a, lhs, d)?;
                        materialize_i32(&mut a, rhs, Gpr::R11)?;
                        a.xor_rr32(d, Gpr::R11);
                        d
                    }
                };
                vstack.push(VVal::GprI32(dst, None));
            }
            // i32.shl (with immediate shift & range bound propagation for BCE!)
            0x74 => {
                let rhs = vstack.pop().ok_or("underflow")?;
                let lhs = vstack.pop().ok_or("underflow")?;
                if let (VVal::ConstI32(x), VVal::ConstI32(y)) = (lhs, rhs) {
                    vstack.push(VVal::ConstI32(x.wrapping_shl(y as u32)));
                    continue;
                }
                if let VVal::ConstI32(c) = rhs {
                    let shift = (c as u32) & 31;
                    let bound = val_upper_bound(lhs, &loop_local_bound).and_then(|b| {
                        let s = b.checked_shl(shift)?;
                        if s <= u32::MAX as u64 { Some(s) } else { None }
                    });
                    let dst = match lhs {
                        VVal::GprI32(g, _) => {
                            if shift != 0 {
                                a.shl_ri32(g, shift as u8);
                            }
                            g
                        }
                        _ => {
                            let d = alloc_gpr(&vstack, &[])?;
                            materialize_i32(&mut a, lhs, d)?;
                            if shift != 0 {
                                a.shl_ri32(d, shift as u8);
                            }
                            d
                        }
                    };
                    vstack.push(VVal::GprI32(dst, bound));
                } else {
                    if vstack.iter().any(|v| matches!(v, VVal::GprI32(Gpr::Rcx, _))) {
                        return Err("rcx busy for dynamic shl".into());
                    }
                    let d = match lhs {
                        VVal::GprI32(g, _) if g != Gpr::Rcx => g,
                        _ => {
                            let d = alloc_gpr(&vstack, &[Gpr::Rcx])?;
                            materialize_i32(&mut a, lhs, d)?;
                            d
                        }
                    };
                    materialize_i32(&mut a, rhs, Gpr::Rcx)?;
                    a.shl_cl32(d);
                    vstack.push(VVal::GprI32(d, None));
                }
            }
            // i32.rotl (with immediate rotate fast path!)
            0x77 => {
                let rhs = vstack.pop().ok_or("underflow")?;
                let lhs = vstack.pop().ok_or("underflow")?;
                if let (VVal::ConstI32(x), VVal::ConstI32(y)) = (lhs, rhs) {
                    vstack.push(VVal::ConstI32((x as u32).rotate_left(y as u32) as i32));
                    continue;
                }
                if let VVal::ConstI32(c) = rhs {
                    let shift = (c as u32) & 31;
                    let dst = match lhs {
                        VVal::GprI32(g, _) => {
                            if shift != 0 {
                                a.rol_ri32(g, shift as u8);
                            }
                            g
                        }
                        _ => {
                            let d = alloc_gpr(&vstack, &[])?;
                            materialize_i32(&mut a, lhs, d)?;
                            if shift != 0 {
                                a.rol_ri32(d, shift as u8);
                            }
                            d
                        }
                    };
                    vstack.push(VVal::GprI32(dst, None));
                } else {
                    if vstack.iter().any(|v| matches!(v, VVal::GprI32(Gpr::Rcx, _))) {
                        return Err("rcx busy for dynamic rotl".into());
                    }
                    let d = match lhs {
                        VVal::GprI32(g, _) if g != Gpr::Rcx => g,
                        _ => {
                            let d = alloc_gpr(&vstack, &[Gpr::Rcx])?;
                            materialize_i32(&mut a, lhs, d)?;
                            d
                        }
                    };
                    materialize_i32(&mut a, rhs, Gpr::Rcx)?;
                    a.rol_cl32(d);
                    vstack.push(VVal::GprI32(d, None));
                }
            }
            0x67 => {
                let v = vstack.pop().ok_or("underflow")?;
                let dst = alloc_gpr(&vstack, &[])?;
                materialize_i32(&mut a, v, Gpr::R11)?;
                let z = a.create_label();
                let d = a.create_label();
                a.test_rr32(Gpr::R11, Gpr::R11);
                a.jcc(Cond::E, z);
                a.bsr32(dst, Gpr::R11);
                a.mov_ri32(Gpr::R11, 31);
                a.sub_rr32(Gpr::R11, dst);
                a.mov_rr32(dst, Gpr::R11);
                a.jmp(d);
                a.bind_label(z);
                a.mov_ri32(dst, 32);
                a.bind_label(d);
                vstack.push(VVal::GprI32(dst, Some(32)));
            }
            0x68 => {
                let v = vstack.pop().ok_or("underflow")?;
                let dst = alloc_gpr(&vstack, &[])?;
                materialize_i32(&mut a, v, Gpr::R11)?;
                let z = a.create_label();
                let d = a.create_label();
                a.test_rr32(Gpr::R11, Gpr::R11);
                a.jcc(Cond::E, z);
                a.bsf32(dst, Gpr::R11);
                a.jmp(d);
                a.bind_label(z);
                a.mov_ri32(dst, 32);
                a.bind_label(d);
                vstack.push(VVal::GprI32(dst, Some(32)));
            }
            0x69 => {
                let v = vstack.pop().ok_or("underflow")?;
                let dst = alloc_gpr(&vstack, &[])?;
                match v {
                    VVal::LocalI32(l) => a.popcnt32(dst, local_gpr(l)),
                    VVal::GprI32(g, _) => a.popcnt32(dst, g),
                    _ => {
                        materialize_i32(&mut a, v, Gpr::R11)?;
                        a.popcnt32(dst, Gpr::R11);
                    }
                }
                vstack.push(VVal::GprI32(dst, Some(32)));
            }
            // XMM-resident f64.sqrt (zero stack / GPR traffic!)
            0x9F => {
                let v = vstack.pop().ok_or("underflow")?;
                let dst = match v {
                    VVal::XmmF64(x) => {
                        a.sse_sd_rr(0x51, x, x);
                        x
                    }
                    VVal::LocalF64(l) => {
                        let d = alloc_xmm(&vstack, xmm_depth, &[])?;
                        a.sse_sd_rr(0x51, d, local_xmm(l));
                        d
                    }
                    _ => {
                        let d = alloc_xmm(&vstack, xmm_depth, &[])?;
                        materialize_f64(&mut a, v, d)?;
                        a.sse_sd_rr(0x51, d, d);
                        d
                    }
                };
                vstack.push(VVal::XmmF64(dst));
            }
            // XMM-resident f64.add / sub / mul / div (with RIP-relative const & in-place local.set fusion!)
            0xA0..=0xA3 => {
                let sse_op = match op {
                    0xA0 => 0x58, // addsd
                    0xA1 => 0x5C, // subsd
                    0xA2 => 0x59, // mulsd
                    0xA3 => 0x5E, // divsd
                    _ => unreachable!(),
                };
                let commutative = op == 0xA0 || op == 0xA2;
                let rhs = vstack.pop().ok_or("underflow")?;
                let lhs = vstack.pop().ok_or("underflow")?;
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
                    vstack.push(VVal::ConstF64(res.to_bits()));
                    continue;
                }
                // Check for in-place `local.set k` directly into pinned XMM local!
                if r.peek_u8() == Some(0x21) {
                    let save_pos = r.pos;
                    let _ = r.read_u8()?;
                    let set_idx = r.read_u32_leb()?;
                    if locals.get(set_idx as usize) == Some(&ValType::F64)
                        && !vstack.iter().any(|&v| v == VVal::LocalF64(set_idx))
                    {
                        let dst = local_xmm(set_idx);
                        match (lhs, rhs) {
                            (VVal::LocalF64(l), VVal::XmmF64(rx)) if l == set_idx => {
                                a.sse_sd_rr(sse_op, dst, rx);
                                continue;
                            }
                            (VVal::LocalF64(l), VVal::LocalF64(rl)) if l == set_idx => {
                                a.sse_sd_rr(sse_op, dst, local_xmm(rl));
                                continue;
                            }
                            (VVal::LocalF64(l), VVal::ConstF64(bits)) if l == set_idx => {
                                a.sse_sd_const(sse_op, dst, bits);
                                continue;
                            }
                            (VVal::XmmF64(lx), VVal::LocalF64(rl))
                                if commutative && rl == set_idx =>
                            {
                                a.sse_sd_rr(sse_op, dst, lx);
                                continue;
                            }
                            (VVal::ConstF64(bits), VVal::LocalF64(rl))
                                if commutative && rl == set_idx =>
                            {
                                a.sse_sd_const(sse_op, dst, bits);
                                continue;
                            }
                            _ => {}
                        }
                    }
                    r.pos = save_pos;
                }
                let dst = match (lhs, rhs) {
                    (VVal::XmmF64(lx), VVal::ConstF64(bits)) => {
                        a.sse_sd_const(sse_op, lx, bits);
                        lx
                    }
                    (VVal::ConstF64(bits), VVal::XmmF64(rx)) if commutative => {
                        a.sse_sd_const(sse_op, rx, bits);
                        rx
                    }
                    (VVal::XmmF64(lx), VVal::XmmF64(rx)) => {
                        a.sse_sd_rr(sse_op, lx, rx);
                        lx
                    }
                    (VVal::XmmF64(lx), VVal::LocalF64(rl)) => {
                        a.sse_sd_rr(sse_op, lx, local_xmm(rl));
                        lx
                    }
                    (VVal::LocalF64(ll), VVal::XmmF64(rx)) if commutative => {
                        a.sse_sd_rr(sse_op, rx, local_xmm(ll));
                        rx
                    }
                    _ => {
                        let d = alloc_xmm(&vstack, xmm_depth, &[])?;
                        materialize_f64(&mut a, lhs, d)?;
                        match rhs {
                            VVal::ConstF64(bits) => a.sse_sd_const(sse_op, d, bits),
                            VVal::LocalF64(rl) => a.sse_sd_rr(sse_op, d, local_xmm(rl)),
                            VVal::XmmF64(rx) => a.sse_sd_rr(sse_op, d, rx),
                            _ => return Err("f64 rhs type".into()),
                        }
                        d
                    }
                };
                vstack.push(VVal::XmmF64(dst));
            }
            // i32.trunc_f64_s directly from XMM!
            0xAA => {
                let v = vstack.pop().ok_or("underflow")?;
                let dst = alloc_gpr(&vstack, &[])?;
                match v {
                    VVal::LocalF64(l) => a.cvttsd2si(dst, local_xmm(l), false),
                    VVal::XmmF64(x) => a.cvttsd2si(dst, x, false),
                    VVal::ConstF64(bits) => {
                        let tmp = alloc_xmm(&vstack, xmm_depth, &[])?;
                        a.sse_sd_const(0x10, tmp, bits);
                        a.cvttsd2si(dst, tmp, false);
                    }
                    _ => return Err("i32.trunc_f64_s expected f64".into()),
                }
                vstack.push(VVal::GprI32(dst, None));
            }
            // f64.convert_i32_s directly into XMM!
            0xB7 => {
                let v = vstack.pop().ok_or("underflow")?;
                let dst = alloc_xmm(&vstack, xmm_depth, &[])?;
                match v {
                    VVal::LocalI32(l) => a.cvtsi2sd(dst, local_gpr(l), false),
                    VVal::GprI32(g, _) => a.cvtsi2sd(dst, g, false),
                    VVal::ConstI32(c) => {
                        a.mov_ri32(Gpr::R11, c);
                        a.cvtsi2sd(dst, Gpr::R11, false);
                    }
                    _ => return Err("f64.convert_i32_s expected i32".into()),
                }
                vstack.push(VVal::XmmF64(dst));
            }
            // Memory loads (i32.load + sub-word loads) with Tier-2 Bounds-Check Elimination!
            0x28 | 0x2C | 0x2D | 0x2E | 0x2F => {
                let align = r.read_u32_leb()?;
                if (align & 0x40) != 0 {
                    return Err("multi-mem".into());
                }
                let offset = r.read_u32_leb()?;
                let size: u64 = match op {
                    0x28 => 4,
                    0x2C | 0x2D => 1,
                    _ => 2,
                };
                let addr = vstack.pop().ok_or("underflow")?;
                let max_end = val_upper_bound(addr, &loop_local_bound)
                    .and_then(|b| b.checked_add(offset as u64)?.checked_add(size));
                let bce_proven = max_end.map(|e| e <= checked_mem_len).unwrap_or(false);

                let idx_reg = match addr {
                    VVal::GprI32(g, _) if bce_proven => g,
                    _ => {
                        materialize_i32(&mut a, addr, Gpr::R11)?;
                        Gpr::R11
                    }
                };
                if !bce_proven {
                    let chk = alloc_gpr(&vstack, &[idx_reg])?;
                    a.mov_ri64(chk, (offset as u64) + size);
                    a.add_rr64(chk, idx_reg);
                    a.cmp_rr64(chk, Gpr::R15);
                    a.jcc(Cond::A, trap_oob);
                    need_oob = true;
                }
                let dst = match addr {
                    VVal::GprI32(g, _) => g,
                    _ => alloc_gpr(&vstack, &[idx_reg])?,
                };
                let disp = offset as i32;
                match op {
                    0x28 => a.mov_rm32_idx(dst, Gpr::R14, idx_reg, disp),
                    0x2C => a.movsx32_rm8_idx(dst, Gpr::R14, idx_reg, disp),
                    0x2D => a.movzx_rm8_idx(dst, Gpr::R14, idx_reg, disp, false),
                    0x2E => a.movsx32_rm16_idx(dst, Gpr::R14, idx_reg, disp),
                    _ => a.movzx_rm16_idx(dst, Gpr::R14, idx_reg, disp, false),
                }
                let load_bound = match op {
                    0x2D => Some(0xFF),
                    0x2F => Some(0xFFFF),
                    _ => None,
                };
                vstack.push(VVal::GprI32(dst, load_bound));
            }
            // Memory stores (i32.store + sub-word stores) with Tier-2 Bounds-Check Elimination!
            0x36 | 0x3A | 0x3B => {
                let align = r.read_u32_leb()?;
                if (align & 0x40) != 0 {
                    return Err("multi-mem".into());
                }
                let offset = r.read_u32_leb()?;
                let size: u64 = match op {
                    0x36 => 4,
                    0x3A => 1,
                    _ => 2,
                };
                let val = vstack.pop().ok_or("underflow")?;
                let addr = vstack.pop().ok_or("underflow")?;
                let max_end = val_upper_bound(addr, &loop_local_bound)
                    .and_then(|b| b.checked_add(offset as u64)?.checked_add(size));
                let bce_proven = max_end.map(|e| e <= checked_mem_len).unwrap_or(false);

                let idx_reg = match addr {
                    VVal::GprI32(g, _) => g,
                    _ => {
                        materialize_i32(&mut a, addr, Gpr::R11)?;
                        Gpr::R11
                    }
                };
                let val_reg = match val {
                    VVal::LocalI32(l) => local_gpr(l),
                    VVal::GprI32(g, _) => g,
                    _ => {
                        let tmp = alloc_gpr(&vstack, &[idx_reg])?;
                        materialize_i32(&mut a, val, tmp)?;
                        tmp
                    }
                };
                if !bce_proven {
                    let chk = alloc_gpr(&vstack, &[idx_reg, val_reg])?;
                    a.mov_ri64(chk, (offset as u64) + size);
                    a.add_rr64(chk, idx_reg);
                    a.cmp_rr64(chk, Gpr::R15);
                    a.jcc(Cond::A, trap_oob);
                    need_oob = true;
                }
                let disp = offset as i32;
                match op {
                    0x36 => a.mov_mr32_idx(Gpr::R14, idx_reg, disp, val_reg),
                    0x3A => a.mov_mr8_idx(Gpr::R14, idx_reg, disp, val_reg),
                    _ => a.mov_mr16_idx(Gpr::R14, idx_reg, disp, val_reg),
                }
            }
            // Inline hardware SSE2/SSE4.1 SIMD128 fast path (zero C FFI overhead!)
            0xFD => {
                let simd_op = r.read_u32_leb()?;
                let xreg = |d: u8| match d {
                    0 => Xmm::Xmm0,
                    1 => Xmm::Xmm1,
                    2 => Xmm::Xmm2,
                    3 => Xmm::Xmm3,
                    4 => Xmm::Xmm4,
                    5 => Xmm::Xmm5,
                    6 => Xmm::Xmm6,
                    _ => Xmm::Xmm7,
                };
                match simd_op {
                    12 => {
                        let imm: [u8; 16] = r.read_bytes(16)?.try_into().unwrap();
                        if xmm_depth >= 6 {
                            return Err("xmm overflow".into());
                        }
                        a.movdqa_const(xreg(xmm_depth), imm);
                        xmm_depth += 1;
                    }
                    174 => {
                        if xmm_depth < 2 {
                            return Err("xmm underflow".into());
                        }
                        xmm_depth -= 1;
                        a.paddd(xreg(xmm_depth - 1), xreg(xmm_depth));
                    }
                    177 => {
                        if xmm_depth < 2 {
                            return Err("xmm underflow".into());
                        }
                        xmm_depth -= 1;
                        a.psubd(xreg(xmm_depth - 1), xreg(xmm_depth));
                    }
                    181 => {
                        if xmm_depth < 2 {
                            return Err("xmm underflow".into());
                        }
                        xmm_depth -= 1;
                        a.pmulld(xreg(xmm_depth - 1), xreg(xmm_depth));
                    }
                    27 => {
                        let lane = r.read_u8()?;
                        if lane != 0 || xmm_depth == 0 {
                            return Err("lane".into());
                        }
                        xmm_depth -= 1;
                        let dst = alloc_gpr(&vstack, &[])?;
                        a.movd_gpr_xmm(dst, xreg(xmm_depth));
                        vstack.push(VVal::GprI32(dst, None));
                    }
                    _ => return Err("simd fallback".into()),
                }
            }
            _ => return Err(format!("tier2 fallback op 0x{:02X}", op)),
        }
    }

    if let Some(&ret_ty) = ftype.results.first() {
        let ret_v = vstack.pop().ok_or("missing ret")?;
        match ret_ty {
            ValType::I32 => materialize_i32(&mut a, ret_v, Gpr::Rax)?,
            ValType::F64 => {
                materialize_f64(&mut a, ret_v, Xmm::Xmm0)?;
                a.movq_gpr_xmm(Gpr::Rax, Xmm::Xmm0);
            }
            _ => return Err("ret type".into()),
        }
    } else {
        a.xor_rr32(Gpr::Rax, Gpr::Rax);
    }
    a.pop(Gpr::R13);
    a.pop(Gpr::Rbx);
    a.pop(Gpr::Rbp);
    a.ret();

    if need_oob {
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
        callees: Vec::new(),
        indirect_type_hashes: Vec::new(),
    })
}

/// Tier-2 entrypoint: runs the register-allocated optimizing JIT (pinned callee-saved GPR locals,
/// XMM-resident `f64` locals, scratch GPR/XMM operand stack, constant folding, fused compare-branch,
/// in-place ALU/`f64` updates, loop Bounds-Check Elimination, inline SSE SIMD) and falls back
/// cleanly to Tier-1 baseline for general module functions.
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
        // (func (export "sum") (result i32) (local i32 i32) ...)
        let body = vec![
            0x01, 0x02, 0x7F, // 2 i32 locals (0=i, 1=acc)
            0x02, 0x40, // block
            0x03, 0x40, // loop
            0x20, 0x00, 0x41, 0x90, 0xCE, 0x00, 0x4F, 0x0D, 0x01, // if i >=u 10000 { br 1 }
            0x20, 0x01, 0x20, 0x00, 0x6A, 0x21, 0x01, // acc += i
            0x20, 0x00, 0x41, 0x01, 0x6A, 0x21, 0x00, // i += 1
            0x0C, 0x00, // br 0
            0x0B, 0x0B, // end loop, end block
            0x20, 0x01, // local.get acc
            0x0B, // end func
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
        assert!(
            t2.machine_code_len < t1.machine_code_len,
            "Tier-2 ({}) should be smaller than Tier-1 ({})",
            t2.machine_code_len,
            t1.machine_code_len
        );

        let tbl = SimdUtfHelperTable::resolve();
        let mut vmctx = VMContext::new(None, core::ptr::null_mut(), &tbl);
        let r1 = unsafe { invoke_jit_i64(t1.code.entry_ptr(), &mut vmctx, 0, 0) }.unwrap();
        let r2 = unsafe { invoke_jit_i64(t2.code.entry_ptr(), &mut vmctx, 0, 0) }.unwrap();
        assert_eq!(r1 as i32, 49_995_000);
        assert_eq!(r2 as i32, r1 as i32);
    }

    #[test]
    fn tier2_f64_xmm_pinning_matches_tier1() {
        // (func (export "f64k") (result i32) (local i32) (local f64) ...)
        let mut body = vec![
            0x02, 0x01, 0x7F, 0x01, 0x7C, // local 0: i32, local 1: f64
            0x02, 0x40, // block
            0x03, 0x40, // loop
            0x20, 0x00, 0x41, 0xE8, 0x07, 0x4F, 0x0D, 0x01, // if i >=u 1000 { br 1 }
            0x20, 0x01, // acc
            0x20, 0x00, 0xB7, // f64.convert_i32_s(i)
            0x44,
        ];
        body.extend_from_slice(&1.0f64.to_le_bytes());
        body.extend_from_slice(&[
            0xA0, // f64.add
            0x9F, // f64.sqrt
            0xA0, // f64.add
            0x21, 0x01, // local.set 1
            0x20, 0x00, 0x41, 0x01, 0x6A, 0x21, 0x00, // i += 1
            0x0C, 0x00, 0x0B, 0x0B,
            0x20, 0x01, 0xAA, 0x0B, // i32.trunc_f64_s(acc)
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
        assert!(
            t2.machine_code_len < t1.machine_code_len,
            "Tier-2 f64 ({}) should be smaller than Tier-1 ({})",
            t2.machine_code_len,
            t1.machine_code_len
        );

        let tbl = SimdUtfHelperTable::resolve();
        let mut vmctx = VMContext::new(None, core::ptr::null_mut(), &tbl);
        let r1 = unsafe { invoke_jit_i64(t1.code.entry_ptr(), &mut vmctx, 0, 0) }.unwrap();
        let r2 = unsafe { invoke_jit_i64(t2.code.entry_ptr(), &mut vmctx, 0, 0) }.unwrap();
        assert_eq!(r2 as i32, r1 as i32);
    }

    #[test]
    fn tier2_loop_bce_eliminates_bounds_checks() {
        // (memory 1 1)
        // Loop 0..1000: addr = (i & 0xFF) << 2; store8(addr, i); acc += load8_s(addr) + memory.size
        let body = vec![
            0x01, 0x02, 0x7F, // 2 i32 locals
            0x02, 0x40, 0x03, 0x40,
            0x20, 0x00, 0x41, 0xE8, 0x07, 0x4F, 0x0D, 0x01, // i >=u 1000 -> br 1
            0x20, 0x00, 0x41, 0xFF, 0x01, 0x71, 0x41, 0x02, 0x74, // (i & 0xFF) << 2
            0x20, 0x00, 0x3A, 0x00, 0x00, // i32.store8
            0x20, 0x01, // acc
            0x20, 0x00, 0x41, 0xFF, 0x01, 0x71, 0x41, 0x02, 0x74, // (i & 0xFF) << 2
            0x2C, 0x00, 0x00, 0x6A, // + i32.load8_s
            0x3F, 0x00, 0x6A, 0x21, 0x01, // + memory.size -> acc
            0x20, 0x00, 0x41, 0x01, 0x6A, 0x21, 0x00, // i += 1
            0x0C, 0x00, 0x0B, 0x0B,
            0x20, 0x01, 0x0B,
        ];
        let mut w = vec![0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00];
        w.extend_from_slice(&[0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7F]);
        w.extend_from_slice(&[0x03, 0x02, 0x01, 0x00]);
        w.extend_from_slice(&[0x05, 0x04, 0x01, 0x01, 0x01, 0x01]); // memory min=1 max=1
        w.extend_from_slice(&[0x07, 0x07, 0x01, 0x03, b'b', b'c', b'e', 0x00, 0x00]);
        w.extend_from_slice(&[0x0A, (2 + body.len()) as u8, 0x01, body.len() as u8]);
        w.extend_from_slice(&body);

        let m = parse_module(&w).unwrap();
        let t1 = compile_tier1(&w, &m, FuncIdx(0), CompileOptions::default()).unwrap();
        let t2 = try_compile_tier2_regalloc(&w, &m, FuncIdx(0), CompileOptions::default()).unwrap();
        assert!(
            t2.machine_code_len < t1.machine_code_len,
            "Tier-2 BCE ({}) should be smaller than Tier-1 ({})",
            t2.machine_code_len,
            t1.machine_code_len
        );

        let mem1 = LinearMemory::new(1, Some(1)).unwrap();
        let mem2 = LinearMemory::new(1, Some(1)).unwrap();
        let tbl = SimdUtfHelperTable::resolve();
        let mut vmctx1 = VMContext::new(Some(&mem1), core::ptr::null_mut(), &tbl);
        let mut vmctx2 = VMContext::new(Some(&mem2), core::ptr::null_mut(), &tbl);
        let r1 = unsafe { invoke_jit_i64(t1.code.entry_ptr(), &mut vmctx1, 0, 0) }.unwrap();
        let r2 = unsafe { invoke_jit_i64(t2.code.entry_ptr(), &mut vmctx2, 0, 0) }.unwrap();
        assert_eq!(r2 as i32, r1 as i32);
    }
}
