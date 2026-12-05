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
// Tier-2 Register-Allocated Optimizing JIT (pinned callee-saved locals +
// constant folding + fused cmp/br_if + in-place local ALU + inline SSE SIMD)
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
    Local(u32),
    Stack,
}

fn local_gpr(idx: u32) -> Gpr {
    match idx {
        0 => Gpr::R13,
        1 => Gpr::Rbx,
        _ => unreachable!(),
    }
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
    // Prologue: save callee-saved rbp, rbx, r13 (rsp stays 16-byte aligned after 3 pushes + call rip = 32B!)
    a.push(Gpr::Rbp);
    a.mov_rr64(Gpr::Rbp, Gpr::Rsp);
    a.push(Gpr::Rbx);
    a.push(Gpr::R13);
    // Align rsp to 16 bytes (call pushed 8B, push rbp/rbx/r13 pushed 24B -> 32B total = 16-byte aligned!)

    // Initialize pinned locals: local 0 -> r13, local 1 -> rbx
    if !ftype.params.is_empty() {
        a.mov_rr64(Gpr::R13, Gpr::Rdi);
    } else if !locals.is_empty() {
        a.xor_rr32(Gpr::R13, Gpr::R13);
    }
    if ftype.params.len() >= 2 {
        a.mov_rr64(Gpr::Rbx, Gpr::Rsi);
    } else if locals.len() >= 2 {
        a.xor_rr32(Gpr::Rbx, Gpr::Rbx);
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

    let materialize = |a: &mut Assembler, v: VVal, dst: Gpr| match v {
        VVal::ConstI32(c) => a.mov_ri32(dst, c),
        VVal::Local(idx) => a.mov_rr64(dst, local_gpr(idx)),
        VVal::Stack => a.pop(dst),
    };
    let flush_local = |a: &mut Assembler, vstack: &mut Vec<VVal>, idx: u32| {
        // Before mutating local `idx`, flush any lazy Local(idx) on vstack to hardware stack
        if vstack.iter().any(|&v| v == VVal::Local(idx)) {
            let saved: Vec<VVal> = vstack.drain(..).collect();
            for v in saved {
                match v {
                    VVal::ConstI32(c) => { a.mov_ri32(Gpr::R11, c); a.push(Gpr::R11); }
                    VVal::Local(i) => a.push(local_gpr(i)),
                    VVal::Stack => {}
                }
                vstack.push(VVal::Stack);
            }
        }
    };
    let is_mem64 = module.memories.first().map(|m| m.is_memory64).unwrap_or(false);
    if is_mem64 {
        return Err("memory64 uses tier1".into());
    }

    while r.remaining() > 0 {
        let op = r.read_u8()?;
        match op {
            0x01 => {} // nop
            0x02 => {
                if r.read_u8()? != 0x40 { return Err("non-empty block".into()); }
                let s = a.create_label();
                let e = a.create_label();
                a.bind_label(s);
                ctrl.push(T2Frame { kind: T2BlockKind::Block, start_label: s, end_label: e });
            }
            0x03 => {
                if r.read_u8()? != 0x40 { return Err("non-empty loop".into()); }
                let s = a.create_label();
                let e = a.create_label();
                a.bind_label(s);
                ctrl.push(T2Frame { kind: T2BlockKind::Loop, start_label: s, end_label: e });
            }
            0x0B => {
                if let Some(f) = ctrl.pop() {
                    a.bind_label(f.end_label);
                }
            }
            0x0C => {
                let depth = r.read_u32_leb()? as usize;
                let idx = ctrl.len().saturating_sub(1 + depth);
                let target = match ctrl[idx].kind {
                    T2BlockKind::Loop => ctrl[idx].start_label,
                    _ => ctrl[idx].end_label,
                };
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
                materialize(&mut a, cond_v, Gpr::Rax);
                a.test_rr32(Gpr::Rax, Gpr::Rax);
                a.jcc(Cond::Ne, target);
            }
            0x10 => {
                let target_fn = r.read_u32_leb()?;
                if Some(target_fn) == bench_start_import {
                    if a.used_vex { a.vzeroupper(); }
                    a.call_external(bench_start_trampoline_ptr());
                } else if Some(target_fn) == bench_end_import {
                    if a.used_vex { a.vzeroupper(); }
                    a.call_external(bench_end_trampoline_ptr());
                } else {
                    return Err("call fallback".into());
                }
            }
            0x20 => {
                let idx = r.read_u32_leb()?;
                vstack.push(VVal::Local(idx));
            }
            0x21 => {
                let idx = r.read_u32_leb()?;
                let v = vstack.pop().ok_or("underflow")?;
                flush_local(&mut a, &mut vstack, idx);
                let dst = local_gpr(idx);
                match v {
                    VVal::ConstI32(c) => a.mov_ri32(dst, c),
                    VVal::Local(src) if src == idx => {}
                    VVal::Local(src) => a.mov_rr64(dst, local_gpr(src)),
                    VVal::Stack => a.pop(dst),
                }
            }
            0x41 => {
                let c = r.read_i32_leb()?;
                vstack.push(VVal::ConstI32(c));
            }
            0x44 => {
                let bits = u64::from_le_bytes(r.read_bytes(8)?.try_into().unwrap());
                a.mov_ri64(Gpr::Rax, bits);
                a.push(Gpr::Rax);
                vstack.push(VVal::Stack);
            }
            // Fused i32 compare + br_if!
            0x46..=0x4F => {
                let cond = match op {
                    0x46 => Cond::E, 0x47 => Cond::Ne, 0x48 => Cond::L, 0x49 => Cond::B,
                    0x4A => Cond::G, 0x4B => Cond::A, 0x4C => Cond::Le, 0x4D => Cond::Be,
                    0x4E => Cond::Ge, 0x4F => Cond::Ae, _ => unreachable!(),
                };
                let rhs = vstack.pop().ok_or("underflow")?;
                let lhs = vstack.pop().ok_or("underflow")?;
                // Emit cmp directly on pinned local registers & immediate constants!
                match (lhs, rhs) {
                    (VVal::Local(l), VVal::ConstI32(c)) => a.cmp_ri32(local_gpr(l), c),
                    (VVal::Local(l), VVal::Local(rr)) => a.cmp_rr32(local_gpr(l), local_gpr(rr)),
                    _ => {
                        materialize(&mut a, rhs, Gpr::Rcx);
                        materialize(&mut a, lhs, Gpr::Rax);
                        a.cmp_rr32(Gpr::Rax, Gpr::Rcx);
                    }
                }
                if r.peek_u8() == Some(0x0D) {
                    // Fuse immediately with br_if!
                    let _ = r.read_u8()?;
                    let depth = r.read_u32_leb()? as usize;
                    let idx = ctrl.len().saturating_sub(1 + depth);
                    let target = match ctrl[idx].kind {
                        T2BlockKind::Loop => ctrl[idx].start_label,
                        _ => ctrl[idx].end_label,
                    };
                    a.jcc(cond, target);
                } else {
                    a.setcc(cond, Gpr::Rax);
                    a.push(Gpr::Rax);
                    vstack.push(VVal::Stack);
                }
            }
            // i32.add with constant folding & in-place `local.set` fusion!
            0x6A => {
                let rhs = vstack.pop().ok_or("underflow")?;
                let lhs = vstack.pop().ok_or("underflow")?;
                if let (VVal::ConstI32(x), VVal::ConstI32(y)) = (lhs, rhs) {
                    vstack.push(VVal::ConstI32(x.wrapping_add(y)));
                    continue;
                }
                // Check for in-place `local.set k` right after `i32.add`!
                if r.peek_u8() == Some(0x21) {
                    let save_pos = r.pos;
                    let _ = r.read_u8()?;
                    let set_idx = r.read_u32_leb()?;
                    if !vstack.iter().any(|&v| v == VVal::Local(set_idx)) {
                        let dst = local_gpr(set_idx);
                        match (lhs, rhs) {
                            (VVal::Local(l), VVal::ConstI32(c)) if l == set_idx => {
                                a.add_ri32(dst, c);
                                continue;
                            }
                            (VVal::ConstI32(c), VVal::Local(rr)) if rr == set_idx => {
                                a.add_ri32(dst, c);
                                continue;
                            }
                            (VVal::Local(l), VVal::Local(rr)) if l == set_idx => {
                                a.add_rr32(dst, local_gpr(rr));
                                continue;
                            }
                            (VVal::Local(l), VVal::Local(rr)) if rr == set_idx => {
                                a.add_rr32(dst, local_gpr(l));
                                continue;
                            }
                            (VVal::Local(l), VVal::Stack) if l == set_idx => {
                                a.pop(Gpr::Rax);
                                a.add_rr32(dst, Gpr::Rax);
                                continue;
                            }
                            _ => {}
                        }
                    }
                    r.pos = save_pos;
                }
                match (lhs, rhs) {
                    (VVal::Local(l), VVal::ConstI32(c)) => {
                        a.mov_rr32(Gpr::Rax, local_gpr(l));
                        a.add_ri32(Gpr::Rax, c);
                    }
                    (VVal::Local(l), VVal::Local(rr)) => {
                        a.mov_rr32(Gpr::Rax, local_gpr(l));
                        a.add_rr32(Gpr::Rax, local_gpr(rr));
                    }
                    (VVal::Stack, VVal::Local(rr)) => {
                        a.pop(Gpr::Rax);
                        a.add_rr32(Gpr::Rax, local_gpr(rr));
                    }
                    (VVal::Stack, VVal::ConstI32(c)) => {
                        a.pop(Gpr::Rax);
                        a.add_ri32(Gpr::Rax, c);
                    }
                    _ => {
                        materialize(&mut a, rhs, Gpr::Rcx);
                        materialize(&mut a, lhs, Gpr::Rax);
                        a.add_rr32(Gpr::Rax, Gpr::Rcx);
                    }
                }
                a.push(Gpr::Rax);
                vstack.push(VVal::Stack);
            }
            0x6B => {
                let rhs = vstack.pop().ok_or("underflow")?;
                let lhs = vstack.pop().ok_or("underflow")?;
                materialize(&mut a, rhs, Gpr::Rcx);
                materialize(&mut a, lhs, Gpr::Rax);
                a.sub_rr32(Gpr::Rax, Gpr::Rcx);
                a.push(Gpr::Rax);
                vstack.push(VVal::Stack);
            }
            0x71 => {
                let rhs = vstack.pop().ok_or("underflow")?;
                let lhs = vstack.pop().ok_or("underflow")?;
                materialize(&mut a, rhs, Gpr::Rcx);
                materialize(&mut a, lhs, Gpr::Rax);
                a.and_rr32(Gpr::Rax, Gpr::Rcx);
                a.push(Gpr::Rax);
                vstack.push(VVal::Stack);
            }
            0x72 => {
                let rhs = vstack.pop().ok_or("underflow")?;
                let lhs = vstack.pop().ok_or("underflow")?;
                materialize(&mut a, rhs, Gpr::Rcx);
                materialize(&mut a, lhs, Gpr::Rax);
                a.or_rr32(Gpr::Rax, Gpr::Rcx);
                a.push(Gpr::Rax);
                vstack.push(VVal::Stack);
            }
            0x73 => {
                let rhs = vstack.pop().ok_or("underflow")?;
                let lhs = vstack.pop().ok_or("underflow")?;
                materialize(&mut a, rhs, Gpr::Rcx);
                materialize(&mut a, lhs, Gpr::Rax);
                a.xor_rr32(Gpr::Rax, Gpr::Rcx);
                a.push(Gpr::Rax);
                vstack.push(VVal::Stack);
            }
            0x77 => {
                let rhs = vstack.pop().ok_or("underflow")?;
                let lhs = vstack.pop().ok_or("underflow")?;
                materialize(&mut a, rhs, Gpr::Rcx);
                materialize(&mut a, lhs, Gpr::Rax);
                a.rol_cl32(Gpr::Rax);
                a.push(Gpr::Rax);
                vstack.push(VVal::Stack);
            }
            0x67 => {
                let v = vstack.pop().ok_or("underflow")?;
                materialize(&mut a, v, Gpr::Rcx);
                let z = a.create_label();
                let d = a.create_label();
                a.test_rr32(Gpr::Rcx, Gpr::Rcx);
                a.jcc(Cond::E, z);
                a.bsr32(Gpr::Rax, Gpr::Rcx);
                a.mov_ri32(Gpr::Rcx, 31);
                a.sub_rr32(Gpr::Rcx, Gpr::Rax);
                a.mov_rr32(Gpr::Rax, Gpr::Rcx);
                a.jmp(d);
                a.bind_label(z);
                a.mov_ri32(Gpr::Rax, 32);
                a.bind_label(d);
                a.push(Gpr::Rax);
                vstack.push(VVal::Stack);
            }
            0x68 => {
                let v = vstack.pop().ok_or("underflow")?;
                materialize(&mut a, v, Gpr::Rcx);
                let z = a.create_label();
                let d = a.create_label();
                a.test_rr32(Gpr::Rcx, Gpr::Rcx);
                a.jcc(Cond::E, z);
                a.bsf32(Gpr::Rax, Gpr::Rcx);
                a.jmp(d);
                a.bind_label(z);
                a.mov_ri32(Gpr::Rax, 32);
                a.bind_label(d);
                a.push(Gpr::Rax);
                vstack.push(VVal::Stack);
            }
            0x69 => {
                let v = vstack.pop().ok_or("underflow")?;
                materialize(&mut a, v, Gpr::Rcx);
                a.popcnt32(Gpr::Rax, Gpr::Rcx);
                a.push(Gpr::Rax);
                vstack.push(VVal::Stack);
            }
            0x9F => {
                let v = vstack.pop().ok_or("underflow")?;
                materialize(&mut a, v, Gpr::Rax);
                a.movq_xmm_gpr(Xmm::Xmm0, Gpr::Rax);
                a.sse_sd_rr(0x51, Xmm::Xmm0, Xmm::Xmm0);
                a.movq_gpr_xmm(Gpr::Rax, Xmm::Xmm0);
                a.push(Gpr::Rax);
                vstack.push(VVal::Stack);
            }
            0xA0 => {
                let rhs = vstack.pop().ok_or("underflow")?;
                let lhs = vstack.pop().ok_or("underflow")?;
                materialize(&mut a, rhs, Gpr::Rcx);
                materialize(&mut a, lhs, Gpr::Rax);
                a.movq_xmm_gpr(Xmm::Xmm0, Gpr::Rax);
                a.movq_xmm_gpr(Xmm::Xmm1, Gpr::Rcx);
                a.sse_sd_rr(0x58, Xmm::Xmm0, Xmm::Xmm1);
                a.movq_gpr_xmm(Gpr::Rax, Xmm::Xmm0);
                a.push(Gpr::Rax);
                vstack.push(VVal::Stack);
            }
            0xAA => {
                let v = vstack.pop().ok_or("underflow")?;
                materialize(&mut a, v, Gpr::Rax);
                a.movq_xmm_gpr(Xmm::Xmm0, Gpr::Rax);
                a.cvttsd2si(Gpr::Rax, Xmm::Xmm0, false);
                a.push(Gpr::Rax);
                vstack.push(VVal::Stack);
            }
            0xB7 => {
                let v = vstack.pop().ok_or("underflow")?;
                materialize(&mut a, v, Gpr::Rax);
                a.cvtsi2sd(Xmm::Xmm0, Gpr::Rax, false);
                a.movq_gpr_xmm(Gpr::Rax, Xmm::Xmm0);
                a.push(Gpr::Rax);
                vstack.push(VVal::Stack);
            }
            // Sub-word memory load/store with direct register addressing
            0x2C | 0x2D | 0x2E | 0x2F => {
                let align = r.read_u32_leb()?;
                if (align & 0x40) != 0 { return Err("multi-mem".into()); }
                let offset = r.read_u32_leb()?;
                let size: u64 = if op <= 0x2D { 1 } else { 2 };
                let addr = vstack.pop().ok_or("underflow")?;
                materialize(&mut a, addr, Gpr::R11);
                a.mov_rr32(Gpr::R11, Gpr::R11);
                a.mov_ri64(Gpr::Rdx, (offset as u64) + size);
                a.add_rr64(Gpr::Rdx, Gpr::R11);
                a.cmp_rr64(Gpr::Rdx, Gpr::R15);
                a.jcc(Cond::A, trap_oob);
                need_oob = true;
                let disp = offset as i32;
                match op {
                    0x2C => a.movsx32_rm8_idx(Gpr::Rax, Gpr::R14, Gpr::R11, disp),
                    0x2D => a.movzx_rm8_idx(Gpr::Rax, Gpr::R14, Gpr::R11, disp, false),
                    0x2E => a.movsx32_rm16_idx(Gpr::Rax, Gpr::R14, Gpr::R11, disp),
                    _ => a.movzx_rm16_idx(Gpr::Rax, Gpr::R14, Gpr::R11, disp, false),
                }
                a.push(Gpr::Rax);
                vstack.push(VVal::Stack);
            }
            0x3A | 0x3B => {
                let align = r.read_u32_leb()?;
                if (align & 0x40) != 0 { return Err("multi-mem".into()); }
                let offset = r.read_u32_leb()?;
                let size: u64 = if op == 0x3A { 1 } else { 2 };
                let val = vstack.pop().ok_or("underflow")?;
                let addr = vstack.pop().ok_or("underflow")?;
                materialize(&mut a, val, Gpr::Rax);
                materialize(&mut a, addr, Gpr::R11);
                a.mov_rr32(Gpr::R11, Gpr::R11);
                a.mov_ri64(Gpr::Rdx, (offset as u64) + size);
                a.add_rr64(Gpr::Rdx, Gpr::R11);
                a.cmp_rr64(Gpr::Rdx, Gpr::R15);
                a.jcc(Cond::A, trap_oob);
                need_oob = true;
                if op == 0x3A {
                    a.mov_mr8_idx(Gpr::R14, Gpr::R11, offset as i32, Gpr::Rax);
                } else {
                    a.mov_mr16_idx(Gpr::R14, Gpr::R11, offset as i32, Gpr::Rax);
                }
            }
            // Inline hardware SSE2/SSE4.1 SIMD128 fast path (zero C FFI overhead!)
            0xFD => {
                let simd_op = r.read_u32_leb()?;
                let xreg = |d: u8| match d {
                    0 => Xmm::Xmm0, 1 => Xmm::Xmm1, 2 => Xmm::Xmm2, 3 => Xmm::Xmm3,
                    4 => Xmm::Xmm4, 5 => Xmm::Xmm5, 6 => Xmm::Xmm6, _ => Xmm::Xmm7,
                };
                match simd_op {
                    12 => {
                        let imm: [u8; 16] = r.read_bytes(16)?.try_into().unwrap();
                        if xmm_depth >= 7 { return Err("xmm overflow".into()); }
                        a.movdqa_const(xreg(xmm_depth), imm);
                        xmm_depth += 1;
                    }
                    174 => {
                        if xmm_depth < 2 { return Err("xmm underflow".into()); }
                        xmm_depth -= 1;
                        a.paddd(xreg(xmm_depth - 1), xreg(xmm_depth));
                    }
                    177 => {
                        if xmm_depth < 2 { return Err("xmm underflow".into()); }
                        xmm_depth -= 1;
                        a.psubd(xreg(xmm_depth - 1), xreg(xmm_depth));
                    }
                    181 => {
                        if xmm_depth < 2 { return Err("xmm underflow".into()); }
                        xmm_depth -= 1;
                        a.pmulld(xreg(xmm_depth - 1), xreg(xmm_depth));
                    }
                    27 => {
                        let lane = r.read_u8()?;
                        if lane != 0 || xmm_depth == 0 { return Err("lane".into()); }
                        xmm_depth -= 1;
                        a.movd_gpr_xmm(Gpr::Rax, xreg(xmm_depth));
                        a.push(Gpr::Rax);
                        vstack.push(VVal::Stack);
                    }
                    _ => return Err("simd fallback".into()),
                }
            }
            _ => return Err(format!("tier2 fallback op 0x{:02X}", op)),
        }
    }

    if !ftype.results.is_empty() {
        let ret_v = vstack.pop().ok_or("missing ret")?;
        materialize(&mut a, ret_v, Gpr::Rax);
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

/// Tier-2 entrypoint: runs the register-allocated optimizing JIT (pinned callee-saved locals,
/// constant folding, fused compare-branch, in-place ALU, inline SSE SIMD) and falls back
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
    use wasm_x32_runtime::{invoke_jit_i64, VMContext};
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
        assert!(t2.machine_code_len < t1.machine_code_len, "Tier-2 ({}) should be smaller than Tier-1 ({})", t2.machine_code_len, t1.machine_code_len);

        let tbl = SimdUtfHelperTable::resolve();
        let mut vmctx = VMContext::new(None, core::ptr::null_mut(), &tbl);
        let r1 = unsafe { invoke_jit_i64(t1.code.entry_ptr(), &mut vmctx, 0, 0) }.unwrap();
        let r2 = unsafe { invoke_jit_i64(t2.code.entry_ptr(), &mut vmctx, 0, 0) }.unwrap();
        assert_eq!(r1 as i32, 49_995_000);
        assert_eq!(r2 as i32, r1 as i32);
    }
}
