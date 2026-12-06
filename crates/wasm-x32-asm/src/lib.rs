//! 0x67-free x86-64 machine code assembler for Linux x32 (ILP32) and LP64.
//!
//! All memory operands use 64-bit effective addressing (`[base + index*scale + disp]`),
//! never emitting the `0x67` address-size override prefix. Supports all 16 GPRs,
//! 16 XMM registers (SSE4.2/AVX), 16-byte-aligned RIP-relative constant pools,
//! `call rel32` direct relocations, and `TrapEntry` metadata recording.

/// Trap codes recorded per PC offset for signal-handler unwinding.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrapCode {
    Unreachable = 1,
    MemoryOob = 2,
    IntDivByZero = 3,
    IntOverflow = 4,
    StackOverflow = 5,
    IndirectCallNull = 6,
    IndirectCallTypeMismatch = 7,
    UncaughtException = 8,
}

impl TrapCode {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::Unreachable),
            2 => Some(Self::MemoryOob),
            3 => Some(Self::IntDivByZero),
            4 => Some(Self::IntOverflow),
            5 => Some(Self::StackOverflow),
            6 => Some(Self::IndirectCallNull),
            7 => Some(Self::IndirectCallTypeMismatch),
            8 => Some(Self::UncaughtException),
            _ => None,
        }
    }
}

/// Compact 8-byte trap table entry (sorted by `pc_offset` for O(log N) binary search).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrapEntry {
    pub pc_offset: u32,
    pub trap_code: u8,
    pub _pad: [u8; 3],
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gpr {
    Rax = 0,
    Rcx = 1,
    Rdx = 2,
    Rbx = 3,
    Rsp = 4,
    Rbp = 5,
    Rsi = 6,
    Rdi = 7,
    R8 = 8,
    R9 = 9,
    R10 = 10,
    R11 = 11,
    R12 = 12,
    R13 = 13,
    R14 = 14,
    R15 = 15,
}

impl Gpr {
    #[inline]
    pub const fn enc(self) -> u8 {
        (self as u8) & 7
    }
    #[inline]
    pub const fn hi(self) -> bool {
        (self as u8) >= 8
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Xmm {
    Xmm0 = 0,
    Xmm1 = 1,
    Xmm2 = 2,
    Xmm3 = 3,
    Xmm4 = 4,
    Xmm5 = 5,
    Xmm6 = 6,
    Xmm7 = 7,
    Xmm8 = 8,
    Xmm9 = 9,
    Xmm10 = 10,
    Xmm11 = 11,
    Xmm12 = 12,
    Xmm13 = 13,
    Xmm14 = 14,
    Xmm15 = 15,
}

impl Xmm {
    #[inline]
    pub const fn enc(self) -> u8 {
        (self as u8) & 7
    }
    #[inline]
    pub const fn hi(self) -> bool {
        (self as u8) >= 8
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cond {
    O = 0x0,
    No = 0x1,
    B = 0x2,   // unsigned <
    Ae = 0x3,  // unsigned >=
    E = 0x4,   // ==
    Ne = 0x5,  // !=
    Be = 0x6,  // unsigned <=
    A = 0x7,   // unsigned >
    S = 0x8,
    Ns = 0x9,
    L = 0xC,   // signed <
    Ge = 0xD,  // signed >=
    Le = 0xE,  // signed <=
    G = 0xF,   // signed >
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Label(pub u32);

#[derive(Debug, Clone, Copy)]
struct Fixup {
    patch_offset: usize,
    label: Label,
}

#[derive(Debug, Clone, Copy)]
pub struct Reloc {
    /// Offset of the 4-byte `rel32` immediate inside `code`.
    pub patch_offset: u32,
    /// Target absolute address (host symbol or intra-module function).
    pub target_addr: usize,
}

#[derive(Debug, Clone)]
struct ConstPoolEntry {
    bytes: [u8; 16],
    patch_offsets: Vec<usize>,
}

/// 0x67-free x86-64 code buffer with labels, RIP-relative constant pools,
/// `call rel32` relocations, and trap-table metadata.
pub struct Assembler {
    pub code: Vec<u8>,
    pub traps: Vec<TrapEntry>,
    pub relocs: Vec<Reloc>,
    labels: Vec<Option<usize>>,
    fixups: Vec<Fixup>,
    const_pool: Vec<ConstPoolEntry>,
    pub used_vex: bool,
}

impl Assembler {
    pub fn new() -> Self {
        Self {
            code: Vec::with_capacity(256),
            traps: Vec::new(),
            relocs: Vec::new(),
            labels: Vec::new(),
            fixups: Vec::new(),
            const_pool: Vec::new(),
            used_vex: false,
        }
    }

    #[inline]
    pub fn pos(&self) -> usize {
        self.code.len()
    }

    #[inline]
    pub fn emit_u8(&mut self, b: u8) {
        self.code.push(b);
    }

    #[inline]
    pub fn emit_i32(&mut self, v: i32) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn emit_u32(&mut self, v: u32) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn emit_u64(&mut self, v: u64) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    pub fn record_trap(&mut self, trap_code: TrapCode) {
        self.traps.push(TrapEntry {
            pc_offset: self.code.len() as u32,
            trap_code: trap_code as u8,
            _pad: [0; 3],
        });
    }

    pub fn create_label(&mut self) -> Label {
        let id = self.labels.len() as u32;
        self.labels.push(None);
        Label(id)
    }

    pub fn bind_label(&mut self, label: Label) {
        self.labels[label.0 as usize] = Some(self.code.len());
    }

    fn emit_rex(&mut self, w: bool, r: bool, x: bool, b: bool) {
        let rex = 0x40
            | ((w as u8) << 3)
            | ((r as u8) << 2)
            | ((x as u8) << 1)
            | (b as u8);
        if rex != 0x40 {
            self.emit_u8(rex);
        }
    }

    fn emit_modrm(&mut self, md: u8, reg: u8, rm: u8) {
        self.emit_u8(((md & 3) << 6) | ((reg & 7) << 3) | (rm & 7));
    }

    fn emit_sib(&mut self, scale: u8, index: u8, base: u8) {
        self.emit_u8(((scale & 3) << 6) | ((index & 7) << 3) | (base & 7));
    }

    /// Emit ModRM + optional SIB + disp for `[base + disp]` (always 64-bit addressing, NO 0x67).
    fn emit_mem_base_disp(&mut self, reg_field: u8, base: Gpr, disp: i32) {
        let need_sib = base.enc() == 4; // RSP / R12
        if disp == 0 && base.enc() != 5 {
            self.emit_modrm(0b00, reg_field, base.enc());
            if need_sib {
                self.emit_sib(0, 4, base.enc());
            }
        } else if (-128..=127).contains(&disp) {
            self.emit_modrm(0b01, reg_field, base.enc());
            if need_sib {
                self.emit_sib(0, 4, base.enc());
            }
            self.emit_u8(disp as i8 as u8);
        } else {
            self.emit_modrm(0b10, reg_field, base.enc());
            if need_sib {
                self.emit_sib(0, 4, base.enc());
            }
            self.emit_i32(disp);
        }
    }

    /// Emit ModRM + SIB + disp for `[base + index + disp]` (scale=1, 64-bit addressing, NO 0x67).
    fn emit_mem_base_index_disp(&mut self, reg_field: u8, base: Gpr, index: Gpr, disp: i32) {
        debug_assert_ne!(index, Gpr::Rsp, "RSP cannot be SIB index");
        if disp == 0 && base.enc() != 5 {
            self.emit_modrm(0b00, reg_field, 0b100);
            self.emit_sib(0, index.enc(), base.enc());
        } else if (-128..=127).contains(&disp) {
            self.emit_modrm(0b01, reg_field, 0b100);
            self.emit_sib(0, index.enc(), base.enc());
            self.emit_u8(disp as i8 as u8);
        } else {
            self.emit_modrm(0b10, reg_field, 0b100);
            self.emit_sib(0, index.enc(), base.enc());
            self.emit_i32(disp);
        }
    }

    // --- Basic GPR instructions ---

    pub fn push(&mut self, r: Gpr) {
        if r.hi() {
            self.emit_u8(0x41);
        }
        self.emit_u8(0x50 + r.enc());
    }

    pub fn pop(&mut self, r: Gpr) {
        if r.hi() {
            self.emit_u8(0x41);
        }
        self.emit_u8(0x58 + r.enc());
    }

    pub fn ret(&mut self) {
        self.emit_u8(0xC3);
    }

    pub fn nop(&mut self) {
        self.emit_u8(0x90);
    }

    pub fn ud2(&mut self, trap: TrapCode) {
        self.record_trap(trap);
        self.emit_u8(0x0F);
        self.emit_u8(0x0B);
    }

    pub fn vzeroupper(&mut self) {
        self.emit_u8(0xC5);
        self.emit_u8(0xF8);
        self.emit_u8(0x77);
    }

    pub fn mov_rr64(&mut self, dst: Gpr, src: Gpr) {
        self.emit_rex(true, src.hi(), false, dst.hi());
        self.emit_u8(0x89);
        self.emit_modrm(0b11, src.enc(), dst.enc());
    }

    /// 32-bit `mov dst32, src32` — automatically zero-extends into the 64-bit register!
    pub fn mov_rr32(&mut self, dst: Gpr, src: Gpr) {
        self.emit_rex(false, src.hi(), false, dst.hi());
        self.emit_u8(0x89);
        self.emit_modrm(0b11, src.enc(), dst.enc());
    }

    pub fn mov_ri32(&mut self, dst: Gpr, imm: i32) {
        if imm == 0 {
            self.xor_rr32(dst, dst);
            return;
        }
        self.emit_rex(false, false, false, dst.hi());
        self.emit_u8(0xB8 + dst.enc());
        self.emit_i32(imm);
    }

    pub fn mov_ri64(&mut self, dst: Gpr, imm: u64) {
        if imm <= u32::MAX as u64 {
            self.mov_ri32(dst, imm as i32);
            return;
        }
        self.emit_rex(true, false, false, dst.hi());
        self.emit_u8(0xB8 + dst.enc());
        self.emit_u64(imm);
    }

    pub fn xor_rr32(&mut self, dst: Gpr, src: Gpr) {
        self.emit_rex(false, src.hi(), false, dst.hi());
        self.emit_u8(0x31);
        self.emit_modrm(0b11, src.enc(), dst.enc());
    }

    pub fn xor_rr64(&mut self, dst: Gpr, src: Gpr) {
        self.emit_rex(true, src.hi(), false, dst.hi());
        self.emit_u8(0x31);
        self.emit_modrm(0b11, src.enc(), dst.enc());
    }

    pub fn add_rr32(&mut self, dst: Gpr, src: Gpr) {
        self.emit_rex(false, src.hi(), false, dst.hi());
        self.emit_u8(0x01);
        self.emit_modrm(0b11, src.enc(), dst.enc());
    }

    pub fn add_rr64(&mut self, dst: Gpr, src: Gpr) {
        self.emit_rex(true, src.hi(), false, dst.hi());
        self.emit_u8(0x01);
        self.emit_modrm(0b11, src.enc(), dst.enc());
    }

    pub fn sub_rr32(&mut self, dst: Gpr, src: Gpr) {
        self.emit_rex(false, src.hi(), false, dst.hi());
        self.emit_u8(0x29);
        self.emit_modrm(0b11, src.enc(), dst.enc());
    }

    pub fn sub_rr64(&mut self, dst: Gpr, src: Gpr) {
        self.emit_rex(true, src.hi(), false, dst.hi());
        self.emit_u8(0x29);
        self.emit_modrm(0b11, src.enc(), dst.enc());
    }

    pub fn and_rr32(&mut self, dst: Gpr, src: Gpr) {
        self.emit_rex(false, src.hi(), false, dst.hi());
        self.emit_u8(0x21);
        self.emit_modrm(0b11, src.enc(), dst.enc());
    }

    pub fn and_rr64(&mut self, dst: Gpr, src: Gpr) {
        self.emit_rex(true, src.hi(), false, dst.hi());
        self.emit_u8(0x21);
        self.emit_modrm(0b11, src.enc(), dst.enc());
    }

    pub fn or_rr32(&mut self, dst: Gpr, src: Gpr) {
        self.emit_rex(false, src.hi(), false, dst.hi());
        self.emit_u8(0x09);
        self.emit_modrm(0b11, src.enc(), dst.enc());
    }

    pub fn or_rr64(&mut self, dst: Gpr, src: Gpr) {
        self.emit_rex(true, src.hi(), false, dst.hi());
        self.emit_u8(0x09);
        self.emit_modrm(0b11, src.enc(), dst.enc());
    }

    pub fn imul_rr32(&mut self, dst: Gpr, src: Gpr) {
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xAF);
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    pub fn imul_rr64(&mut self, dst: Gpr, src: Gpr) {
        self.emit_rex(true, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xAF);
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    pub fn cdq(&mut self) {
        self.emit_u8(0x99);
    }

    pub fn cqo(&mut self) {
        self.emit_u8(0x48);
        self.emit_u8(0x99);
    }

    pub fn idiv32(&mut self, divisor: Gpr) {
        self.record_trap(TrapCode::IntDivByZero);
        self.emit_rex(false, false, false, divisor.hi());
        self.emit_u8(0xF7);
        self.emit_modrm(0b11, 7, divisor.enc());
    }

    pub fn div32(&mut self, divisor: Gpr) {
        self.record_trap(TrapCode::IntDivByZero);
        self.emit_rex(false, false, false, divisor.hi());
        self.emit_u8(0xF7);
        self.emit_modrm(0b11, 6, divisor.enc());
    }

    pub fn idiv64(&mut self, divisor: Gpr) {
        self.record_trap(TrapCode::IntDivByZero);
        self.emit_rex(true, false, false, divisor.hi());
        self.emit_u8(0xF7);
        self.emit_modrm(0b11, 7, divisor.enc());
    }

    pub fn shl_cl32(&mut self, dst: Gpr) {
        self.emit_rex(false, false, false, dst.hi());
        self.emit_u8(0xD3);
        self.emit_modrm(0b11, 4, dst.enc());
    }

    pub fn shr_cl32(&mut self, dst: Gpr) {
        self.emit_rex(false, false, false, dst.hi());
        self.emit_u8(0xD3);
        self.emit_modrm(0b11, 5, dst.enc());
    }

    pub fn sar_cl32(&mut self, dst: Gpr) {
        self.emit_rex(false, false, false, dst.hi());
        self.emit_u8(0xD3);
        self.emit_modrm(0b11, 7, dst.enc());
    }

    pub fn add_ri64(&mut self, dst: Gpr, imm: i32) {
        self.emit_rex(true, false, false, dst.hi());
        if (-128..=127).contains(&imm) {
            self.emit_u8(0x83);
            self.emit_modrm(0b11, 0, dst.enc());
            self.emit_u8(imm as i8 as u8);
        } else {
            self.emit_u8(0x81);
            self.emit_modrm(0b11, 0, dst.enc());
            self.emit_i32(imm);
        }
    }

    pub fn sub_ri64(&mut self, dst: Gpr, imm: i32) {
        self.emit_rex(true, false, false, dst.hi());
        if (-128..=127).contains(&imm) {
            self.emit_u8(0x83);
            self.emit_modrm(0b11, 5, dst.enc());
            self.emit_u8(imm as i8 as u8);
        } else {
            self.emit_u8(0x81);
            self.emit_modrm(0b11, 5, dst.enc());
            self.emit_i32(imm);
        }
    }

    pub fn add_ri32(&mut self, dst: Gpr, imm: i32) {
        self.emit_rex(false, false, false, dst.hi());
        if (-128..=127).contains(&imm) {
            self.emit_u8(0x83);
            self.emit_modrm(0b11, 0, dst.enc());
            self.emit_u8(imm as i8 as u8);
        } else {
            self.emit_u8(0x81);
            self.emit_modrm(0b11, 0, dst.enc());
            self.emit_i32(imm);
        }
    }

    pub fn and_ri32(&mut self, dst: Gpr, imm: i32) {
        self.emit_rex(false, false, false, dst.hi());
        if (-128..=127).contains(&imm) {
            self.emit_u8(0x83);
            self.emit_modrm(0b11, 4, dst.enc());
            self.emit_u8(imm as i8 as u8);
        } else {
            self.emit_u8(0x81);
            self.emit_modrm(0b11, 4, dst.enc());
            self.emit_i32(imm);
        }
    }

    pub fn or_ri32(&mut self, dst: Gpr, imm: i32) {
        self.emit_rex(false, false, false, dst.hi());
        if (-128..=127).contains(&imm) {
            self.emit_u8(0x83);
            self.emit_modrm(0b11, 1, dst.enc());
            self.emit_u8(imm as i8 as u8);
        } else {
            self.emit_u8(0x81);
            self.emit_modrm(0b11, 1, dst.enc());
            self.emit_i32(imm);
        }
    }

    pub fn shl_ri32(&mut self, dst: Gpr, imm: u8) {
        self.emit_rex(false, false, false, dst.hi());
        self.emit_u8(0xC1);
        self.emit_modrm(0b11, 4, dst.enc());
        self.emit_u8(imm & 31);
    }

    pub fn shr_ri64(&mut self, dst: Gpr, imm: u8) {
        self.emit_rex(true, false, false, dst.hi());
        self.emit_u8(0xC1);
        self.emit_modrm(0b11, 5, dst.enc());
        self.emit_u8(imm & 63);
    }

    pub fn rol_ri32(&mut self, dst: Gpr, imm: u8) {
        self.emit_rex(false, false, false, dst.hi());
        self.emit_u8(0xC1);
        self.emit_modrm(0b11, 0, dst.enc());
        self.emit_u8(imm & 31);
    }

    pub fn ror_ri32(&mut self, dst: Gpr, imm: u8) {
        self.emit_rex(false, false, false, dst.hi());
        self.emit_u8(0xC1);
        self.emit_modrm(0b11, 1, dst.enc());
        self.emit_u8(imm & 31);
    }

    pub fn shr_ri32(&mut self, dst: Gpr, imm: u8) {
        self.emit_rex(false, false, false, dst.hi());
        self.emit_u8(0xC1);
        self.emit_modrm(0b11, 5, dst.enc());
        self.emit_u8(imm & 31);
    }

    pub fn sar_ri32(&mut self, dst: Gpr, imm: u8) {
        self.emit_rex(false, false, false, dst.hi());
        self.emit_u8(0xC1);
        self.emit_modrm(0b11, 7, dst.enc());
        self.emit_u8(imm & 31);
    }

    pub fn shl_ri64(&mut self, dst: Gpr, imm: u8) {
        self.emit_rex(true, false, false, dst.hi());
        self.emit_u8(0xC1);
        self.emit_modrm(0b11, 4, dst.enc());
        self.emit_u8(imm & 63);
    }

    pub fn sar_ri64(&mut self, dst: Gpr, imm: u8) {
        self.emit_rex(true, false, false, dst.hi());
        self.emit_u8(0xC1);
        self.emit_modrm(0b11, 7, dst.enc());
        self.emit_u8(imm & 63);
    }

    pub fn rol_ri64(&mut self, dst: Gpr, imm: u8) {
        self.emit_rex(true, false, false, dst.hi());
        self.emit_u8(0xC1);
        self.emit_modrm(0b11, 0, dst.enc());
        self.emit_u8(imm & 63);
    }

    pub fn ror_ri64(&mut self, dst: Gpr, imm: u8) {
        self.emit_rex(true, false, false, dst.hi());
        self.emit_u8(0xC1);
        self.emit_modrm(0b11, 1, dst.enc());
        self.emit_u8(imm & 63);
    }

    pub fn cmp_ri64(&mut self, lhs: Gpr, imm: i32) {
        self.emit_rex(true, false, false, lhs.hi());
        if (-128..=127).contains(&imm) {
            self.emit_u8(0x83);
            self.emit_modrm(0b11, 7, lhs.enc());
            self.emit_u8(imm as i8 as u8);
        } else {
            self.emit_u8(0x81);
            self.emit_modrm(0b11, 7, lhs.enc());
            self.emit_i32(imm);
        }
    }

    pub fn test_rr64(&mut self, a: Gpr, b: Gpr) {
        self.emit_rex(true, b.hi(), false, a.hi());
        self.emit_u8(0x85);
        self.emit_modrm(0b11, b.enc(), a.enc());
    }

    pub fn cmp_rr32(&mut self, lhs: Gpr, rhs: Gpr) {
        self.emit_rex(false, rhs.hi(), false, lhs.hi());
        self.emit_u8(0x39);
        self.emit_modrm(0b11, rhs.enc(), lhs.enc());
    }

    pub fn cmp_rr64(&mut self, lhs: Gpr, rhs: Gpr) {
        self.emit_rex(true, rhs.hi(), false, lhs.hi());
        self.emit_u8(0x39);
        self.emit_modrm(0b11, rhs.enc(), lhs.enc());
    }

    pub fn cmp_ri32(&mut self, lhs: Gpr, imm: i32) {
        self.emit_rex(false, false, false, lhs.hi());
        if (-128..=127).contains(&imm) {
            self.emit_u8(0x83);
            self.emit_modrm(0b11, 7, lhs.enc());
            self.emit_u8(imm as i8 as u8);
        } else {
            self.emit_u8(0x81);
            self.emit_modrm(0b11, 7, lhs.enc());
            self.emit_i32(imm);
        }
    }

    pub fn test_rr32(&mut self, a: Gpr, b: Gpr) {
        self.emit_rex(false, b.hi(), false, a.hi());
        self.emit_u8(0x85);
        self.emit_modrm(0b11, b.enc(), a.enc());
    }

    pub fn setcc(&mut self, cond: Cond, dst: Gpr) {
        // Always emit REX when targeting sil/dil/bpl/spl or r8b..r15b
        if dst.hi() || matches!(dst, Gpr::Rsp | Gpr::Rbp | Gpr::Rsi | Gpr::Rdi) {
            self.emit_u8(0x40 | (dst.hi() as u8));
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x90 | (cond as u8));
        self.emit_modrm(0b11, 0, dst.enc());
        // Zero-extend byte to 32-bit (movzx dst32, dst8)
        if dst.hi() || matches!(dst, Gpr::Rsp | Gpr::Rbp | Gpr::Rsi | Gpr::Rdi) {
            self.emit_u8(0x40 | ((dst.hi() as u8) << 2) | (dst.hi() as u8));
        }
        self.emit_u8(0x0F);
        self.emit_u8(0xB6);
        self.emit_modrm(0b11, dst.enc(), dst.enc());
    }

    // --- 64-bit addressing memory operations (NEVER emit 0x67) ---

    pub fn mov_rm64(&mut self, dst: Gpr, base: Gpr, disp: i32) {
        self.emit_rex(true, dst.hi(), false, base.hi());
        self.emit_u8(0x8B);
        self.emit_mem_base_disp(dst.enc(), base, disp);
    }

    pub fn mov_mr64(&mut self, base: Gpr, disp: i32, src: Gpr) {
        self.emit_rex(true, src.hi(), false, base.hi());
        self.emit_u8(0x89);
        self.emit_mem_base_disp(src.enc(), base, disp);
    }

    pub fn mov_rm32(&mut self, dst: Gpr, base: Gpr, disp: i32) {
        self.emit_rex(false, dst.hi(), false, base.hi());
        self.emit_u8(0x8B);
        self.emit_mem_base_disp(dst.enc(), base, disp);
    }

    pub fn mov_mr32(&mut self, base: Gpr, disp: i32, src: Gpr) {
        self.emit_rex(false, src.hi(), false, base.hi());
        self.emit_u8(0x89);
        self.emit_mem_base_disp(src.enc(), base, disp);
    }

    /// `mov dst32, [base + index + disp]` (64-bit addressing, zero-extends to 64-bit).
    pub fn mov_rm32_idx(&mut self, dst: Gpr, base: Gpr, index: Gpr, disp: i32) {
        self.record_trap(TrapCode::MemoryOob);
        self.emit_rex(false, dst.hi(), index.hi(), base.hi());
        self.emit_u8(0x8B);
        self.emit_mem_base_index_disp(dst.enc(), base, index, disp);
    }

    /// `mov [base + index + disp], src32` (64-bit addressing).
    pub fn mov_mr32_idx(&mut self, base: Gpr, index: Gpr, disp: i32, src: Gpr) {
        self.record_trap(TrapCode::MemoryOob);
        self.emit_rex(false, src.hi(), index.hi(), base.hi());
        self.emit_u8(0x89);
        self.emit_mem_base_index_disp(src.enc(), base, index, disp);
    }

    /// `mov dst64, [base + index + disp]`.
    pub fn mov_rm64_idx(&mut self, dst: Gpr, base: Gpr, index: Gpr, disp: i32) {
        self.record_trap(TrapCode::MemoryOob);
        self.emit_rex(true, dst.hi(), index.hi(), base.hi());
        self.emit_u8(0x8B);
        self.emit_mem_base_index_disp(dst.enc(), base, index, disp);
    }

    /// `mov [base + index + disp], src64`.
    pub fn mov_mr64_idx(&mut self, base: Gpr, index: Gpr, disp: i32, src: Gpr) {
        self.record_trap(TrapCode::MemoryOob);
        self.emit_rex(true, src.hi(), index.hi(), base.hi());
        self.emit_u8(0x89);
        self.emit_mem_base_index_disp(src.enc(), base, index, disp);
    }

    /// `lea dst64, [base + index + disp]` (64-bit addressing, NO 0x67).
    pub fn lea_idx(&mut self, dst: Gpr, base: Gpr, index: Gpr, disp: i32) {
        self.emit_rex(true, dst.hi(), index.hi(), base.hi());
        self.emit_u8(0x8D);
        self.emit_mem_base_index_disp(dst.enc(), base, index, disp);
    }

    // --- Branches & Calls ---

    pub fn jmp(&mut self, label: Label) {
        self.emit_u8(0xE9);
        self.fixups.push(Fixup {
            patch_offset: self.code.len(),
            label,
        });
        self.emit_i32(0);
    }

    pub fn jcc(&mut self, cond: Cond, label: Label) {
        self.emit_u8(0x0F);
        self.emit_u8(0x80 | (cond as u8));
        self.fixups.push(Fixup {
            patch_offset: self.code.len(),
            label,
        });
        self.emit_i32(0);
    }

    /// Direct 5-byte `call rel32` to a local label.
    pub fn call_label(&mut self, label: Label) {
        self.emit_u8(0xE8);
        self.fixups.push(Fixup {
            patch_offset: self.code.len(),
            label,
        });
        self.emit_i32(0);
    }

    /// `lea dst, [rip + label]` (64-bit address of local label).
    pub fn lea_label(&mut self, dst: Gpr, label: Label) {
        self.emit_rex(true, dst.is_hi(), false, false);
        self.emit_u8(0x8D);
        self.emit_u8(0x05 | (dst.low3() << 3));
        self.fixups.push(Fixup {
            patch_offset: self.code.len(),
            label,
        });
        self.emit_i32(0);
    }

    /// Call an external host/simdutf address safely on both x32 and LP64.
    /// On x32, `mov r11d, imm32; call r11` zero-extends into 64-bit `r11` and reaches
    /// any 32-bit address even when mmap code slabs (~0xf7xxxxxx) and PIE text (~0x56xxxxxx)
    /// are >2 GiB apart (where signed `call rel32` would overflow 64-bit RIP).
    pub fn call_external(&mut self, target_addr: usize) {
        #[cfg(all(target_arch = "x86_64", target_pointer_width = "32"))]
        {
            self.mov_ri32(Gpr::R11, target_addr as u32 as i32);
            self.call_reg(Gpr::R11);
        }
        #[cfg(not(all(target_arch = "x86_64", target_pointer_width = "32")))]
        {
            self.mov_ri64(Gpr::R11, target_addr as u64);
            self.call_reg(Gpr::R11);
        }
    }

    pub fn call_reg(&mut self, r: Gpr) {
        self.emit_rex(false, false, false, r.hi());
        self.emit_u8(0xFF);
        self.emit_modrm(0b11, 2, r.enc());
    }

    pub fn jmp_reg(&mut self, r: Gpr) {
        self.emit_rex(false, false, false, r.hi());
        self.emit_u8(0xFF);
        self.emit_modrm(0b11, 4, r.enc());
    }

    // --- SSE4.2 / v128 SIMD instructions ---

    /// Load 16-byte constant from function-local RIP-relative constant pool (`movdqa xmm, [rip + disp32]`).
    pub fn movdqa_const(&mut self, dst: Xmm, bytes: [u8; 16]) {
        self.emit_u8(0x66);
        self.emit_rex(false, dst.hi(), false, false);
        self.emit_u8(0x0F);
        self.emit_u8(0x6F);
        self.emit_modrm(0b00, dst.enc(), 0b101); // RIP-relative
        let patch_offset = self.code.len();
        self.emit_i32(0);
        if let Some(entry) = self.const_pool.iter_mut().find(|e| e.bytes == bytes) {
            entry.patch_offsets.push(patch_offset);
        } else {
            self.const_pool.push(ConstPoolEntry {
                bytes,
                patch_offsets: vec![patch_offset],
            });
        }
    }

    /// `movdqu xmm, [base + index + disp]`
    pub fn movdqu_load_idx(&mut self, dst: Xmm, base: Gpr, index: Gpr, disp: i32) {
        self.record_trap(TrapCode::MemoryOob);
        self.emit_u8(0xF3);
        self.emit_rex(false, dst.hi(), index.hi(), base.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x6F);
        self.emit_mem_base_index_disp(dst.enc(), base, index, disp);
    }

    /// `movdqu [base + index + disp], src`
    pub fn movdqu_store_idx(&mut self, base: Gpr, index: Gpr, disp: i32, src: Xmm) {
        self.record_trap(TrapCode::MemoryOob);
        self.emit_u8(0xF3);
        self.emit_rex(false, src.hi(), index.hi(), base.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x7F);
        self.emit_mem_base_index_disp(src.enc(), base, index, disp);
    }

    pub fn paddd(&mut self, dst: Xmm, src: Xmm) {
        self.emit_u8(0x66);
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xFE);
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    pub fn psubd(&mut self, dst: Xmm, src: Xmm) {
        self.emit_u8(0x66);
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xFA);
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    pub fn pshufd(&mut self, dst: Xmm, src: Xmm, imm8: u8) {
        self.emit_u8(0x66);
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x70);
        self.emit_modrm(0b11, dst.enc(), src.enc());
        self.emit_u8(imm8);
    }

    pub fn pmulld(&mut self, dst: Xmm, src: Xmm) {
        self.emit_u8(0x66);
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x38);
        self.emit_u8(0x40);
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    pub fn pshufb(&mut self, dst: Xmm, src: Xmm) {
        self.emit_u8(0x66);
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x38);
        self.emit_u8(0x00);
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    pub fn addps(&mut self, dst: Xmm, src: Xmm) {
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x58);
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    pub fn mulps(&mut self, dst: Xmm, src: Xmm) {
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x59);
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    pub fn addpd(&mut self, dst: Xmm, src: Xmm) {
        self.emit_u8(0x66);
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x58);
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    pub fn subpd(&mut self, dst: Xmm, src: Xmm) {
        self.emit_u8(0x66);
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x5C);
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    pub fn mulpd(&mut self, dst: Xmm, src: Xmm) {
        self.emit_u8(0x66);
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x59);
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    pub fn divpd(&mut self, dst: Xmm, src: Xmm) {
        self.emit_u8(0x66);
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x5E);
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    pub fn sqrtpd(&mut self, dst: Xmm, src: Xmm) {
        self.emit_u8(0x66);
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x51);
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    pub fn unpcklpd(&mut self, dst: Xmm, src: Xmm) {
        self.emit_u8(0x66);
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x14);
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    pub fn unpckhpd(&mut self, dst: Xmm, src: Xmm) {
        self.emit_u8(0x66);
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x15);
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    /// `movd r32, xmm` (extract lane 0 i32)
    pub fn movd_gpr_xmm(&mut self, dst: Gpr, src: Xmm) {
        self.emit_u8(0x66);
        self.emit_rex(false, src.hi(), false, dst.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x7E);
        self.emit_modrm(0b11, src.enc(), dst.enc());
    }

    /// `movd xmm, r32`
    pub fn movd_xmm_gpr(&mut self, dst: Xmm, src: Gpr) {
        self.emit_u8(0x66);
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x6E);
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    pub fn div64(&mut self, divisor: Gpr) {
        self.record_trap(TrapCode::IntDivByZero);
        self.emit_rex(true, false, false, divisor.hi());
        self.emit_u8(0xF7);
        self.emit_modrm(0b11, 6, divisor.enc());
    }

    pub fn shl_cl64(&mut self, dst: Gpr) {
        self.emit_rex(true, false, false, dst.hi());
        self.emit_u8(0xD3);
        self.emit_modrm(0b11, 4, dst.enc());
    }

    pub fn shr_cl64(&mut self, dst: Gpr) {
        self.emit_rex(true, false, false, dst.hi());
        self.emit_u8(0xD3);
        self.emit_modrm(0b11, 5, dst.enc());
    }

    pub fn sar_cl64(&mut self, dst: Gpr) {
        self.emit_rex(true, false, false, dst.hi());
        self.emit_u8(0xD3);
        self.emit_modrm(0b11, 7, dst.enc());
    }

    pub fn rol_cl32(&mut self, dst: Gpr) {
        self.emit_rex(false, false, false, dst.hi());
        self.emit_u8(0xD3);
        self.emit_modrm(0b11, 0, dst.enc());
    }

    pub fn ror_cl32(&mut self, dst: Gpr) {
        self.emit_rex(false, false, false, dst.hi());
        self.emit_u8(0xD3);
        self.emit_modrm(0b11, 1, dst.enc());
    }

    pub fn rol_cl64(&mut self, dst: Gpr) {
        self.emit_rex(true, false, false, dst.hi());
        self.emit_u8(0xD3);
        self.emit_modrm(0b11, 0, dst.enc());
    }

    pub fn ror_cl64(&mut self, dst: Gpr) {
        self.emit_rex(true, false, false, dst.hi());
        self.emit_u8(0xD3);
        self.emit_modrm(0b11, 1, dst.enc());
    }

    pub fn popcnt32(&mut self, dst: Gpr, src: Gpr) {
        self.emit_u8(0xF3);
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xB8);
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    pub fn popcnt64(&mut self, dst: Gpr, src: Gpr) {
        self.emit_u8(0xF3);
        self.emit_rex(true, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xB8);
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    pub fn bsf32(&mut self, dst: Gpr, src: Gpr) {
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xBC);
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    pub fn bsr32(&mut self, dst: Gpr, src: Gpr) {
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xBD);
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    pub fn bsf64(&mut self, dst: Gpr, src: Gpr) {
        self.emit_rex(true, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xBC);
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    pub fn bsr64(&mut self, dst: Gpr, src: Gpr) {
        self.emit_rex(true, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xBD);
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    pub fn cmovcc64(&mut self, cond: Cond, dst: Gpr, src: Gpr) {
        self.emit_rex(true, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x40 | (cond as u8));
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    pub fn movsx_r32_r8(&mut self, dst: Gpr, src: Gpr) {
        let need_rex = dst.hi() || src.hi() || matches!(src, Gpr::Rsp | Gpr::Rbp | Gpr::Rsi | Gpr::Rdi);
        if need_rex {
            self.emit_u8(0x40 | ((dst.hi() as u8) << 2) | (src.hi() as u8));
        }
        self.emit_u8(0x0F);
        self.emit_u8(0xBE);
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    pub fn movsx_r32_r16(&mut self, dst: Gpr, src: Gpr) {
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xBF);
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    pub fn movsx_r64_r8(&mut self, dst: Gpr, src: Gpr) {
        self.emit_rex(true, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xBE);
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    pub fn movsx_r64_r16(&mut self, dst: Gpr, src: Gpr) {
        self.emit_rex(true, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xBF);
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    pub fn movsxd_r64_r32(&mut self, dst: Gpr, src: Gpr) {
        self.emit_rex(true, dst.hi(), false, src.hi());
        self.emit_u8(0x63);
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    // --- Sub-word 64-bit-addressed loads/stores ---

    pub fn movzx_rm8_idx(&mut self, dst: Gpr, base: Gpr, index: Gpr, disp: i32, sext64: bool) {
        self.record_trap(TrapCode::MemoryOob);
        self.emit_rex(sext64, dst.hi(), index.hi(), base.hi());
        self.emit_u8(0x0F);
        self.emit_u8(if sext64 { 0xBE } else { 0xB6 });
        self.emit_mem_base_index_disp(dst.enc(), base, index, disp);
    }

    pub fn movsx32_rm8_idx(&mut self, dst: Gpr, base: Gpr, index: Gpr, disp: i32) {
        self.record_trap(TrapCode::MemoryOob);
        self.emit_rex(false, dst.hi(), index.hi(), base.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xBE);
        self.emit_mem_base_index_disp(dst.enc(), base, index, disp);
    }

    pub fn movzx_rm16_idx(&mut self, dst: Gpr, base: Gpr, index: Gpr, disp: i32, sext64: bool) {
        self.record_trap(TrapCode::MemoryOob);
        self.emit_rex(sext64, dst.hi(), index.hi(), base.hi());
        self.emit_u8(0x0F);
        self.emit_u8(if sext64 { 0xBF } else { 0xB7 });
        self.emit_mem_base_index_disp(dst.enc(), base, index, disp);
    }

    pub fn movsx32_rm16_idx(&mut self, dst: Gpr, base: Gpr, index: Gpr, disp: i32) {
        self.record_trap(TrapCode::MemoryOob);
        self.emit_rex(false, dst.hi(), index.hi(), base.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xBF);
        self.emit_mem_base_index_disp(dst.enc(), base, index, disp);
    }

    pub fn movsxd_rm32_idx(&mut self, dst: Gpr, base: Gpr, index: Gpr, disp: i32) {
        self.record_trap(TrapCode::MemoryOob);
        self.emit_rex(true, dst.hi(), index.hi(), base.hi());
        self.emit_u8(0x63);
        self.emit_mem_base_index_disp(dst.enc(), base, index, disp);
    }

    pub fn mov_mr8_idx(&mut self, base: Gpr, index: Gpr, disp: i32, src: Gpr) {
        self.record_trap(TrapCode::MemoryOob);
        let need_rex = src.hi() || index.hi() || base.hi() || matches!(src, Gpr::Rsp | Gpr::Rbp | Gpr::Rsi | Gpr::Rdi);
        if need_rex {
            self.emit_u8(0x40 | ((src.hi() as u8) << 2) | ((index.hi() as u8) << 1) | (base.hi() as u8));
        }
        self.emit_u8(0x88);
        self.emit_mem_base_index_disp(src.enc(), base, index, disp);
    }

    pub fn mov_mr16_idx(&mut self, base: Gpr, index: Gpr, disp: i32, src: Gpr) {
        self.record_trap(TrapCode::MemoryOob);
        self.emit_u8(0x66);
        self.emit_rex(false, src.hi(), index.hi(), base.hi());
        self.emit_u8(0x89);
        self.emit_mem_base_index_disp(src.enc(), base, index, disp);
    }

    // --- Scalar f32/f64 SSE2 instructions ---

    pub fn movq_xmm_gpr(&mut self, dst: Xmm, src: Gpr) {
        self.emit_u8(0x66);
        self.emit_rex(true, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x6E);
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    pub fn movq_gpr_xmm(&mut self, dst: Gpr, src: Xmm) {
        self.emit_u8(0x66);
        self.emit_rex(true, src.hi(), false, dst.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x7E);
        self.emit_modrm(0b11, src.enc(), dst.enc());
    }

    pub fn sse_ss_rr(&mut self, op: u8, dst: Xmm, src: Xmm) {
        self.emit_u8(0xF3);
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(op);
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    pub fn sse_sd_rr(&mut self, op: u8, dst: Xmm, src: Xmm) {
        self.emit_u8(0xF2);
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(op);
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    pub fn movsd_rr(&mut self, dst: Xmm, src: Xmm) {
        self.sse_sd_rr(0x10, dst, src);
    }

    pub fn movss_rr(&mut self, dst: Xmm, src: Xmm) {
        self.sse_ss_rr(0x10, dst, src);
    }

    pub fn movsd_rm(&mut self, dst: Xmm, base: Gpr, disp: i32) {
        self.emit_u8(0xF2);
        self.emit_rex(false, dst.hi(), false, base.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x10);
        self.emit_mem_base_disp(dst.enc(), base, disp);
    }

    pub fn movsd_mr(&mut self, base: Gpr, disp: i32, src: Xmm) {
        self.emit_u8(0xF2);
        self.emit_rex(false, src.hi(), false, base.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x11);
        self.emit_mem_base_disp(src.enc(), base, disp);
    }

    pub fn movss_rm(&mut self, dst: Xmm, base: Gpr, disp: i32) {
        self.emit_u8(0xF3);
        self.emit_rex(false, dst.hi(), false, base.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x10);
        self.emit_mem_base_disp(dst.enc(), base, disp);
    }

    pub fn movss_mr(&mut self, base: Gpr, disp: i32, src: Xmm) {
        self.emit_u8(0xF3);
        self.emit_rex(false, src.hi(), false, base.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x11);
        self.emit_mem_base_disp(src.enc(), base, disp);
    }

    /// Scalar single SSE op with 4-byte f32 constant from RIP-relative constant pool.
    pub fn sse_ss_const(&mut self, op: u8, dst: Xmm, bits: u32) {
        self.emit_u8(0xF3);
        self.emit_rex(false, dst.hi(), false, false);
        self.emit_u8(0x0F);
        self.emit_u8(op);
        self.emit_modrm(0b00, dst.enc(), 0b101); // RIP-relative
        let patch_offset = self.code.len();
        self.emit_i32(0);
        let mut bytes = [0u8; 16];
        bytes[..4].copy_from_slice(&bits.to_le_bytes());
        if let Some(entry) = self.const_pool.iter_mut().find(|e| e.bytes == bytes) {
            entry.patch_offsets.push(patch_offset);
        } else {
            self.const_pool.push(ConstPoolEntry {
                bytes,
                patch_offsets: vec![patch_offset],
            });
        }
    }

    /// Scalar double SSE2 op with 8-byte f64 constant from RIP-relative constant pool
    /// (e.g. `op = 0x10` movsd, `0x58` addsd, `0x5C` subsd, `0x59` mulsd, `0x5E` divsd).
    pub fn sse_sd_const(&mut self, op: u8, dst: Xmm, bits: u64) {
        self.emit_u8(0xF2);
        self.emit_rex(false, dst.hi(), false, false);
        self.emit_u8(0x0F);
        self.emit_u8(op);
        self.emit_modrm(0b00, dst.enc(), 0b101); // RIP-relative
        let patch_offset = self.code.len();
        self.emit_i32(0);
        let mut bytes = [0u8; 16];
        bytes[..8].copy_from_slice(&bits.to_le_bytes());
        if let Some(entry) = self.const_pool.iter_mut().find(|e| e.bytes == bytes) {
            entry.patch_offsets.push(patch_offset);
        } else {
            self.const_pool.push(ConstPoolEntry {
                bytes,
                patch_offsets: vec![patch_offset],
            });
        }
    }

    pub fn ucomiss(&mut self, a: Xmm, b: Xmm) {
        self.emit_rex(false, a.hi(), false, b.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x2E);
        self.emit_modrm(0b11, a.enc(), b.enc());
    }

    pub fn ucomisd(&mut self, a: Xmm, b: Xmm) {
        self.emit_u8(0x66);
        self.emit_rex(false, a.hi(), false, b.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x2E);
        self.emit_modrm(0b11, a.enc(), b.enc());
    }

    pub fn cvtsi2ss(&mut self, dst: Xmm, src: Gpr, is_i64: bool) {
        self.emit_u8(0xF3);
        self.emit_rex(is_i64, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x2A);
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    pub fn cvtsi2sd(&mut self, dst: Xmm, src: Gpr, is_i64: bool) {
        self.emit_u8(0xF2);
        self.emit_rex(is_i64, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x2A);
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    pub fn cvttss2si(&mut self, dst: Gpr, src: Xmm, is_i64: bool) {
        self.emit_u8(0xF3);
        self.emit_rex(is_i64, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x2C);
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    pub fn cvttsd2si(&mut self, dst: Gpr, src: Xmm, is_i64: bool) {
        self.emit_u8(0xF2);
        self.emit_rex(is_i64, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x2C);
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    pub fn cvtss2sd(&mut self, dst: Xmm, src: Xmm) {
        self.sse_ss_rr(0x5A, dst, src);
    }

    pub fn cvtsd2ss(&mut self, dst: Xmm, src: Xmm) {
        self.sse_sd_rr(0x5A, dst, src);
    }

    pub fn pxor(&mut self, dst: Xmm, src: Xmm) {
        self.emit_u8(0x66);
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xEF);
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    pub fn pand(&mut self, dst: Xmm, src: Xmm) {
        self.emit_u8(0x66);
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xDB);
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    pub fn por(&mut self, dst: Xmm, src: Xmm) {
        self.emit_u8(0x66);
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xEB);
        self.emit_modrm(0b11, dst.enc(), src.enc());
    }

    /// Resolve all internal label fixups and emit the 16-byte-aligned constant pool.
    pub fn finalize(&mut self) {
        for f in &self.fixups {
            let target = self.labels[f.label.0 as usize]
                .expect("unbound label in Assembler::finalize");
            let next_ip = f.patch_offset + 4;
            let rel = (target as isize - next_ip as isize) as i32;
            self.code[f.patch_offset..f.patch_offset + 4].copy_from_slice(&rel.to_le_bytes());
        }
        self.fixups.clear();

        if !self.const_pool.is_empty() {
            while (self.code.len() & 15) != 0 {
                self.code.push(0x90);
            }
            for entry in &self.const_pool {
                let target = self.code.len();
                self.code.extend_from_slice(&entry.bytes);
                for &patch_off in &entry.patch_offsets {
                    let next_ip = patch_off + 4;
                    let rel = (target as isize - next_ip as isize) as i32;
                    self.code[patch_off..patch_off + 4].copy_from_slice(&rel.to_le_bytes());
                }
            }
            self.const_pool.clear();
        }
        self.traps.sort_by_key(|t| t.pc_offset);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_0x67_free_addressing_and_const_pool() {
        let mut a = Assembler::new();
        a.mov_rr32(Gpr::R11, Gpr::Rdi);
        a.mov_rm32_idx(Gpr::Rax, Gpr::R14, Gpr::R11, 16);
        a.movdqa_const(Xmm::Xmm0, [1u8; 16]);
        a.paddd(Xmm::Xmm0, Xmm::Xmm0);
        a.movd_gpr_xmm(Gpr::Rax, Xmm::Xmm0);
        a.ret();
        a.finalize();
        // Verify no 0x67 address-size prefix was emitted before the const pool
        assert!(!a.code[..24].contains(&0x67));
        assert_eq!(a.traps.len(), 1);
        assert_eq!(a.traps[0].trap_code, TrapCode::MemoryOob as u8);
    }
}
