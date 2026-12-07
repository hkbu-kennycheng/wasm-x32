//! OS-facing Linux x32 / x86_64 runtime layer:
//! - Global `VaBudgetManager` (`AtomicU32`) enforcing 4 GiB VA ceiling on x32
//! - `LinearMemory` with 64 KiB trailing `PROT_NONE` micro-guard page & `mremap` grow
//! - Staged 2 MiB W^X `CodeSlabAllocator` with sorted trap-table PC registry
//! - Cache-line-0-dense `#[repr(C, align(64))] VMContext` with compile-time `offset_of!`
//! - Linux `SA_SIGINFO | SA_ONSTACK` signal handler (`SIGSEGV`/`SIGFPE`/`SIGILL`) +
//!   `global_asm!` `enter_wasm_trampoline` / `trap_resume_trampoline`

use core::arch::global_asm;
use core::cell::Cell;
use core::ffi::c_void;
use core::mem::{offset_of, size_of};
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use wasm_x32_asm::{Reloc, TrapCode, TrapEntry};
use wasm_x32_simdutf::SimdUtfHelperTable;

pub const WASM_PAGE_SIZE: usize = 65_536;
pub const MICRO_GUARD_SIZE: usize = 65_536;
pub const CODE_SLAB_SIZE: usize = 2 * 1024 * 1024;
pub const DEFAULT_MEM_VA_CAP: u32 = 2_560 * 1024 * 1024; // 2.5 GiB
pub const DEFAULT_CODE_VA_CAP: u32 = 128 * 1024 * 1024;  // 128 MiB

/// Explicit 64-bit general-purpose register type in Linux `ucontext_t` (i64 on BOTH LP64 and x32).
pub type Greg = i64;
const _: () = assert!(size_of::<Greg>() == 8, "greg_t must be 64-bit on x86_64 and x32");

// Linux constants (identical on x86_64 LP64 and x32 ILP32)
const PROT_NONE: i32 = 0x0;
const PROT_READ: i32 = 0x1;
const PROT_WRITE: i32 = 0x2;
const PROT_EXEC: i32 = 0x4;
const MAP_PRIVATE: i32 = 0x02;
const MAP_ANONYMOUS: i32 = 0x20;
const MAP_FAILED: *mut c_void = usize::MAX as *mut c_void;
const MREMAP_MAYMOVE: i32 = 1;
const MADV_DONTNEED: i32 = 4;

const SIGILL: i32 = 4;
const SIGFPE: i32 = 8;
const SIGSEGV: i32 = 11;
const SA_SIGINFO: i32 = 0x0000_0004;
const SA_ONSTACK: i32 = 0x0800_0000;
const SA_NODEFER: i32 = 0x4000_0000;
const REG_RIP: usize = 16;

#[repr(C)]
#[derive(Clone, Copy)]
struct SigSet {
    val: [usize; 128 / size_of::<usize>()],
}

/// Exact glibc `struct sigaction` layout (NOT kernel `k_sigaction`):
/// `sa_sigaction`, then 128-byte `sa_mask`, then `i32 sa_flags`, then `sa_restorer`.
#[repr(C)]
struct SigAction {
    sa_sigaction: usize,
    sa_mask: SigSet,
    sa_flags: i32,
    sa_restorer: usize,
}

const _: () = assert!(size_of::<SigSet>() == 128, "glibc sigset_t is 128 bytes");
#[cfg(target_pointer_width = "64")]
const _: () = assert!(offset_of!(SigAction, sa_flags) == 136 && size_of::<SigAction>() == 152);
#[cfg(target_pointer_width = "32")]
const _: () = assert!(offset_of!(SigAction, sa_flags) == 132 && size_of::<SigAction>() == 140);

#[repr(C)]
struct StackT {
    ss_sp: *mut c_void,
    ss_flags: i32,
    ss_size: usize,
}

/// Exact Linux `ucontext_t` prefix up through `uc_mcontext.gregs[23]`.
#[cfg(target_pointer_width = "64")]
#[repr(C)]
struct UContextPrefix {
    uc_flags: u64,
    uc_link: *mut c_void,
    uc_stack: StackT,
    gregs: [Greg; 23],
}

#[cfg(target_pointer_width = "32")]
#[repr(C)]
struct UContextPrefix {
    uc_flags: u32,
    uc_link: *mut c_void,
    uc_stack: StackT,
    _align_pad: u32,
    gregs: [Greg; 23],
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(offset_of!(UContextPrefix, gregs) == 40);
#[cfg(target_pointer_width = "32")]
const _: () = assert!(offset_of!(UContextPrefix, gregs) == 24);

extern "C" {
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> i32;
    fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
    fn mremap(old_address: *mut c_void, old_size: usize, new_size: usize, flags: i32) -> *mut c_void;
    fn madvise(addr: *mut c_void, length: usize, advice: i32) -> i32;
    fn sigaction(signum: i32, act: *const SigAction, oldact: *mut SigAction) -> i32;
    fn sigaltstack(ss: *const StackT, old_ss: *mut StackT) -> i32;
}

// ---------------------------------------------------------------------------
// Global VaBudgetManager (4 GiB Linux x32 VA Budgeter)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VaExhausted {
    pub requested: u32,
    pub used: u32,
    pub cap: u32,
}

pub struct VaBudgetManager {
    used_bytes: AtomicU32,
    cap_bytes: AtomicU32,
}

impl VaBudgetManager {
    pub const fn new(cap_bytes: u32) -> Self {
        Self {
            used_bytes: AtomicU32::new(0),
            cap_bytes: AtomicU32::new(cap_bytes),
        }
    }

    pub fn global() -> &'static Self {
        static GLOBAL: VaBudgetManager =
            VaBudgetManager::new(DEFAULT_MEM_VA_CAP + DEFAULT_CODE_VA_CAP);
        &GLOBAL
    }

    pub fn set_cap(&self, cap: u32) {
        self.cap_bytes.store(cap, Ordering::Release);
    }

    pub fn used(&self) -> u32 {
        self.used_bytes.load(Ordering::Acquire)
    }

    pub fn cap(&self) -> u32 {
        self.cap_bytes.load(Ordering::Acquire)
    }

    pub fn try_reserve(&'static self, bytes: u32) -> Result<VaReservation, VaExhausted> {
        let mut cur = self.used_bytes.load(Ordering::Acquire);
        loop {
            let cap = self.cap_bytes.load(Ordering::Acquire);
            let next = cur.checked_add(bytes).ok_or(VaExhausted {
                requested: bytes,
                used: cur,
                cap,
            })?;
            if next > cap {
                return Err(VaExhausted {
                    requested: bytes,
                    used: cur,
                    cap,
                });
            }
            match self.used_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Ok(VaReservation {
                        mgr: self,
                        bytes,
                    });
                }
                Err(actual) => cur = actual,
            }
        }
    }

    fn release(&self, bytes: u32) {
        self.used_bytes.fetch_sub(bytes, Ordering::AcqRel);
    }
}

pub struct VaReservation {
    mgr: &'static VaBudgetManager,
    bytes: u32,
}

impl VaReservation {
    pub fn bytes(&self) -> u32 {
        self.bytes
    }

    pub fn extend(&mut self, extra: u32) -> Result<(), VaExhausted> {
        let added = self.mgr.try_reserve(extra)?;
        self.bytes += added.bytes;
        core::mem::forget(added);
        Ok(())
    }
}

impl Drop for VaReservation {
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.mgr.release(self.bytes);
        }
    }
}

// ---------------------------------------------------------------------------
// LinearMemory (Mode A: Active RW + 64 KiB trailing PROT_NONE micro-guard)
// ---------------------------------------------------------------------------

pub struct LinearMemory {
    base: *mut u8,
    active_len: usize,
    reserved_len: usize, // includes MICRO_GUARD_SIZE
    max_pages: u32,
    _va: Option<VaReservation>,
    parent: *mut LinearMemory,
}

unsafe impl Send for LinearMemory {}

impl LinearMemory {
    pub fn new(min_pages: u32, max_pages: Option<u32>) -> Result<Self, String> {
        Self::with_budget(VaBudgetManager::global(), min_pages, max_pages)
    }

    pub fn with_budget(
        budget: &'static VaBudgetManager,
        min_pages: u32,
        max_pages: Option<u32>,
    ) -> Result<Self, String> {
        let max_p = max_pages.unwrap_or(65536).min(65536).max(min_pages);
        // Reserve up to min(max_p, 1024 pages = 64 MiB) initially so x32 VA stays frugal.
        let initial_reserve_pages = max_p.min(min_pages.max(64));
        let active_len = (min_pages as usize) * WASM_PAGE_SIZE;
        let reserved_len = (initial_reserve_pages as usize) * WASM_PAGE_SIZE + MICRO_GUARD_SIZE;

        let va = budget
            .try_reserve(reserved_len as u32)
            .map_err(|e| format!("VA budget exhausted: {:?}", e))?;

        let ptr = unsafe {
            mmap(
                core::ptr::null_mut(),
                reserved_len,
                PROT_NONE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr == MAP_FAILED {
            return Err("mmap PROT_NONE failed for LinearMemory".to_string());
        }
        if active_len > 0 {
            let rc = unsafe { mprotect(ptr, active_len, PROT_READ | PROT_WRITE) };
            if rc != 0 {
                unsafe { munmap(ptr, reserved_len) };
                return Err("mprotect RW failed for LinearMemory".to_string());
            }
        }
        Ok(Self {
            base: ptr as *mut u8,
            active_len,
            reserved_len,
            max_pages: max_p,
            _va: Some(va),
            parent: core::ptr::null_mut(),
        })
    }

    #[inline]
    pub fn base_ptr(&self) -> *mut u8 {
        self.base
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.active_len
    }

    #[inline]
    pub fn pages(&self) -> u32 {
        (self.active_len / WASM_PAGE_SIZE) as u32
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.base, self.active_len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.base, self.active_len) }
    }

    pub fn grow(&mut self, delta_pages: u32) -> Result<u32, String> {
        let old_pages = self.pages();
        let new_pages = old_pages
            .checked_add(delta_pages)
            .ok_or_else(|| "page count overflow".to_string())?;
        if new_pages > self.max_pages {
            return Err("exceeds max_pages".to_string());
        }
        let new_active = (new_pages as usize) * WASM_PAGE_SIZE;
        let needed_reserved = new_active + MICRO_GUARD_SIZE;

        if needed_reserved > self.reserved_len {
            let extra = (needed_reserved - self.reserved_len) as u32;
            if let Some(ref mut va) = self._va {
                va.extend(extra)
                    .map_err(|e| format!("VA budget exhausted on grow: {:?}", e))?;
            }
            let new_ptr = unsafe {
                mmap(
                    core::ptr::null_mut(),
                    needed_reserved,
                    PROT_NONE,
                    MAP_PRIVATE | MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if new_ptr == MAP_FAILED {
                return Err("mmap failed on LinearMemory::grow".to_string());
            }
            if new_active > 0 {
                let rc = unsafe { mprotect(new_ptr, new_active, PROT_READ | PROT_WRITE) };
                if rc != 0 {
                    unsafe { munmap(new_ptr, needed_reserved); }
                    return Err("mprotect RW failed on LinearMemory::grow".to_string());
                }
            }
            if self.active_len > 0 {
                unsafe {
                    core::ptr::copy_nonoverlapping(self.base, new_ptr as *mut u8, self.active_len);
                }
            }
            unsafe { munmap(self.base as *mut c_void, self.reserved_len); }
            self.base = new_ptr as *mut u8;
            self.reserved_len = needed_reserved;
            self.active_len = new_active;
            if !self.parent.is_null() {
                unsafe {
                    (*self.parent).base = self.base;
                    (*self.parent).active_len = self.active_len;
                    (*self.parent).reserved_len = self.reserved_len;
                }
            }
            return Ok(old_pages);
        }
        if new_active > self.active_len {
            let rc = unsafe {
                mprotect(
                    self.base.add(self.active_len) as *mut c_void,
                    new_active - self.active_len,
                    PROT_READ | PROT_WRITE,
                )
            };
            if rc != 0 {
                return Err("mprotect RW failed on LinearMemory::grow".to_string());
            }
            self.active_len = new_active;
            if !self.parent.is_null() {
                unsafe {
                    (*self.parent).base = self.base;
                    (*self.parent).active_len = self.active_len;
                    (*self.parent).reserved_len = self.reserved_len;
                }
            }
        }
        Ok(old_pages)
    }

    pub fn reset_pages(&mut self) {
        if self.active_len > 0 {
            unsafe {
                madvise(self.base as *mut c_void, self.active_len, MADV_DONTNEED);
            }
        }
    }
}

impl LinearMemory {
    /// Creates a non-owning shared alias to the same mmap backing buffer.
    pub unsafe fn shallow_alias(parent: *mut Self) -> Self {
        let p = &*parent;
        Self {
            base: p.base,
            active_len: p.active_len,
            reserved_len: p.reserved_len,
            max_pages: p.max_pages,
            _va: None,
            parent,
        }
    }
}

impl Drop for LinearMemory {
    fn drop(&mut self) {
        if self._va.is_some() && !self.base.is_null() && self.reserved_len > 0 {
            unsafe {
                munmap(self.base as *mut c_void, self.reserved_len);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Staged W^X CodeSlabAllocator & Global PC -> TrapEntry Registry
// ---------------------------------------------------------------------------

struct SlabRecord {
    base: usize,
    len: usize,
    traps: Vec<TrapEntry>,
}

fn slab_registry() -> &'static Mutex<Vec<SlabRecord>> {
    static REG: OnceLock<Mutex<Vec<SlabRecord>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(Vec::new()))
}

pub struct ExecutableCode {
    base: *mut u8,
    len: usize,
    entry_offset: usize,
    _va: VaReservation,
}

unsafe impl Send for ExecutableCode {}
unsafe impl Sync for ExecutableCode {}

impl ExecutableCode {
    pub fn allocate_and_seal(
        code: &[u8],
        traps: &[TrapEntry],
        relocs: &[Reloc],
    ) -> Result<Self, String> {
        let alloc_len = ((code.len() + WASM_PAGE_SIZE - 1) / WASM_PAGE_SIZE).max(1) * WASM_PAGE_SIZE;
        let va = VaBudgetManager::global()
            .try_reserve(alloc_len as u32)
            .map_err(|e| format!("code VA budget exhausted: {:?}", e))?;
        let ptr = unsafe {
            mmap(
                core::ptr::null_mut(),
                alloc_len,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr == MAP_FAILED {
            return Err("mmap RW failed for CodeSlab".to_string());
        }
        let base = ptr as *mut u8;
        unsafe {
            core::ptr::copy_nonoverlapping(code.as_ptr(), base, code.len());
            // Apply direct call rel32 relocations now that slab base address is known
            for rel in relocs {
                let patch_addr = (base as usize) + (rel.patch_offset as usize);
                let next_ip = patch_addr + 4;
                let diff = (rel.target_addr as u64).wrapping_sub(next_ip as u64) as i64;
                if diff < i32::MIN as i64 || diff > i32::MAX as i64 {
                    munmap(ptr, alloc_len);
                    return Err(format!(
                        "call rel32 out of range: target={:#x} next_ip={:#x} diff={}",
                        rel.target_addr, next_ip, diff
                    ));
                }
                let disp = diff as i32;
                core::ptr::copy_nonoverlapping(
                    disp.to_le_bytes().as_ptr(),
                    patch_addr as *mut u8,
                    4,
                );
            }
        }
        // Seal W^X: RW -> RX
        let rc = unsafe { mprotect(ptr, alloc_len, PROT_READ | PROT_EXEC) };
        if rc != 0 {
            unsafe { munmap(ptr, alloc_len) };
            return Err("mprotect RX failed for CodeSlab".to_string());
        }

        let mut sorted_traps = traps.to_vec();
        sorted_traps.sort_by_key(|t| t.pc_offset);
        {
            let mut reg = slab_registry().lock().unwrap_or_else(|e| e.into_inner());
            reg.push(SlabRecord {
                base: base as usize,
                len: alloc_len,
                traps: sorted_traps,
            });
            reg.sort_by_key(|r| r.base);
        }

        Ok(Self {
            base,
            len: alloc_len,
            entry_offset: 0,
            _va: va,
        })
    }

    #[inline]
    pub fn entry_ptr(&self) -> usize {
        (self.base as usize) + self.entry_offset
    }
}

impl Drop for ExecutableCode {
    fn drop(&mut self) {
        if !self.base.is_null() {
            {
                let mut reg = slab_registry().lock().unwrap_or_else(|e| e.into_inner());
                let b = self.base as usize;
                reg.retain(|r| r.base != b);
            }
            unsafe {
                munmap(self.base as *mut c_void, self.len);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Cache-Dense VMContext (Cache Line 0: 0x00..0x40 on x32)
// ---------------------------------------------------------------------------

#[repr(C, align(64))]
pub struct VMContext {
    pub mem0_base: usize,
    pub mem0_len: usize,
    pub stack_limit: usize,
    pub fuel_counter: i64,
    pub tables_ptr: usize,
    pub globals_ptr: usize,
    pub memories_ptr: usize,
    pub func_refs_ptr: usize,
    pub type_ids_ptr: usize,
    pub trap_state_ptr: usize,
    pub host_helpers_ptr: usize,
    pub simdutf_table_ptr: usize,
}

impl VMContext {
    pub const OFF_MEM0_BASE: i32 = offset_of!(VMContext, mem0_base) as i32;
    pub const OFF_MEM0_LEN: i32 = offset_of!(VMContext, mem0_len) as i32;
    pub const OFF_STACK_LIMIT: i32 = offset_of!(VMContext, stack_limit) as i32;
    pub const OFF_FUEL_COUNTER: i32 = offset_of!(VMContext, fuel_counter) as i32;
    pub const OFF_GLOBALS_PTR: i32 = offset_of!(VMContext, globals_ptr) as i32;
    pub const OFF_MEMORIES_PTR: i32 = offset_of!(VMContext, memories_ptr) as i32;
    pub const OFF_FUNC_REFS_PTR: i32 = offset_of!(VMContext, func_refs_ptr) as i32;
    pub const OFF_HOST_HELPERS_PTR: i32 = offset_of!(VMContext, host_helpers_ptr) as i32;
    pub const OFF_SIMDUTF_TABLE_PTR: i32 = offset_of!(VMContext, simdutf_table_ptr) as i32;

    pub fn new(
        mem0: Option<&LinearMemory>,
        globals: *mut i64,
        simdutf_table: *const SimdUtfHelperTable,
    ) -> Self {
        Self {
            mem0_base: mem0.map(|m| m.base_ptr() as usize).unwrap_or(0),
            mem0_len: mem0.map(|m| m.len()).unwrap_or(0),
            stack_limit: 0,
            fuel_counter: i64::MAX,
            tables_ptr: 0,
            globals_ptr: globals as usize,
            memories_ptr: 0,
            func_refs_ptr: 0,
            type_ids_ptr: 0,
            trap_state_ptr: 0,
            host_helpers_ptr: 0,
            simdutf_table_ptr: simdutf_table as usize,
        }
    }
}

#[cfg(target_pointer_width = "32")]
const _: () = assert!(size_of::<VMContext>() == 64, "VMContext fits in 1 cache line on x32");

// ---------------------------------------------------------------------------
// Linux x86_64/x32 Signal Handler & Trampolines (SIGSEGV / SIGFPE / SIGILL)
// ---------------------------------------------------------------------------

/// Saved callee-saved state for unwinding out of a trapped JIT frame back to Rust.
#[repr(C)]
#[derive(Default)]
struct TrapJumpBuf {
    rbx: u64,
    rbp: u64,
    r12: u64,
    r13: u64,
    r14: u64,
    r15: u64,
    rsp: u64,
    resume_pc: u64,
}

thread_local! {
    static TLS_TRAP_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static TLS_TRAP_CODE: Cell<u8> = const { Cell::new(0) };
    static TLS_JMP_BUF: Cell<*mut TrapJumpBuf> = const { Cell::new(core::ptr::null_mut()) };
    static TLS_ALTSTACK_INIT: Cell<bool> = const { Cell::new(false) };
}

static SIGNALS_INSTALLED: AtomicBool = AtomicBool::new(false);

fn ensure_thread_altstack() {
    TLS_ALTSTACK_INIT.with(|init| {
        if init.get() {
            return;
        }
        const ALT_SIZE: usize = 65_536;
        let ptr = unsafe {
            mmap(
                core::ptr::null_mut(),
                ALT_SIZE,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr != MAP_FAILED {
            let ss = StackT {
                ss_sp: ptr,
                ss_flags: 0,
                ss_size: ALT_SIZE,
            };
            unsafe {
                sigaltstack(&ss, core::ptr::null_mut());
            }
            init.set(true);
        }
    });
}

extern "C" fn wasm_signal_handler(sig: i32, _info: *mut c_void, uctx_raw: *mut c_void) {
    let active = TLS_TRAP_ACTIVE.with(|a| a.get());
    if !active || uctx_raw.is_null() {
        std::process::abort();
    }
    let uctx = unsafe { &mut *(uctx_raw as *mut UContextPrefix) };
    let fault_pc = uctx.gregs[REG_RIP] as usize;

    let trap_code = lookup_trap_code(fault_pc).unwrap_or_else(|| match sig {
        SIGSEGV => TrapCode::MemoryOob,
        SIGFPE => TrapCode::IntDivByZero,
        SIGILL => TrapCode::Unreachable,
        _ => TrapCode::Unreachable,
    });

    TLS_TRAP_CODE.with(|c| c.set(trap_code as u8));
    // Redirect RIP to `trap_resume_trampoline` (with RDI = jmp_buf ptr).
    let jmp_ptr = TLS_JMP_BUF.with(|p| p.get()) as u64;
    uctx.gregs[8] = jmp_ptr as i64; // REG_RDI == 8 on Linux x86_64/x32
    uctx.gregs[REG_RIP] = (trap_resume_trampoline as *const () as usize) as i64;
}

fn lookup_trap_code(pc: usize) -> Option<TrapCode> {
    let mut reg_opt = None;
    for _ in 0..2048 {
        if let Ok(r) = slab_registry().try_lock() {
            reg_opt = Some(r);
            break;
        }
        core::hint::spin_loop();
    }
    let reg = reg_opt?;
    let idx = reg.partition_point(|r| r.base + r.len <= pc);
    let slab = reg.get(idx)?;
    if pc < slab.base || pc >= slab.base + slab.len {
        return None;
    }
    let off = (pc - slab.base) as u32;
    if let Ok(ti) = slab.traps.binary_search_by_key(&off, |t| t.pc_offset) {
        return TrapCode::from_u8(slab.traps[ti].trap_code);
    }
    None
}

pub fn install_signal_handlers() {
    ensure_thread_altstack();
    if SIGNALS_INSTALLED.swap(true, Ordering::AcqRel) {
        return;
    }
    let sa = SigAction {
        sa_sigaction: wasm_signal_handler as *const () as usize,
        sa_mask: SigSet {
            val: [0; 128 / size_of::<usize>()],
        },
        sa_flags: SA_SIGINFO | SA_ONSTACK | SA_NODEFER,
        sa_restorer: 0,
    };
    unsafe {
        sigaction(SIGSEGV, &sa, core::ptr::null_mut());
        sigaction(SIGFPE, &sa, core::ptr::null_mut());
        sigaction(SIGILL, &sa, core::ptr::null_mut());
    }
}

#[cfg(target_pointer_width = "64")]
global_asm!(
    ".global enter_wasm_trampoline",
    ".type enter_wasm_trampoline, @function",
    "enter_wasm_trampoline:",
    // System V x86_64 / x32 ABI:
    //   rdi = entry_fn (usize)
    //   rsi = vmctx_ptr (usize)
    //   rdx = arg0 (i64)
    //   rcx = arg1 (i64)
    //   r8  = jmp_buf_ptr (*mut TrapJumpBuf)
    //   r9  = out_result_ptr (*mut i64)
    // Returns 0 on normal completion, 1 on trapped unwind.
    "push rbp",
    "mov rbp, rsp",
    "push rbx",
    "push r12",
    "push r13",
    "push r14",
    "push r15",
    "push r9",              // save out_result_ptr (also aligns stack to 16 bytes!)
    // Save callee-saved regs into *r8 (TrapJumpBuf)
    "mov [r8 + 0], rbx",
    "mov [r8 + 8], rbp",
    "mov [r8 + 16], r12",
    "mov [r8 + 24], r13",
    "mov [r8 + 32], r14",
    "mov [r8 + 40], r15",
    "mov [r8 + 48], rsp",
    "lea rax, [rip + .Ltrap_land]",
    "mov [r8 + 56], rax",
    // Pin Wasm VM registers: r12 = vmctx, r14 = mem0_base, r15 = mem0_len
    "mov r12, rsi",
    "mov r14, [r12 + {off_base}]",
    "mov r15, [r12 + {off_len}]",
    // Pass Wasm args in rdi = arg0, rsi = arg1; call entry_fn in rax
    "mov rax, rdi",
    "mov rdi, rdx",
    "mov rsi, rcx",
    "call rax",
    // Normal return: store rax into *out_result_ptr, return 0
    "pop r9",
    "mov [r9], rax",
    "xor eax, eax",
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop rbx",
    "pop rbp",
    "ret",
    ".Ltrap_land:",
    "pop r9",
    "mov eax, 1",
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop rbx",
    "pop rbp",
    "ret",

    ".global enter_wasm_trampoline_args",
    ".type enter_wasm_trampoline_args, @function",
    "enter_wasm_trampoline_args:",
    "push rbp",
    "mov rbp, rsp",
    "push rbx",
    "push r12",
    "push r13",
    "push r14",
    "push r15",
    "push r9",
    "mov [r8 + 0], rbx",
    "mov [r8 + 8], rbp",
    "mov [r8 + 16], r12",
    "mov [r8 + 24], r13",
    "mov [r8 + 32], r14",
    "mov [r8 + 40], r15",
    "mov [r8 + 48], rsp",
    "lea rax, [rip + .Ltrap_land_args64]",
    "mov [r8 + 56], rax",
    "mov r12, rsi",
    "mov r14, [r12 + {off_base}]",
    "mov r15, [r12 + {off_len}]",
    "mov r13, rsp",
    "mov rax, rdi",
    "mov r10, rdx",
    "mov r11, rcx",
    "cmp r11, 2",
    "jbe 2f",
    "mov rcx, r11",
    "1:",
    "dec rcx",
    "push qword ptr [r10 + rcx * 8]",
    "cmp rcx, 2",
    "ja 1b",
    "2:",
    "xor edi, edi",
    "xor esi, esi",
    "cmp r11, 1",
    "jb 3f",
    "mov rdi, [r10]",
    "cmp r11, 2",
    "jb 3f",
    "mov rsi, [r10 + 8]",
    "3:",
    "call rax",
    "mov rsp, r13",
    "pop r9",
    "mov [r9], rax",
    "mov [r9 + 8], rdx",
    "mov [r9 + 16], rcx",
    "mov [r9 + 24], r8",
    "xor eax, eax",
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop rbx",
    "pop rbp",
    "ret",
    ".Ltrap_land_args64:",
    "pop r9",
    "mov eax, 1",
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop rbx",
    "pop rbp",
    "ret",

    ".global trap_resume_trampoline",
    ".type trap_resume_trampoline, @function",
    "trap_resume_trampoline:",
    // rdi = *const TrapJumpBuf (set by signal handler)
    "mov rbx, [rdi + 0]",
    "mov rbp, [rdi + 8]",
    "mov r12, [rdi + 16]",
    "mov r13, [rdi + 24]",
    "mov r14, [rdi + 32]",
    "mov r15, [rdi + 40]",
    "mov rsp, [rdi + 48]",
    "jmp qword ptr [rdi + 56]",
    off_base = const VMContext::OFF_MEM0_BASE,
    off_len = const VMContext::OFF_MEM0_LEN,
);


#[cfg(target_pointer_width = "32")]
global_asm!(
    ".global enter_wasm_trampoline",
    ".type enter_wasm_trampoline, @function",
    "enter_wasm_trampoline:",
    // System V x86_64 / x32 ABI:
    //   rdi = entry_fn (usize)
    //   rsi = vmctx_ptr (usize)
    //   rdx = arg0 (i64)
    //   rcx = arg1 (i64)
    //   r8  = jmp_buf_ptr (*mut TrapJumpBuf)
    //   r9  = out_result_ptr (*mut i64)
    // Returns 0 on normal completion, 1 on trapped unwind.
    "push rbp",
    "mov rbp, rsp",
    "push rbx",
    "push r12",
    "push r13",
    "push r14",
    "push r15",
    "push r9",              // save out_result_ptr (also aligns stack to 16 bytes!)
    // Save callee-saved regs into *r8 (TrapJumpBuf)
    "mov [r8 + 0], rbx",
    "mov [r8 + 8], rbp",
    "mov [r8 + 16], r12",
    "mov [r8 + 24], r13",
    "mov [r8 + 32], r14",
    "mov [r8 + 40], r15",
    "mov [r8 + 48], rsp",
    "lea rax, [rip + .Ltrap_land]",
    "mov [r8 + 56], rax",
    // Pin Wasm VM registers: r12 = vmctx, r14 = mem0_base, r15 = mem0_len
    "mov r12, rsi",
    "mov r14d, dword ptr [r12 + {off_base}]",
    "mov r15d, dword ptr [r12 + {off_len}]",
    // Pass Wasm args in rdi = arg0, rsi = arg1; call entry_fn in rax
    "mov rax, rdi",
    "mov rdi, rdx",
    "mov rsi, rcx",
    "call rax",
    // Normal return: store rax into *out_result_ptr, return 0
    "pop r9",
    "mov [r9], rax",
    "xor eax, eax",
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop rbx",
    "pop rbp",
    "ret",
    ".Ltrap_land:",
    "pop r9",
    "mov eax, 1",
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop rbx",
    "pop rbp",
    "ret",

    ".global enter_wasm_trampoline_args",
    ".type enter_wasm_trampoline_args, @function",
    "enter_wasm_trampoline_args:",
    "push rbp",
    "mov rbp, rsp",
    "push rbx",
    "push r12",
    "push r13",
    "push r14",
    "push r15",
    "push r9",
    "mov [r8 + 0], rbx",
    "mov [r8 + 8], rbp",
    "mov [r8 + 16], r12",
    "mov [r8 + 24], r13",
    "mov [r8 + 32], r14",
    "mov [r8 + 40], r15",
    "mov [r8 + 48], rsp",
    "lea rax, [rip + .Ltrap_land_args32]",
    "mov [r8 + 56], rax",
    "mov r12, rsi",
    "mov r14d, dword ptr [r12 + {off_base}]",
    "mov r15d, dword ptr [r12 + {off_len}]",
    "mov r13, rsp",
    "mov eax, edi",
    "mov r10d, edx",
    "mov r11d, ecx",
    "cmp r11, 2",
    "jbe 2f",
    "mov rcx, r11",
    "1:",
    "dec rcx",
    "push qword ptr [r10 + rcx * 8]",
    "cmp rcx, 2",
    "ja 1b",
    "2:",
    "xor edi, edi",
    "xor esi, esi",
    "cmp r11, 1",
    "jb 3f",
    "mov rdi, [r10]",
    "cmp r11, 2",
    "jb 3f",
    "mov rsi, [r10 + 8]",
    "3:",
    "call rax",
    "mov rsp, r13",
    "pop r9",
    "mov [r9], rax",
    "mov [r9 + 8], rdx",
    "mov [r9 + 16], rcx",
    "mov [r9 + 24], r8",
    "xor eax, eax",
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop rbx",
    "pop rbp",
    "ret",
    ".Ltrap_land_args32:",
    "pop r9",
    "mov eax, 1",
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop rbx",
    "pop rbp",
    "ret",

    ".global trap_resume_trampoline",
    ".type trap_resume_trampoline, @function",
    "trap_resume_trampoline:",
    // rdi = *const TrapJumpBuf (set by signal handler)
    "mov rbx, [rdi + 0]",
    "mov rbp, [rdi + 8]",
    "mov r12, [rdi + 16]",
    "mov r13, [rdi + 24]",
    "mov r14, [rdi + 32]",
    "mov r15, [rdi + 40]",
    "mov rsp, [rdi + 48]",
    "jmp qword ptr [rdi + 56]",
    off_base = const VMContext::OFF_MEM0_BASE,
    off_len = const VMContext::OFF_MEM0_LEN,
);


extern "C" {
    fn enter_wasm_trampoline(
        entry_fn: usize,
        vmctx: *mut VMContext,
        arg0: i64,
        arg1: i64,
        jmp_buf: *mut TrapJumpBuf,
        out_res: *mut i64,
    ) -> i32;
    fn enter_wasm_trampoline_args(
        entry_fn: usize,
        vmctx: *mut VMContext,
        args_ptr: *const i64,
        args_len: usize,
        jmp_buf: *mut TrapJumpBuf,
        out_res: *mut i64,
    ) -> i32;
    fn trap_resume_trampoline(buf: *const TrapJumpBuf) -> !;
}

/// Execute a JIT-compiled Wasm function with an arbitrary slice of scalar `i64`-encoded arguments.
pub unsafe fn invoke_jit_args_raw(
    entry_ptr: usize,
    vmctx: &mut VMContext,
    args: &[i64],
) -> Result<[i64; 4], TrapCode> {
    install_signal_handlers();
    let mut jmp_buf = TrapJumpBuf::default();
    let mut out_res: [i64; 4] = [0; 4];

    TLS_JMP_BUF.with(|p| p.set(&mut jmp_buf as *mut TrapJumpBuf));
    TLS_TRAP_CODE.with(|c| c.set(0));
    TLS_TRAP_ACTIVE.with(|a| a.set(true));
    TLS_EXN_HANDLERS.with(|h| h.borrow_mut().clear());

    let trapped = enter_wasm_trampoline_args(
        entry_ptr,
        vmctx as *mut VMContext,
        args.as_ptr(),
        args.len(),
        &mut jmp_buf as *mut TrapJumpBuf,
        out_res.as_mut_ptr(),
    );

    TLS_TRAP_ACTIVE.with(|a| a.set(false));
    TLS_JMP_BUF.with(|p| p.set(core::ptr::null_mut()));
    TLS_EXN_HANDLERS.with(|h| h.borrow_mut().clear());

    if trapped != 0 {
        let code = TLS_TRAP_CODE.with(|c| c.get());
        Err(TrapCode::from_u8(code).unwrap_or(TrapCode::Unreachable))
    } else {
        Ok(out_res)
    }
}

thread_local! {
    static TLS_MULTI_RET: std::cell::RefCell<Vec<i64>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[no_mangle]
pub extern "C" fn wasm_x32_multi_ret_store(stack_top: *const i64, count: usize) {
    if stack_top.is_null() || count == 0 {
        return;
    }
    let slice = unsafe { core::slice::from_raw_parts(stack_top, count) };
    TLS_MULTI_RET.with(|v| {
        let mut buf = v.borrow_mut();
        buf.clear();
        buf.extend(slice.iter().rev().copied());
    });
}

#[no_mangle]
pub extern "C" fn wasm_x32_multi_ret_load(stack_top: *mut i64, count: usize) {
    if stack_top.is_null() || count == 0 {
        return;
    }
    let slice = unsafe { core::slice::from_raw_parts_mut(stack_top, count) };
    TLS_MULTI_RET.with(|v| {
        let buf = v.borrow();
        for (i, slot) in slice.iter_mut().enumerate() {
            *slot = buf.get(count - 1 - i).copied().unwrap_or(0);
        }
    });
}

pub fn take_multi_ret(count: usize) -> Vec<i64> {
    TLS_MULTI_RET.with(|v| {
        let mut buf = v.borrow_mut();
        let mut out = core::mem::take(&mut *buf);
        out.resize(count, 0);
        out
    })
}

pub unsafe fn invoke_jit_args(
    entry_ptr: usize,
    vmctx: &mut VMContext,
    args: &[i64],
) -> Result<i64, TrapCode> {
    invoke_jit_args_raw(entry_ptr, vmctx, args).map(|r| r[0])
}

pub unsafe fn invoke_jit_args_v128(
    entry_ptr: usize,
    vmctx: &mut VMContext,
    args: &[i64],
) -> Result<[u8; 16], TrapCode> {
    invoke_jit_args_raw(entry_ptr, vmctx, args).map(|r| {
        let mut out = [0u8; 16];
        out[0..8].copy_from_slice(&(r[0] as u64).to_le_bytes());
        out[8..16].copy_from_slice(&(r[1] as u64).to_le_bytes());
        out
    })
}

/// Execute a JIT-compiled Wasm function with full signal-trap recovery (`SIGSEGV`/`SIGFPE`/`SIGILL`).
pub unsafe fn invoke_jit_i64(
    entry_ptr: usize,
    vmctx: &mut VMContext,
    arg0: i64,
    arg1: i64,
) -> Result<i64, TrapCode> {
    install_signal_handlers();
    let mut jmp_buf = TrapJumpBuf::default();
    let mut out_res: i64 = 0;

    TLS_JMP_BUF.with(|p| p.set(&mut jmp_buf as *mut TrapJumpBuf));
    TLS_TRAP_CODE.with(|c| c.set(0));
    TLS_TRAP_ACTIVE.with(|a| a.set(true));

    let trapped = enter_wasm_trampoline(
        entry_ptr,
        vmctx as *mut VMContext,
        arg0,
        arg1,
        &mut jmp_buf as *mut TrapJumpBuf,
        &mut out_res as *mut i64,
    );

    TLS_TRAP_ACTIVE.with(|a| a.set(false));
    TLS_JMP_BUF.with(|p| p.set(core::ptr::null_mut()));

    if trapped != 0 {
        let code = TLS_TRAP_CODE.with(|c| c.get());
        Err(TrapCode::from_u8(code).unwrap_or(TrapCode::Unreachable))
    } else {
        Ok(out_res)
    }
}


// ---------------------------------------------------------------------------
// Runtime Helpers for memory.grow & Bulk Memory (memory.copy / fill / init / data.drop)
// ---------------------------------------------------------------------------

pub extern "C" fn wasm_x32_memory_size_n(vmctx: *mut VMContext, mem_idx: u32) -> u64 {
    if vmctx.is_null() {
        return 0;
    }
    let ctx = unsafe { &*vmctx };
    if mem_idx == 0 {
        return (ctx.mem0_len as u64) >> 16;
    }
    if ctx.memories_ptr == 0 {
        return 0;
    }
    let mems = unsafe { &*(ctx.memories_ptr as *const Vec<LinearMemory>) };
    mems.get(mem_idx as usize).map(|m| (m.len() as u64) >> 16).unwrap_or(0)
}

pub extern "C" fn wasm_x32_memory_base_len(
    vmctx: *mut VMContext,
    mem_idx: u32,
    out_len: *mut usize,
) -> usize {
    if vmctx.is_null() || out_len.is_null() {
        return 0;
    }
    let ctx = unsafe { &*vmctx };
    if mem_idx == 0 {
        unsafe { *out_len = ctx.mem0_len; }
        return ctx.mem0_base;
    }
    if ctx.memories_ptr == 0 {
        unsafe { *out_len = 0; }
        return 0;
    }
    let mems = unsafe { &*(ctx.memories_ptr as *const Vec<LinearMemory>) };
    if let Some(m) = mems.get(mem_idx as usize) {
        unsafe { *out_len = m.len(); }
        m.base_ptr() as usize
    } else {
        unsafe { *out_len = 0; }
        0
    }
}

pub extern "C" fn wasm_x32_memory_grow(vmctx: *mut VMContext, mem_idx: u32, delta_pages: u64) -> i64 {
    if vmctx.is_null() || delta_pages > 65536 {
        return -1;
    }
    let ctx = unsafe { &mut *vmctx };
    if ctx.memories_ptr == 0 {
        return -1;
    }
    let mems = unsafe { &mut *(ctx.memories_ptr as *mut Vec<LinearMemory>) };
    let Some(mem) = mems.get_mut(mem_idx as usize) else {
        return -1;
    };
    match mem.grow(delta_pages as u32) {
        Ok(old_pages) => {
            if mem_idx == 0 {
                ctx.mem0_base = mem.base_ptr() as usize;
                ctx.mem0_len = mem.len();
            }
            old_pages as i64
        }
        Err(_) => -1,
    }
}

fn mem_base_len(ctx: &VMContext, mem_idx: u32) -> Option<(*mut u8, u64)> {
    if mem_idx == 0 {
        return Some((ctx.mem0_base as *mut u8, ctx.mem0_len as u64));
    }
    if ctx.memories_ptr == 0 {
        return None;
    }
    let mems = unsafe { &*(ctx.memories_ptr as *const Vec<LinearMemory>) };
    let m = mems.get(mem_idx as usize)?;
    Some((m.base_ptr() as *mut u8, m.len() as u64))
}

pub extern "C" fn wasm_x32_memory_copy(
    vmctx: *mut VMContext,
    dst_mem: u32,
    src_mem: u32,
    dst: u64,
    src: u64,
    len: u64,
) -> u32 {
    if vmctx.is_null() {
        return 0;
    }
    let ctx = unsafe { &*vmctx };
    let Some((dst_base, dst_len)) = mem_base_len(ctx, dst_mem) else { return 0; };
    let Some((src_base, src_len)) = mem_base_len(ctx, src_mem) else { return 0; };
    let Some(dst_end) = dst.checked_add(len) else { return 0; };
    let Some(src_end) = src.checked_add(len) else { return 0; };
    if dst_end > dst_len || src_end > src_len {
        return 0;
    }
    if len > 0 {
        unsafe {
            core::ptr::copy(src_base.add(src as usize), dst_base.add(dst as usize), len as usize);
        }
    }
    1
}

pub extern "C" fn wasm_x32_memory_fill(
    vmctx: *mut VMContext,
    mem_idx: u32,
    dst: u64,
    val: u32,
    len: u64,
) -> u32 {
    if vmctx.is_null() {
        return 0;
    }
    let ctx = unsafe { &*vmctx };
    let Some((base, mem_len)) = mem_base_len(ctx, mem_idx) else { return 0; };
    let Some(dst_end) = dst.checked_add(len) else { return 0; };
    if dst_end > mem_len {
        return 0;
    }
    if len > 0 {
        unsafe {
            core::ptr::write_bytes(base.add(dst as usize), val as u8, len as usize);
        }
    }
    1
}

pub extern "C" fn wasm_x32_memory_init(
    vmctx: *mut VMContext,
    seg_idx: u32,
    mem_idx: u32,
    dst: u64,
    src: u32,
    len: u32,
) -> u32 {
    if vmctx.is_null() {
        return 0;
    }
    let ctx = unsafe { &*vmctx };
    if ctx.host_helpers_ptr == 0 {
        return 0;
    }
    let segs = unsafe { &*(ctx.host_helpers_ptr as *const Vec<Vec<u8>>) };
    let Some(seg) = segs.get(seg_idx as usize) else {
        return 0;
    };
    let Some((base, mem_len)) = mem_base_len(ctx, mem_idx) else { return 0; };
    let Some(dst_end) = dst.checked_add(len as u64) else { return 0; };
    if (src as u64) + (len as u64) > (seg.len() as u64) || dst_end > mem_len {
        return 0;
    }
    if len > 0 {
        unsafe {
            core::ptr::copy_nonoverlapping(
                seg.as_ptr().add(src as usize),
                base.add(dst as usize),
                len as usize,
            );
        }
    }
    1
}

pub extern "C" fn wasm_x32_data_drop(vmctx: *mut VMContext, seg_idx: u32) {
    if vmctx.is_null() {
        return;
    }
    let ctx = unsafe { &*vmctx };
    if ctx.host_helpers_ptr == 0 {
        return;
    }
    let segs = unsafe { &mut *(ctx.host_helpers_ptr as *mut Vec<Vec<u8>>) };
    if let Some(seg) = segs.get_mut(seg_idx as usize) {
        seg.clear();
    }
}


pub const GC_REF_TAG: u64 = 0x2000_0000_0000_0000;

#[derive(Debug, Clone)]
pub struct GcObject {
    pub type_idx: u32,
    pub is_array: bool,
    pub fields: Vec<i64>,
}

pub struct RuntimeTables {
    pub tables: Vec<Vec<i64>>,
    pub table_max: Vec<Option<u32>>,
    pub elem_segments: Vec<Vec<i64>>,
    pub func_type_hashes: Vec<u64>,
    pub type_hashes: Vec<u64>,
    pub func_refs: *const usize,
    pub num_funcs: usize,
    pub gc_heap: Vec<GcObject>,
    pub type_supers: Vec<Option<u32>>,
    pub func_type_indices: Vec<u32>,
    pub tag_ids: Vec<u64>,
    pub shared_tables: Vec<Option<*mut Vec<i64>>>,
}

pub const CROSS_FUNC_TAG: u64 = 0x0800_0000_0000_0000;

thread_local! {
    static TLS_CROSS_MOD_FUNCS: core::cell::RefCell<Vec<(usize, u64)>> = const { core::cell::RefCell::new(Vec::new()) };
}

pub fn register_cross_mod_func(ptr: usize, type_hash: u64) -> i64 {
    TLS_CROSS_MOD_FUNCS.with(|v| {
        let mut list = v.borrow_mut();
        let id = list.len() as u64;
        list.push((ptr, type_hash));
        (CROSS_FUNC_TAG | id) as i64
    })
}

pub fn clear_cross_mod_funcs() {
    TLS_CROSS_MOD_FUNCS.with(|v| v.borrow_mut().clear());
}

impl RuntimeTables {
    #[inline]
    fn table_ref(&self, idx: usize) -> Option<&Vec<i64>> {
        if let Some(Some(ptr)) = self.shared_tables.get(idx) {
            if !ptr.is_null() {
                return Some(unsafe { &**ptr });
            }
        }
        self.tables.get(idx)
    }

    #[inline]
    fn table_mut(&mut self, idx: usize) -> Option<&mut Vec<i64>> {
        if let Some(Some(ptr)) = self.shared_tables.get(idx) {
            if !ptr.is_null() {
                return Some(unsafe { &mut **ptr });
            }
        }
        self.tables.get_mut(idx)
    }
}

pub const EXN_REF_TAG: u64 = 0x1000_0000_0000_0000;

#[derive(Clone)]
struct WasmExn {
    tag_id: u64,
    payload: Vec<i64>,
}

#[derive(Clone, Copy)]
struct ExnClause {
    kind: u8,
    tag_id: u64,
    pad_rip: u64,
}

struct ExnHandlerFrame {
    saved_regs: [u64; 7], // rbx, rbp, r12, r13, r14, r15, rsp
    clauses: Vec<ExnClause>,
}

thread_local! {
    static TLS_EXN_HANDLERS: core::cell::RefCell<Vec<ExnHandlerFrame>> = const { core::cell::RefCell::new(Vec::new()) };
    static TLS_EXN_HEAP: core::cell::RefCell<Vec<WasmExn>> = const { core::cell::RefCell::new(Vec::new()) };
    static TLS_CAUGHT_EXN: core::cell::Cell<i64> = const { core::cell::Cell::new(-1) };
}

pub extern "C" fn wasm_x32_exn_push(
    vmctx: *mut VMContext,
    clauses_ptr: *const u64,
    n_clauses: u32,
    saved_regs_ptr: *const u64,
) {
    if saved_regs_ptr.is_null() {
        return;
    }
    let mut saved_regs = [0u64; 7];
    unsafe {
        for i in 0..7 {
            saved_regs[i] = *saved_regs_ptr.add(i);
        }
    }
    let tag_ids: &[u64] = if !vmctx.is_null() {
        let ctx = unsafe { &*vmctx };
        if ctx.tables_ptr != 0 {
            let rt = unsafe { &*(ctx.tables_ptr as *const RuntimeTables) };
            &rt.tag_ids
        } else {
            &[]
        }
    } else {
        &[]
    };
    let mut clauses = Vec::with_capacity(n_clauses as usize);
    if n_clauses > 0 && !clauses_ptr.is_null() {
        for i in 0..(n_clauses as usize) {
            let meta = unsafe { *clauses_ptr.add(i * 2) };
            let pad_rip = unsafe { *clauses_ptr.add(i * 2 + 1) };
            let kind = (meta & 0xFF) as u8;
            let tag_idx = (meta >> 32) as usize;
            let tag_id = if kind == 0 || kind == 1 {
                tag_ids.get(tag_idx).copied().unwrap_or(u64::MAX)
            } else {
                0
            };
            clauses.push(ExnClause { kind, tag_id, pad_rip });
        }
    }
    TLS_EXN_HANDLERS.with(|h| {
        h.borrow_mut().push(ExnHandlerFrame { saved_regs, clauses });
    });
}

pub extern "C" fn wasm_x32_exn_pop_n(n: u32) {
    TLS_EXN_HANDLERS.with(|h| {
        let mut v = h.borrow_mut();
        let new_len = v.len().saturating_sub(n as usize);
        v.truncate(new_len);
    });
}

pub extern "C" fn wasm_x32_exn_get_ref() -> i64 {
    TLS_CAUGHT_EXN.with(|c| c.get())
}

pub extern "C" fn wasm_x32_exn_copy_payload(dst_ptr: *mut i64) {
    if dst_ptr.is_null() {
        return;
    }
    let exnref = TLS_CAUGHT_EXN.with(|c| c.get());
    let u = exnref as u64;
    if (u & EXN_REF_TAG) == 0 {
        return;
    }
    let idx = ((u & !EXN_REF_TAG) as usize).saturating_sub(1);
    TLS_EXN_HEAP.with(|heap| {
        let h = heap.borrow();
        if let Some(exn) = h.get(idx) {
            for (i, &w) in exn.payload.iter().enumerate() {
                unsafe { *dst_ptr.add(i) = w; }
            }
        }
    });
}

fn dispatch_exn(exnref: i64, tag_id: u64) -> ! {
    let matched = TLS_EXN_HANDLERS.with(|h| {
        let mut stack = h.borrow_mut();
        for fi in (0..stack.len()).rev() {
            for &c in &stack[fi].clauses {
                if c.kind == 2 || c.kind == 3 || ((c.kind == 0 || c.kind == 1) && c.tag_id == tag_id) {
                    let regs = stack[fi].saved_regs;
                    stack.truncate(fi);
                    return Some((regs, c.pad_rip));
                }
            }
        }
        stack.clear();
        None
    });

    if let Some((regs, pad_rip)) = matched {
        TLS_CAUGHT_EXN.with(|c| c.set(exnref));
        let buf = TrapJumpBuf {
            rbx: regs[0],
            rbp: regs[1],
            r12: regs[2],
            r13: regs[3],
            r14: regs[4],
            r15: regs[5],
            rsp: regs[6],
            resume_pc: pad_rip,
        };
        unsafe { trap_resume_trampoline(&buf as *const TrapJumpBuf) }
    }

    TLS_TRAP_CODE.with(|c| c.set(TrapCode::UncaughtException as u8));
    let jbuf = TLS_JMP_BUF.with(|p| p.get());
    if !jbuf.is_null() {
        unsafe { trap_resume_trampoline(jbuf) }
    }
    std::process::abort();
}

pub extern "C" fn wasm_x32_throw(
    vmctx: *mut VMContext,
    tag_idx: u32,
    vals_ptr: *const i64,
    n_words: u32,
) -> ! {
    let tag_id = if !vmctx.is_null() {
        let ctx = unsafe { &*vmctx };
        if ctx.tables_ptr != 0 {
            let rt = unsafe { &*(ctx.tables_ptr as *const RuntimeTables) };
            rt.tag_ids.get(tag_idx as usize).copied().unwrap_or(u64::MAX)
        } else {
            u64::MAX
        }
    } else {
        u64::MAX
    };
    let mut payload = Vec::with_capacity(n_words as usize);
    if n_words > 0 && !vals_ptr.is_null() {
        for i in 0..(n_words as usize) {
            payload.push(unsafe { *vals_ptr.add(i) });
        }
    }
    let exnref = TLS_EXN_HEAP.with(|heap| {
        let mut h = heap.borrow_mut();
        h.push(WasmExn { tag_id, payload });
        (EXN_REF_TAG | (h.len() as u64)) as i64
    });
    dispatch_exn(exnref, tag_id)
}

pub extern "C" fn wasm_x32_throw_ref(exnref: i64) -> ! {
    let u = exnref as u64;
    if exnref == -1i64 || (u & EXN_REF_TAG) == 0 {
        TLS_EXN_HANDLERS.with(|h| h.borrow_mut().clear());
        TLS_TRAP_CODE.with(|c| c.set(TrapCode::IndirectCallNull as u8));
        let jbuf = TLS_JMP_BUF.with(|p| p.get());
        if !jbuf.is_null() {
            unsafe { trap_resume_trampoline(jbuf) }
        }
        std::process::abort();
    }
    let idx = ((u & !EXN_REF_TAG) as usize).saturating_sub(1);
    let tag_id = TLS_EXN_HEAP.with(|heap| {
        heap.borrow().get(idx).map(|e| e.tag_id).unwrap_or(u64::MAX)
    });
    dispatch_exn(exnref, tag_id)
}

fn is_subtype(supers: &[Option<u32>], hashes: &[u64], mut actual: u32, target: u32) -> bool {
    let target_h = hashes.get(target as usize).copied().unwrap_or(0);
    for _ in 0..64 {
        if actual == target {
            return true;
        }
        if target_h != 0 && hashes.get(actual as usize).copied() == Some(target_h) {
            return true;
        }
        match supers.get(actual as usize).copied().flatten() {
            Some(sup) => actual = sup,
            None => return false,
        }
    }
    false
}

pub extern "C" fn wasm_x32_ref_test(
    vmctx: *mut VMContext,
    val: i64,
    target_ht: i64,
    nullable: u32,
) -> u32 {
    if val == -1i64 {
        return if nullable != 0 { 1 } else { 0 };
    }
    if vmctx.is_null() {
        return 0;
    }
    let ctx = unsafe { &*vmctx };
    let u = val as u64;
    let is_i31 = (u & 0x4000_0000_0000_0000) != 0;
    let is_gc_obj = (u & GC_REF_TAG) != 0;
    let is_exn = (u & EXN_REF_TAG) != 0;
    let is_func = !is_i31 && !is_gc_obj && !is_exn;

    match target_ht {
        // Bottom types: none (-15), nofunc (-14), noextern (-13), noexn (-12) — never match non-null
        -15 | -14 | -13 | -12 => 0,
        // exn (-23)
        -23 => if is_exn { 1 } else { 0 },
        // func (-16)
        -16 => if is_func { 1 } else { 0 },
        // extern (-17)
        -17 => 1,
        // any (-18)
        -18 => 1,
        // eq (-19)
        -19 => if is_i31 || is_gc_obj { 1 } else { 0 },
        // i31 (-20)
        -20 => if is_i31 { 1 } else { 0 },
        // struct (-21) / array (-22)
        -21 | -22 => {
            if !is_gc_obj || ctx.tables_ptr == 0 { return 0; }
            let Some(oid) = gc_obj_index(val) else { return 0; };
            let rt = unsafe { &*(ctx.tables_ptr as *const RuntimeTables) };
            let Some(obj) = rt.gc_heap.get(oid) else { return 0; };
            if target_ht == -21 { (!obj.is_array) as u32 } else { obj.is_array as u32 }
        }
        // Concrete type index >= 0
        ti if ti >= 0 => {
            if ctx.tables_ptr == 0 { return 0; }
            let target_ti = ti as u32;
            let rt = unsafe { &*(ctx.tables_ptr as *const RuntimeTables) };
            if is_gc_obj {
                let Some(oid) = gc_obj_index(val) else { return 0; };
                let Some(obj) = rt.gc_heap.get(oid) else { return 0; };
                is_subtype(&rt.type_supers, &rt.type_hashes, obj.type_idx, target_ti) as u32
            } else if is_func {
                let Some(&actual_ti) = rt.func_type_indices.get(val as usize) else { return 0; };
                is_subtype(&rt.type_supers, &rt.type_hashes, actual_ti, target_ti) as u32
            } else {
                0
            }
        }
        _ => 0,
    }
}

fn gc_obj_index(obj_ref: i64) -> Option<usize> {
    if obj_ref == -1i64 {
        return None;
    }
    let u = obj_ref as u64;
    if (u & GC_REF_TAG) == 0 {
        return None;
    }
    let id = (u & !GC_REF_TAG) as usize;
    id.checked_sub(1)
}

fn apply_gc_load_mode(raw: i64, mode: u32) -> i64 {
    match mode {
        1 => (raw as i8) as i32 as i64,
        2 => (raw as u8) as i64,
        3 => (raw as i16) as i32 as i64,
        4 => (raw as u16) as i64,
        _ => raw,
    }
}

pub extern "C" fn wasm_x32_struct_new(
    vmctx: *mut VMContext,
    type_idx: u32,
    vals_ptr: *const i64,
    n_fields: u32,
) -> i64 {
    if vmctx.is_null() { return -1; }
    let ctx = unsafe { &*vmctx };
    if ctx.tables_ptr == 0 { return -1; }
    let rt = unsafe { &mut *(ctx.tables_ptr as *mut RuntimeTables) };
    let mut fields = Vec::with_capacity(n_fields as usize);
    if n_fields > 0 && !vals_ptr.is_null() {
        for i in 0..(n_fields as usize) {
            fields.push(unsafe { *vals_ptr.add(i) });
        }
    }
    rt.gc_heap.push(GcObject { type_idx, is_array: false, fields });
    (GC_REF_TAG | (rt.gc_heap.len() as u64)) as i64
}

pub extern "C" fn wasm_x32_struct_new_default(
    vmctx: *mut VMContext,
    type_idx: u32,
    n_fields: u32,
    ref_mask: u64,
) -> i64 {
    if vmctx.is_null() { return -1; }
    let ctx = unsafe { &*vmctx };
    if ctx.tables_ptr == 0 { return -1; }
    let rt = unsafe { &mut *(ctx.tables_ptr as *mut RuntimeTables) };
    let mut fields = Vec::with_capacity(n_fields as usize);
    for i in 0..(n_fields as usize) {
        let is_ref = i < 64 && ((ref_mask >> i) & 1) != 0;
        fields.push(if is_ref { -1i64 } else { 0i64 });
    }
    rt.gc_heap.push(GcObject { type_idx, is_array: false, fields });
    (GC_REF_TAG | (rt.gc_heap.len() as u64)) as i64
}

pub extern "C" fn wasm_x32_struct_get(
    vmctx: *mut VMContext,
    obj_ref: i64,
    field_idx: u32,
    mode: u32,
    out_val: *mut i64,
) -> u32 {
    if vmctx.is_null() || out_val.is_null() { return 0; }
    let ctx = unsafe { &*vmctx };
    if ctx.tables_ptr == 0 { return 0; }
    let Some(oid) = gc_obj_index(obj_ref) else { return 0; };
    let rt = unsafe { &*(ctx.tables_ptr as *const RuntimeTables) };
    let Some(obj) = rt.gc_heap.get(oid) else { return 0; };
    let Some(&raw) = obj.fields.get(field_idx as usize) else { return 0; };
    unsafe { *out_val = apply_gc_load_mode(raw, mode); }
    1
}

pub extern "C" fn wasm_x32_struct_set(
    vmctx: *mut VMContext,
    obj_ref: i64,
    field_idx: u32,
    val: i64,
) -> u32 {
    if vmctx.is_null() { return 0; }
    let ctx = unsafe { &*vmctx };
    if ctx.tables_ptr == 0 { return 0; }
    let Some(oid) = gc_obj_index(obj_ref) else { return 0; };
    let rt = unsafe { &mut *(ctx.tables_ptr as *mut RuntimeTables) };
    let Some(obj) = rt.gc_heap.get_mut(oid) else { return 0; };
    let Some(slot) = obj.fields.get_mut(field_idx as usize) else { return 0; };
    *slot = val;
    1
}

pub extern "C" fn wasm_x32_array_new(
    vmctx: *mut VMContext,
    type_idx: u32,
    init_val: i64,
    len: u32,
) -> i64 {
    if vmctx.is_null() || len > 1_000_000 { return -1; }
    let ctx = unsafe { &*vmctx };
    if ctx.tables_ptr == 0 { return -1; }
    let rt = unsafe { &mut *(ctx.tables_ptr as *mut RuntimeTables) };
    rt.gc_heap.push(GcObject {
        type_idx,
        is_array: true,
        fields: vec![init_val; len as usize],
    });
    (GC_REF_TAG | (rt.gc_heap.len() as u64)) as i64
}

pub extern "C" fn wasm_x32_array_new_fixed(
    vmctx: *mut VMContext,
    type_idx: u32,
    vals_ptr: *const i64,
    len: u32,
) -> i64 {
    if vmctx.is_null() { return -1; }
    let ctx = unsafe { &*vmctx };
    if ctx.tables_ptr == 0 { return -1; }
    let rt = unsafe { &mut *(ctx.tables_ptr as *mut RuntimeTables) };
    let mut fields = Vec::with_capacity(len as usize);
    if len > 0 && !vals_ptr.is_null() {
        for i in 0..(len as usize) {
            fields.push(unsafe { *vals_ptr.add(i) });
        }
    }
    rt.gc_heap.push(GcObject { type_idx, is_array: true, fields });
    (GC_REF_TAG | (rt.gc_heap.len() as u64)) as i64
}

pub extern "C" fn wasm_x32_array_get(
    vmctx: *mut VMContext,
    obj_ref: i64,
    idx: u32,
    mode: u32,
    out_val: *mut i64,
) -> u32 {
    if vmctx.is_null() || out_val.is_null() { return 0; }
    let ctx = unsafe { &*vmctx };
    if ctx.tables_ptr == 0 { return 0; }
    let Some(oid) = gc_obj_index(obj_ref) else { return 0; };
    let rt = unsafe { &*(ctx.tables_ptr as *const RuntimeTables) };
    let Some(obj) = rt.gc_heap.get(oid) else { return 0; };
    if mode == 5 {
        let base = (idx as usize).saturating_mul(2);
        let (Some(&lo), Some(&hi)) = (obj.fields.get(base), obj.fields.get(base + 1)) else { return 0; };
        unsafe {
            *out_val = lo;
            *out_val.add(1) = hi;
        }
        return 1;
    }
    let Some(&raw) = obj.fields.get(idx as usize) else { return 0; };
    unsafe { *out_val = apply_gc_load_mode(raw, mode); }
    1
}

pub extern "C" fn wasm_x32_array_set(
    vmctx: *mut VMContext,
    obj_ref: i64,
    idx: u32,
    val: i64,
) -> u32 {
    if vmctx.is_null() { return 0; }
    let ctx = unsafe { &*vmctx };
    if ctx.tables_ptr == 0 { return 0; }
    let Some(oid) = gc_obj_index(obj_ref) else { return 0; };
    let rt = unsafe { &mut *(ctx.tables_ptr as *mut RuntimeTables) };
    let Some(obj) = rt.gc_heap.get_mut(oid) else { return 0; };
    let Some(slot) = obj.fields.get_mut(idx as usize) else { return 0; };
    *slot = val;
    1
}

pub extern "C" fn wasm_x32_array_len(
    vmctx: *mut VMContext,
    obj_ref: i64,
    out_len: *mut i64,
) -> u32 {
    if vmctx.is_null() || out_len.is_null() { return 0; }
    let ctx = unsafe { &*vmctx };
    if ctx.tables_ptr == 0 { return 0; }
    let Some(oid) = gc_obj_index(obj_ref) else { return 0; };
    let rt = unsafe { &*(ctx.tables_ptr as *const RuntimeTables) };
    let Some(obj) = rt.gc_heap.get(oid) else { return 0; };
    unsafe { *out_len = obj.fields.len() as i64; }
    1
}

pub extern "C" fn wasm_x32_array_fill(
    vmctx: *mut VMContext,
    obj_ref: i64,
    dst: u32,
    val: i64,
    len: u32,
) -> u32 {
    if vmctx.is_null() { return 0; }
    let ctx = unsafe { &*vmctx };
    if ctx.tables_ptr == 0 { return 0; }
    let Some(oid) = gc_obj_index(obj_ref) else { return 0; };
    let rt = unsafe { &mut *(ctx.tables_ptr as *mut RuntimeTables) };
    let Some(obj) = rt.gc_heap.get_mut(oid) else { return 0; };
    if (dst as u64) + (len as u64) > (obj.fields.len() as u64) {
        return 0;
    }
    let d = dst as usize;
    let n = len as usize;
    obj.fields[d..d + n].fill(val);
    1
}

fn read_le_elem(seg: &[u8], off: usize, elem_bytes: usize) -> i64 {
    match elem_bytes {
        1 => seg[off] as i64,
        2 => u16::from_le_bytes([seg[off], seg[off + 1]]) as i64,
        4 => u32::from_le_bytes(seg[off..off + 4].try_into().unwrap()) as i64,
        8 => i64::from_le_bytes(seg[off..off + 8].try_into().unwrap()),
        _ => 0,
    }
}

pub extern "C" fn wasm_x32_array_new_data(
    vmctx: *mut VMContext,
    type_idx: u32,
    data_idx: u32,
    elem_bytes: u32,
    src_off: u32,
    len: u32,
) -> i64 {
    if vmctx.is_null() || len > 1_000_000 { return -1; }
    let ctx = unsafe { &*vmctx };
    if ctx.tables_ptr == 0 || ctx.host_helpers_ptr == 0 { return -1; }
    let segs = unsafe { &*(ctx.host_helpers_ptr as *const Vec<Vec<u8>>) };
    let Some(seg) = segs.get(data_idx as usize) else { return -1; };
    let eb = elem_bytes as u64;
    let Some(byte_len) = (len as u64).checked_mul(eb) else { return -1; };
    let Some(end) = (src_off as u64).checked_add(byte_len) else { return -1; };
    if end > seg.len() as u64 { return -1; }
    let mut fields = Vec::with_capacity(if elem_bytes == 16 { len as usize * 2 } else { len as usize });
    let mut pos = src_off as usize;
    if elem_bytes == 16 {
        for _ in 0..(len as usize) {
            fields.push(i64::from_le_bytes(seg[pos..pos + 8].try_into().unwrap()));
            fields.push(i64::from_le_bytes(seg[pos + 8..pos + 16].try_into().unwrap()));
            pos += 16;
        }
    } else {
        for _ in 0..(len as usize) {
            fields.push(read_le_elem(seg, pos, elem_bytes as usize));
            pos += elem_bytes as usize;
        }
    }
    let rt = unsafe { &mut *(ctx.tables_ptr as *mut RuntimeTables) };
    rt.gc_heap.push(GcObject { type_idx, is_array: true, fields });
    (GC_REF_TAG | (rt.gc_heap.len() as u64)) as i64
}

pub extern "C" fn wasm_x32_array_new_elem(
    vmctx: *mut VMContext,
    type_idx: u32,
    elem_idx: u32,
    src_off: u32,
    len: u32,
) -> i64 {
    if vmctx.is_null() || len > 1_000_000 { return -1; }
    let ctx = unsafe { &*vmctx };
    if ctx.tables_ptr == 0 { return -1; }
    let rt = unsafe { &mut *(ctx.tables_ptr as *mut RuntimeTables) };
    let Some(elem) = rt.elem_segments.get(elem_idx as usize) else { return -1; };
    let Some(end) = (src_off as u64).checked_add(len as u64) else { return -1; };
    if end > elem.len() as u64 { return -1; }
    let s = src_off as usize;
    let n = len as usize;
    let fields: Vec<i64> = elem[s..s + n].to_vec();
    rt.gc_heap.push(GcObject { type_idx, is_array: true, fields });
    (GC_REF_TAG | (rt.gc_heap.len() as u64)) as i64
}

pub extern "C" fn wasm_x32_array_init_data(
    vmctx: *mut VMContext,
    dst_ref: i64,
    dst_idx: u32,
    packed_data_elem: u64,
    src_off: u32,
    len: u32,
) -> u32 {
    if vmctx.is_null() { return 0; }
    let ctx = unsafe { &*vmctx };
    if ctx.tables_ptr == 0 || ctx.host_helpers_ptr == 0 { return 0; }
    let Some(oid) = gc_obj_index(dst_ref) else { return 0; };
    let data_idx = (packed_data_elem & 0xFFFF_FFFF) as usize;
    let elem_bytes = (packed_data_elem >> 32) as usize;
    let segs = unsafe { &*(ctx.host_helpers_ptr as *const Vec<Vec<u8>>) };
    let Some(seg) = segs.get(data_idx) else { return 0; };
    let rt = unsafe { &mut *(ctx.tables_ptr as *mut RuntimeTables) };
    let Some(obj) = rt.gc_heap.get_mut(oid) else { return 0; };
    let Some(dst_end) = (dst_idx as u64).checked_add(len as u64) else { return 0; };
    let Some(byte_len) = (len as u64).checked_mul(elem_bytes as u64) else { return 0; };
    let Some(src_end) = (src_off as u64).checked_add(byte_len) else { return 0; };
    if elem_bytes == 16 {
        let Some(dst_words_end) = dst_end.checked_mul(2) else { return 0; };
        if dst_words_end > obj.fields.len() as u64 || src_end > seg.len() as u64 {
            return 0;
        }
        let mut pos = src_off as usize;
        let base = (dst_idx as usize) * 2;
        for i in 0..(len as usize) {
            obj.fields[base + i * 2] = i64::from_le_bytes(seg[pos..pos + 8].try_into().unwrap());
            obj.fields[base + i * 2 + 1] = i64::from_le_bytes(seg[pos + 8..pos + 16].try_into().unwrap());
            pos += 16;
        }
        return 1;
    }
    if dst_end > obj.fields.len() as u64 || src_end > seg.len() as u64 {
        return 0;
    }
    let mut pos = src_off as usize;
    for i in 0..(len as usize) {
        obj.fields[dst_idx as usize + i] = read_le_elem(seg, pos, elem_bytes);
        pos += elem_bytes;
    }
    1
}

pub extern "C" fn wasm_x32_array_init_elem(
    vmctx: *mut VMContext,
    dst_ref: i64,
    dst_idx: u32,
    elem_idx: u32,
    src_off: u32,
    len: u32,
) -> u32 {
    if vmctx.is_null() { return 0; }
    let ctx = unsafe { &*vmctx };
    if ctx.tables_ptr == 0 { return 0; }
    let Some(oid) = gc_obj_index(dst_ref) else { return 0; };
    let rt = unsafe { &mut *(ctx.tables_ptr as *mut RuntimeTables) };
    let (Some(dlen), Some(slen)) = (
        rt.gc_heap.get(oid).map(|o| o.fields.len()),
        rt.elem_segments.get(elem_idx as usize).map(|e| e.len()),
    ) else { return 0; };
    let Some(dst_end) = (dst_idx as u64).checked_add(len as u64) else { return 0; };
    let Some(src_end) = (src_off as u64).checked_add(len as u64) else { return 0; };
    if dst_end > dlen as u64 || src_end > slen as u64 {
        return 0;
    }
    let s = src_off as usize;
    let d = dst_idx as usize;
    let n = len as usize;
    let vals: Vec<i64> = rt.elem_segments[elem_idx as usize][s..s + n].to_vec();
    rt.gc_heap[oid].fields[d..d + n].copy_from_slice(&vals);
    1
}

pub extern "C" fn wasm_x32_array_copy(
    vmctx: *mut VMContext,
    dst_ref: i64,
    dst_idx: u32,
    src_ref: i64,
    src_idx: u32,
    len: u32,
) -> u32 {
    if vmctx.is_null() { return 0; }
    let ctx = unsafe { &*vmctx };
    if ctx.tables_ptr == 0 { return 0; }
    let Some(doid) = gc_obj_index(dst_ref) else { return 0; };
    let Some(soid) = gc_obj_index(src_ref) else { return 0; };
    let rt = unsafe { &mut *(ctx.tables_ptr as *mut RuntimeTables) };
    let (Some(dlen), Some(slen)) = (
        rt.gc_heap.get(doid).map(|o| o.fields.len()),
        rt.gc_heap.get(soid).map(|o| o.fields.len()),
    ) else { return 0; };
    if (dst_idx as u64) + (len as u64) > (dlen as u64) || (src_idx as u64) + (len as u64) > (slen as u64) {
        return 0;
    }
    let d = dst_idx as usize;
    let s = src_idx as usize;
    let n = len as usize;
    if doid == soid {
        rt.gc_heap[doid].fields.copy_within(s..s + n, d);
    } else {
        let tmp = rt.gc_heap[soid].fields[s..s + n].to_vec();
        rt.gc_heap[doid].fields[d..d + n].copy_from_slice(&tmp);
    }
    1
}

pub extern "C" fn wasm_x32_table_get(
    vmctx: *mut VMContext,
    table_idx: u32,
    idx: u32,
    out_val: *mut i64,
) -> u32 {
    if vmctx.is_null() || out_val.is_null() { return 0; }
    let ctx = unsafe { &*vmctx };
    if ctx.tables_ptr == 0 { return 0; }
    let rt = unsafe { &*(ctx.tables_ptr as *const RuntimeTables) };
    let Some(tbl) = rt.table_ref(table_idx as usize) else { return 0; };
    let Some(&v) = tbl.get(idx as usize) else { return 0; };
    unsafe { *out_val = v; }
    1
}

pub extern "C" fn wasm_x32_table_set(
    vmctx: *mut VMContext,
    table_idx: u32,
    idx: u32,
    val: i64,
) -> u32 {
    if vmctx.is_null() { return 0; }
    let ctx = unsafe { &*vmctx };
    if ctx.tables_ptr == 0 { return 0; }
    let rt = unsafe { &mut *(ctx.tables_ptr as *mut RuntimeTables) };
    let Some(tbl) = rt.table_mut(table_idx as usize) else { return 0; };
    let Some(slot) = tbl.get_mut(idx as usize) else { return 0; };
    *slot = val;
    1
}

pub extern "C" fn wasm_x32_table_size(vmctx: *mut VMContext, table_idx: u32) -> u32 {
    if vmctx.is_null() { return 0; }
    let ctx = unsafe { &*vmctx };
    if ctx.tables_ptr == 0 { return 0; }
    let rt = unsafe { &*(ctx.tables_ptr as *const RuntimeTables) };
    rt.table_ref(table_idx as usize).map(|t| t.len() as u32).unwrap_or(0)
}

pub extern "C" fn wasm_x32_table_grow(
    vmctx: *mut VMContext,
    table_idx: u32,
    init_val: i64,
    delta: u32,
) -> i64 {
    if vmctx.is_null() { return -1; }
    let ctx = unsafe { &*vmctx };
    if ctx.tables_ptr == 0 { return -1; }
    let rt = unsafe { &mut *(ctx.tables_ptr as *mut RuntimeTables) };
    let max_opt = rt.table_max.get(table_idx as usize).copied().flatten();
    let Some(tbl) = rt.table_mut(table_idx as usize) else { return -1; };
    let old_len = tbl.len() as u64;
    let new_len = match old_len.checked_add(delta as u64) {
        Some(n) => n,
        None => return -1,
    };
    if let Some(mx) = max_opt {
        if new_len > mx as u64 {
            return -1;
        }
    }
    if new_len > 1_000_000 {
        return -1;
    }
    tbl.resize(new_len as usize, init_val);
    old_len as i64
}

pub extern "C" fn wasm_x32_table_fill(
    vmctx: *mut VMContext,
    table_idx: u32,
    dst: u32,
    val: i64,
    len: u32,
) -> u32 {
    if vmctx.is_null() { return 0; }
    let ctx = unsafe { &*vmctx };
    if ctx.tables_ptr == 0 { return 0; }
    let rt = unsafe { &mut *(ctx.tables_ptr as *mut RuntimeTables) };
    let Some(tbl) = rt.table_mut(table_idx as usize) else { return 0; };
    if (dst as u64) + (len as u64) > (tbl.len() as u64) {
        return 0;
    }
    let d = dst as usize;
    let n = len as usize;
    tbl[d..d + n].fill(val);
    1
}

pub extern "C" fn wasm_x32_table_init(
    vmctx: *mut VMContext,
    elem_idx: u32,
    table_idx: u32,
    dst: u32,
    src: u32,
    len: u32,
) -> u32 {
    if vmctx.is_null() { return 0; }
    let ctx = unsafe { &*vmctx };
    if ctx.tables_ptr == 0 { return 0; }
    let rt = unsafe { &mut *(ctx.tables_ptr as *mut RuntimeTables) };
    let Some(elem) = rt.elem_segments.get(elem_idx as usize).cloned() else { return 0; };
    let Some(tbl) = rt.table_mut(table_idx as usize) else { return 0; };
    if (src as u64) + (len as u64) > (elem.len() as u64) || (dst as u64) + (len as u64) > (tbl.len() as u64) {
        return 0;
    }
    let s = src as usize;
    let d = dst as usize;
    let n = len as usize;
    tbl[d..d + n].copy_from_slice(&elem[s..s + n]);
    1
}

pub extern "C" fn wasm_x32_elem_drop(vmctx: *mut VMContext, elem_idx: u32) {
    if vmctx.is_null() { return; }
    let ctx = unsafe { &*vmctx };
    if ctx.tables_ptr == 0 { return; }
    let rt = unsafe { &mut *(ctx.tables_ptr as *mut RuntimeTables) };
    if let Some(elem) = rt.elem_segments.get_mut(elem_idx as usize) {
        elem.clear();
    }
}

pub extern "C" fn wasm_x32_table_copy(
    vmctx: *mut VMContext,
    dst_tbl: u32,
    src_tbl: u32,
    dst: u32,
    src: u32,
    len: u32,
) -> u32 {
    if vmctx.is_null() { return 0; }
    let ctx = unsafe { &*vmctx };
    if ctx.tables_ptr == 0 { return 0; }
    let rt = unsafe { &mut *(ctx.tables_ptr as *mut RuntimeTables) };
    let (Some(dt_len), Some(st_len)) = (
        rt.table_ref(dst_tbl as usize).map(|t| t.len()),
        rt.table_ref(src_tbl as usize).map(|t| t.len()),
    ) else { return 0; };
    if (dst as u64) + (len as u64) > (dt_len as u64) || (src as u64) + (len as u64) > (st_len as u64) {
        return 0;
    }
    let s = src as usize;
    let d = dst as usize;
    let n = len as usize;
    let tmp = rt.table_ref(src_tbl as usize).unwrap()[s..s + n].to_vec();
    rt.table_mut(dst_tbl as usize).unwrap()[d..d + n].copy_from_slice(&tmp);
    1
}

pub extern "C" fn wasm_x32_resolve_call_indirect(
    vmctx: *mut VMContext,
    table_idx: u32,
    expected_type_hash: u64,
    elem_idx: u32,
) -> usize {
    if vmctx.is_null() {
        return 0;
    }
    let ctx = unsafe { &*vmctx };
    if ctx.tables_ptr == 0 {
        return 0;
    }
    let rt = unsafe { &*(ctx.tables_ptr as *const RuntimeTables) };
    let Some(tbl) = rt.table_ref(table_idx as usize) else {
        return 0;
    };
    let Some(&raw_ref) = tbl.get(elem_idx as usize) else {
        return 0;
    };
    if raw_ref < 0 {
        return 0;
    }
    if ((raw_ref as u64) & CROSS_FUNC_TAG) != 0 {
        let id = ((raw_ref as u64) & !CROSS_FUNC_TAG) as usize;
        return TLS_CROSS_MOD_FUNCS.with(|v| {
            let v = v.borrow();
            match v.get(id) {
                Some(&(ptr, h)) if h == expected_type_hash => ptr,
                _ => 0,
            }
        });
    }
    if (raw_ref as u64) >= (rt.num_funcs as u64) {
        return 0;
    }
    let func_idx = raw_ref as u32;
    let mut matched = rt.func_type_hashes.get(func_idx as usize).copied() == Some(expected_type_hash);
    if !matched {
        if let Some(mut ti) = rt.func_type_indices.get(func_idx as usize).copied() {
            for _ in 0..64 {
                if rt.type_hashes.get(ti as usize).copied() == Some(expected_type_hash) {
                    matched = true;
                    break;
                }
                match rt.type_supers.get(ti as usize).copied().flatten() {
                    Some(sup) => ti = sup,
                    None => break,
                }
            }
        }
    }
    if !matched {
        return 0;
    }
    if rt.func_refs.is_null() {
        return 0;
    }
    unsafe { *rt.func_refs.add(func_idx as usize) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasm_x32_asm::{Assembler, Gpr};

    #[test]
    fn va_budget_enforces_cap_and_releases_on_drop() {
        static LOCAL_BUDGET: VaBudgetManager = VaBudgetManager::new(1024 * 1024);
        let r1 = LOCAL_BUDGET.try_reserve(600 * 1024).unwrap();
        assert!(LOCAL_BUDGET.try_reserve(600 * 1024).is_err());
        drop(r1);
        assert_eq!(LOCAL_BUDGET.used(), 0);
        let _r2 = LOCAL_BUDGET.try_reserve(900 * 1024).unwrap();
    }

    #[test]
    fn traps_recover_cleanly_from_sigsegv_sigfpe_sigill() {
        let mem = LinearMemory::new(1, Some(2)).unwrap();
        let tbl = SimdUtfHelperTable::resolve();
        let mut vmctx = VMContext::new(Some(&mem), core::ptr::null_mut(), &tbl);

        // 1. SIGILL via ud2
        let mut a1 = Assembler::new();
        a1.ud2(TrapCode::Unreachable);
        a1.ret();
        a1.finalize();
        let c1 = ExecutableCode::allocate_and_seal(&a1.code, &a1.traps, &a1.relocs).unwrap();
        let res1 = unsafe { invoke_jit_i64(c1.entry_ptr(), &mut vmctx, 0, 0) };
        assert_eq!(res1, Err(TrapCode::Unreachable));

        // 2. SIGFPE via idiv by 0
        let mut a2 = Assembler::new();
        a2.mov_ri32(Gpr::Rax, 42);
        a2.cdq();
        a2.xor_rr32(Gpr::Rcx, Gpr::Rcx);
        a2.idiv32(Gpr::Rcx);
        a2.ret();
        a2.finalize();
        let c2 = ExecutableCode::allocate_and_seal(&a2.code, &a2.traps, &a2.relocs).unwrap();
        let res2 = unsafe { invoke_jit_i64(c2.entry_ptr(), &mut vmctx, 0, 0) };
        assert_eq!(res2, Err(TrapCode::IntDivByZero));

        // 3. SIGSEGV on 64 KiB PROT_NONE micro-guard page (offset = 65536)
        let mut a3 = Assembler::new();
        a3.mov_ri32(Gpr::R11, 65536);
        a3.mov_rm32_idx(Gpr::Rax, Gpr::R14, Gpr::R11, 0);
        a3.ret();
        a3.finalize();
        let c3 = ExecutableCode::allocate_and_seal(&a3.code, &a3.traps, &a3.relocs).unwrap();
        let res3 = unsafe { invoke_jit_i64(c3.entry_ptr(), &mut vmctx, 0, 0) };
        assert_eq!(res3, Err(TrapCode::MemoryOob));
    }
}
