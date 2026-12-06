//! Sightglass `BenchApi` v1 engine (`cdylib`) for `wasm-x32`.
//!
//! Exports the 5 C ABI symbols required by `bytecodealliance/sightglass` (`sightglass-cli`):
//! - `wasm_bench_create`
//! - `wasm_bench_free`
//! - `wasm_bench_compile`
//! - `wasm_bench_instantiate`
//! - `wasm_bench_execute`
//!
//! Supports:
//! - Compilation, instantiation, and execution phase timing callbacks.
//! - In-Wasm `bench::start` / `bench::end` timing hooks wired directly to Sightglass timers.
//! - Deterministic `stdout` / `stderr` output capture for Sightglass `.stdout.expected` verification.
//! - Engine flag `poison-upper-bits` to benchmark & verify upper-32-bit poisoning differential mode.

use core::cell::Cell;
use core::ffi::c_void;
use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::slice;

use wasm_x32_baseline::{compile_function as compile_tier1, set_bench_hooks, CompileOptions, CompiledFunction};
use wasm_x32_opt::compile_function_tier2;
use wasm_x32_frontend::{parse_module, ExportKind, FuncIdx, ModuleInfo, ValType};
use wasm_x32_runtime::{invoke_jit_i64, LinearMemory, VMContext};
use wasm_x32_simdutf::SimdUtfHelperTable;

pub const WASM_BENCH_CONFIG_VERSION: u32 = 1;

/// Exact C ABI layout of `WasmBenchConfig` from `bytecodealliance/sightglass`
/// (`crates/recorder/src/bench_api.rs`).
#[repr(C)]
pub struct WasmBenchConfig {
    pub version: u32,
    pub size: usize,

    pub working_dir_ptr: *const u8,
    pub working_dir_len: usize,

    pub stdout_path_ptr: *const u8,
    pub stdout_path_len: usize,

    pub stderr_path_ptr: *const u8,
    pub stderr_path_len: usize,

    pub stdin_path_ptr: *const u8,
    pub stdin_path_len: usize,

    pub compilation_timer: *mut u8,
    pub compilation_start: extern "C" fn(*mut u8),
    pub compilation_end: extern "C" fn(*mut u8),

    pub instantiation_timer: *mut u8,
    pub instantiation_start: extern "C" fn(*mut u8),
    pub instantiation_end: extern "C" fn(*mut u8),

    pub execution_timer: *mut u8,
    pub execution_start: extern "C" fn(*mut u8),
    pub execution_end: extern "C" fn(*mut u8),

    pub execution_flags_ptr: *const u8,
    pub execution_flags_len: usize,

    pub cache: bool,
}

thread_local! {
    static ACTIVE_EXEC_TIMER: Cell<*mut u8> = const { Cell::new(core::ptr::null_mut()) };
    static ACTIVE_EXEC_START: Cell<Option<extern "C" fn(*mut u8)>> = const { Cell::new(None) };
    static ACTIVE_EXEC_END: Cell<Option<extern "C" fn(*mut u8)>> = const { Cell::new(None) };
    static ACTIVE_BENCH_START_CALLED: Cell<bool> = const { Cell::new(false) };
    static ACTIVE_BENCH_END_CALLED: Cell<bool> = const { Cell::new(false) };
}

extern "C" fn sightglass_exec_start_trampoline() {
    ACTIVE_BENCH_START_CALLED.with(|c| c.set(true));
    ACTIVE_EXEC_START.with(|f| {
        if let Some(cb) = f.get() {
            let timer = ACTIVE_EXEC_TIMER.with(|t| t.get());
            cb(timer);
        }
    });
}

extern "C" fn sightglass_exec_end_trampoline() {
    ACTIVE_BENCH_END_CALLED.with(|c| c.set(true));
    ACTIVE_EXEC_END.with(|f| {
        if let Some(cb) = f.get() {
            let timer = ACTIVE_EXEC_TIMER.with(|t| t.get());
            cb(timer);
        }
    });
}

struct BenchInstance {
    _memory: Option<LinearMemory>,
    _globals: Vec<i64>,
    _func_refs: Vec<usize>,
    _simdutf_table: Box<SimdUtfHelperTable>,
    vmctx: VMContext,
}

struct BenchState {
    stdout_path: Option<PathBuf>,
    stderr_path: Option<PathBuf>,
    compile_opts: CompileOptions,
    use_tier1_only: bool,

    compilation_timer: *mut u8,
    compilation_start: extern "C" fn(*mut u8),
    compilation_end: extern "C" fn(*mut u8),

    instantiation_timer: *mut u8,
    instantiation_start: extern "C" fn(*mut u8),
    instantiation_end: extern "C" fn(*mut u8),

    execution_timer: *mut u8,
    execution_start: extern "C" fn(*mut u8),
    execution_end: extern "C" fn(*mut u8),

    wasm_bytes: Vec<u8>,
    module: Option<ModuleInfo>,
    entry_func: Option<FuncIdx>,
    entry_result_type: Option<ValType>,
    compiled: Option<CompiledFunction>,
    compiled_all: Vec<CompiledFunction>,
    instance: Option<BenchInstance>,
}

unsafe fn read_opt_str(ptr: *const u8, len: usize) -> Option<String> {
    if ptr.is_null() || len == 0 {
        return None;
    }
    let bytes = slice::from_raw_parts(ptr, len);
    std::str::from_utf8(bytes).ok().map(|s| s.to_string())
}

fn find_entry_func(module: &ModuleInfo) -> Option<FuncIdx> {
    // Prefer `_start`, then `bench`, then `main`, then the first exported function.
    for preferred in ["_start", "bench", "main"] {
        for exp in &module.exports {
            if let ExportKind::Func(idx) = exp.kind {
                if module.name(exp.name) == preferred {
                    return Some(idx);
                }
            }
        }
    }
    for exp in &module.exports {
        if let ExportKind::Func(idx) = exp.kind {
            return Some(idx);
        }
    }
    module.start_func
}

#[no_mangle]
pub unsafe extern "C" fn wasm_bench_create(
    config: *const WasmBenchConfig,
    out_bench_ptr: *mut *mut c_void,
) -> i32 {
    if config.is_null() || out_bench_ptr.is_null() {
        return -1;
    }
    let cfg = &*config;
    if cfg.version != WASM_BENCH_CONFIG_VERSION || cfg.size < core::mem::size_of::<WasmBenchConfig>() {
        return -2;
    }

    let stdout_path = read_opt_str(cfg.stdout_path_ptr, cfg.stdout_path_len).map(PathBuf::from);
    let stderr_path = read_opt_str(cfg.stderr_path_ptr, cfg.stderr_path_len).map(PathBuf::from);
    let flags = read_opt_str(cfg.execution_flags_ptr, cfg.execution_flags_len).unwrap_or_default();
    let poison_upper_bits = flags.split_whitespace().any(|f| f == "poison-upper-bits" || f == "--poison-upper-bits");
    let use_tier1_only = flags.split_whitespace().any(|f| f == "tier1" || f == "--tier1");

    let state = Box::new(BenchState {
        stdout_path,
        stderr_path,
        compile_opts: CompileOptions { poison_upper_bits },
        use_tier1_only,
        compilation_timer: cfg.compilation_timer,
        compilation_start: cfg.compilation_start,
        compilation_end: cfg.compilation_end,
        instantiation_timer: cfg.instantiation_timer,
        instantiation_start: cfg.instantiation_start,
        instantiation_end: cfg.instantiation_end,
        execution_timer: cfg.execution_timer,
        execution_start: cfg.execution_start,
        execution_end: cfg.execution_end,
        wasm_bytes: Vec::new(),
        module: None,
        entry_func: None,
        entry_result_type: None,
        compiled: None,
        compiled_all: Vec::new(),
        instance: None,
    });

    *out_bench_ptr = Box::into_raw(state) as *mut c_void;
    0
}

#[no_mangle]
pub unsafe extern "C" fn wasm_bench_free(state: *const c_void) {
    if !state.is_null() {
        drop(Box::from_raw(state as *mut BenchState));
    }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_bench_compile(
    state: *const c_void,
    wasm_bytes: *const u8,
    wasm_bytes_len: usize,
) -> i32 {
    if state.is_null() || wasm_bytes.is_null() || wasm_bytes_len == 0 {
        return -1;
    }
    let st = &mut *(state as *mut BenchState);
    let bytes = slice::from_raw_parts(wasm_bytes, wasm_bytes_len);
    st.wasm_bytes.clear();
    st.wasm_bytes.extend_from_slice(bytes);

    (st.compilation_start)(st.compilation_timer);
    let module = match parse_module(&st.wasm_bytes) {
        Ok(m) => m,
        Err(e) => {
            (st.compilation_end)(st.compilation_timer);
            eprintln!("wasm-x32-sightglass: parse_module failed: {}", e);
            return -2;
        }
    };
    let entry_func = match find_entry_func(&module) {
        Some(f) => f,
        None => {
            (st.compilation_end)(st.compilation_timer);
            eprintln!("wasm-x32-sightglass: no exported entry function found");
            return -3;
        }
    };
    let entry_result_type = module
        .func_type_of(entry_func)
        .and_then(|ft| ft.results.first().copied());
    let mut compiled_all = Vec::with_capacity(module.bodies.len());
    for li in 0..module.bodies.len() {
        let fidx = FuncIdx(module.num_imported_funcs + li as u32);
        let cf = match if st.use_tier1_only {
            compile_tier1(&st.wasm_bytes, &module, fidx, st.compile_opts)
        } else {
            compile_function_tier2(&st.wasm_bytes, &module, fidx, st.compile_opts)
        } {
            Ok(c) => c,
            Err(e) => {
                (st.compilation_end)(st.compilation_timer);
                eprintln!("wasm-x32-sightglass: compile_function failed for {:?}: {}", fidx, e);
                return -4;
            }
        };
        compiled_all.push(cf);
    }
    let entry_local = match entry_func.0.checked_sub(module.num_imported_funcs) {
        Some(i) if (i as usize) < compiled_all.len() => i as usize,
        _ => {
            (st.compilation_end)(st.compilation_timer);
            eprintln!("wasm-x32-sightglass: entry function is imported");
            return -4;
        }
    };
    (st.compilation_end)(st.compilation_timer);

    st.module = Some(module);
    st.entry_func = Some(entry_func);
    st.entry_result_type = entry_result_type;
    st.compiled = None;
    st.compiled_all = compiled_all;
    // Keep entry index via st.entry_func; compiled_all[entry_local] holds executable code.
    let _ = entry_local;
    st.instance = None;
    0
}

#[no_mangle]
pub unsafe extern "C" fn wasm_bench_instantiate(state: *const c_void) -> i32 {
    if state.is_null() {
        return -1;
    }
    let st = &mut *(state as *mut BenchState);
    let module = match st.module.as_ref() {
        Some(m) => m,
        None => return -2,
    };

    (st.instantiation_start)(st.instantiation_timer);
    let mut memory = if let Some(plan) = module.memories.first() {
        match LinearMemory::new(plan.min_pages, plan.max_pages) {
            Ok(m) => Some(m),
            Err(e) => {
                (st.instantiation_end)(st.instantiation_timer);
                eprintln!("wasm-x32-sightglass: LinearMemory::new failed: {}", e);
                return -3;
            }
        }
    } else {
        None
    };

    // Initialize active data segments into linear memory.
    if let Some(mem) = memory.as_mut() {
        for seg in &module.data_segments {
            let start = seg.offset as usize;
            let len = seg.data_len as usize;
            let src_start = seg.data_offset as usize;
            if start.saturating_add(len) <= mem.len()
                && src_start.saturating_add(len) <= st.wasm_bytes.len()
            {
                mem.as_mut_slice()[start..start + len]
                    .copy_from_slice(&st.wasm_bytes[src_start..src_start + len]);
            }
        }
    }

    let mut globals: Vec<i64> = module.globals.iter().flat_map(|g| [g.init_i64, g.init_hi64]).collect();
    let globals_ptr = if globals.is_empty() {
        core::ptr::null_mut()
    } else {
        globals.as_mut_ptr()
    };
    let mut func_refs = vec![0usize; module.num_imported_funcs as usize + st.compiled_all.len()];
    for (li, cf) in st.compiled_all.iter().enumerate() {
        func_refs[module.num_imported_funcs as usize + li] = cf.code.entry_ptr();
    }
    let simdutf_table = Box::new(SimdUtfHelperTable::resolve());
    let mut vmctx = VMContext::new(memory.as_ref(), globals_ptr, &*simdutf_table);
    vmctx.func_refs_ptr = func_refs.as_ptr() as usize;
    (st.instantiation_end)(st.instantiation_timer);

    st.instance = Some(BenchInstance {
        _memory: memory,
        _globals: globals,
        _func_refs: func_refs,
        _simdutf_table: simdutf_table,
        vmctx,
    });
    0
}

#[no_mangle]
pub unsafe extern "C" fn wasm_bench_execute(state: *const c_void) -> i32 {
    if state.is_null() {
        return -1;
    }
    let st = &mut *(state as *mut BenchState);
    let entry_ptr = match (st.module.as_ref(), st.entry_func) {
        (Some(m), Some(ef)) => match ef.0.checked_sub(m.num_imported_funcs) {
            Some(li) => match st.compiled_all.get(li as usize) {
                Some(c) => c.code.entry_ptr(),
                None => return -2,
            },
            None => return -2,
        },
        _ => return -2,
    };
    let inst = match st.instance.as_mut() {
        Some(i) => i,
        None => return -3,
    };

    ACTIVE_EXEC_TIMER.with(|t| t.set(st.execution_timer));
    ACTIVE_EXEC_START.with(|f| f.set(Some(st.execution_start)));
    ACTIVE_EXEC_END.with(|f| f.set(Some(st.execution_end)));
    ACTIVE_BENCH_START_CALLED.with(|c| c.set(false));
    ACTIVE_BENCH_END_CALLED.with(|c| c.set(false));
    set_bench_hooks(
        Some(sightglass_exec_start_trampoline),
        Some(sightglass_exec_end_trampoline),
    );

    let res = invoke_jit_i64(entry_ptr, &mut inst.vmctx, 0, 0);

    set_bench_hooks(None, None);
    ACTIVE_EXEC_START.with(|f| f.set(None));
    ACTIVE_EXEC_END.with(|f| f.set(None));
    ACTIVE_EXEC_TIMER.with(|t| t.set(core::ptr::null_mut()));

    let start_called = ACTIVE_BENCH_START_CALLED.with(|c| c.get());
    let end_called = ACTIVE_BENCH_END_CALLED.with(|c| c.get());
    if !start_called {
        (st.execution_start)(st.execution_timer);
        (st.execution_end)(st.execution_timer);
    } else if !end_called {
        (st.execution_end)(st.execution_timer);
    }

    match res {
        Ok(val) => {
            if let Some(ref p) = st.stdout_path {
                if let Ok(mut f) = File::create(p) {
                    let _ = match st.entry_result_type {
                        Some(ValType::I32) => writeln!(f, "result={}", val as i32),
                        Some(ValType::I64) => writeln!(f, "result={}", val),
                        _ => Ok(()),
                    };
                }
            }
            if let Some(ref p) = st.stderr_path {
                let _ = File::create(p);
            }
            0
        }
        Err(trap) => {
            if let Some(ref p) = st.stderr_path {
                if let Ok(mut f) = File::create(p) {
                    let _ = writeln!(f, "trap: {:?}", trap);
                }
            }
            eprintln!("wasm-x32-sightglass: execution trapped: {:?}", trap);
            -4
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::{AtomicUsize, Ordering};
    use std::path::Path;

    struct TestTimers {
        comp_starts: AtomicUsize,
        comp_ends: AtomicUsize,
        inst_starts: AtomicUsize,
        inst_ends: AtomicUsize,
        exec_starts: AtomicUsize,
        exec_ends: AtomicUsize,
    }

    extern "C" fn on_comp_start(p: *mut u8) {
        unsafe { (*(p as *const TestTimers)).comp_starts.fetch_add(1, Ordering::SeqCst); }
    }
    extern "C" fn on_comp_end(p: *mut u8) {
        unsafe { (*(p as *const TestTimers)).comp_ends.fetch_add(1, Ordering::SeqCst); }
    }
    extern "C" fn on_inst_start(p: *mut u8) {
        unsafe { (*(p as *const TestTimers)).inst_starts.fetch_add(1, Ordering::SeqCst); }
    }
    extern "C" fn on_inst_end(p: *mut u8) {
        unsafe { (*(p as *const TestTimers)).inst_ends.fetch_add(1, Ordering::SeqCst); }
    }
    extern "C" fn on_exec_start(p: *mut u8) {
        unsafe { (*(p as *const TestTimers)).exec_starts.fetch_add(1, Ordering::SeqCst); }
    }
    extern "C" fn on_exec_end(p: *mut u8) {
        unsafe { (*(p as *const TestTimers)).exec_ends.fetch_add(1, Ordering::SeqCst); }
    }

    fn build_sum_bench_wasm(n: i32) -> Vec<u8> {
        fn uleb(mut v: u32, out: &mut Vec<u8>) {
            loop {
                let b = (v & 0x7F) as u8;
                v >>= 7;
                if v != 0 { out.push(b | 0x80); } else { out.push(b); break; }
            }
        }
        fn sleb(mut v: i32, out: &mut Vec<u8>) {
            loop {
                let b = (v & 0x7F) as u8;
                v >>= 7;
                if (v == 0 && (b & 0x40) == 0) || (v == -1 && (b & 0x40) != 0) {
                    out.push(b); break;
                }
                out.push(b | 0x80);
            }
        }
        fn sec(id: u8, payload: &[u8], out: &mut Vec<u8>) {
            out.push(id);
            uleb(payload.len() as u32, out);
            out.extend_from_slice(payload);
        }

        let mut body = vec![0x01, 0x02, 0x7F]; // 2 i32 locals
        body.extend_from_slice(&[0x10, 0x00]); // call bench::start
        body.extend_from_slice(&[0x02, 0x40, 0x03, 0x40]); // block, loop
        body.extend_from_slice(&[0x20, 0x00, 0x41]);
        sleb(n, &mut body);
        body.extend_from_slice(&[0x4F, 0x0D, 0x01]); // i >=u n -> br 1
        body.extend_from_slice(&[0x20, 0x01, 0x20, 0x00, 0x6A, 0x21, 0x01]); // acc += i
        body.extend_from_slice(&[0x20, 0x00, 0x41, 0x01, 0x6A, 0x21, 0x00]); // i += 1
        body.extend_from_slice(&[0x0C, 0x00, 0x0B, 0x0B]); // br 0, end, end
        body.extend_from_slice(&[0x10, 0x01]); // call bench::end
        body.extend_from_slice(&[0x20, 0x01, 0x0B]); // return acc

        let mut w = vec![0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00];
        sec(1, &[0x02, 0x60, 0x00, 0x00, 0x60, 0x00, 0x01, 0x7F], &mut w);
        let mut imp = vec![0x02];
        imp.extend_from_slice(&[5, b'b', b'e', b'n', b'c', b'h', 5, b's', b't', b'a', b'r', b't', 0, 0]);
        imp.extend_from_slice(&[5, b'b', b'e', b'n', b'c', b'h', 3, b'e', b'n', b'd', 0, 0]);
        sec(2, &imp, &mut w);
        sec(3, &[0x01, 0x01], &mut w);
        let mut exp = vec![0x01];
        exp.extend_from_slice(&[6, b'_', b's', b't', b'a', b'r', b't', 0, 2]);
        sec(7, &exp, &mut w);
        let mut code = vec![0x01];
        uleb(body.len() as u32, &mut code);
        code.extend_from_slice(&body);
        sec(10, &code, &mut w);
        w
    }

    #[test]
    fn sightglass_bench_api_lifecycle_and_verification() {
        let timers = TestTimers {
            comp_starts: AtomicUsize::new(0),
            comp_ends: AtomicUsize::new(0),
            inst_starts: AtomicUsize::new(0),
            inst_ends: AtomicUsize::new(0),
            exec_starts: AtomicUsize::new(0),
            exec_ends: AtomicUsize::new(0),
        };
        let tptr = &timers as *const TestTimers as *mut u8;
        let stdout_path = format!("/tmp/wasm-x32-sightglass-test-{}.stdout", std::process::id());
        let stderr_path = format!("/tmp/wasm-x32-sightglass-test-{}.stderr", std::process::id());
        let flags = "poison-upper-bits";

        let cfg = WasmBenchConfig {
            version: WASM_BENCH_CONFIG_VERSION,
            size: core::mem::size_of::<WasmBenchConfig>(),
            working_dir_ptr: core::ptr::null(),
            working_dir_len: 0,
            stdout_path_ptr: stdout_path.as_ptr(),
            stdout_path_len: stdout_path.len(),
            stderr_path_ptr: stderr_path.as_ptr(),
            stderr_path_len: stderr_path.len(),
            stdin_path_ptr: core::ptr::null(),
            stdin_path_len: 0,
            compilation_timer: tptr,
            compilation_start: on_comp_start,
            compilation_end: on_comp_end,
            instantiation_timer: tptr,
            instantiation_start: on_inst_start,
            instantiation_end: on_inst_end,
            execution_timer: tptr,
            execution_start: on_exec_start,
            execution_end: on_exec_end,
            execution_flags_ptr: flags.as_ptr(),
            execution_flags_len: flags.len(),
            cache: false,
        };

        let wasm = build_sum_bench_wasm(10_000);
        unsafe {
            let mut engine: *mut c_void = core::ptr::null_mut();
            assert_eq!(wasm_bench_create(&cfg, &mut engine), 0);
            assert!(!engine.is_null());
            assert_eq!(wasm_bench_compile(engine, wasm.as_ptr(), wasm.len()), 0);
            assert_eq!(wasm_bench_instantiate(engine), 0);
            assert_eq!(wasm_bench_execute(engine), 0);
            wasm_bench_free(engine);
        }

        assert_eq!(timers.comp_starts.load(Ordering::SeqCst), 1);
        assert_eq!(timers.comp_ends.load(Ordering::SeqCst), 1);
        assert_eq!(timers.inst_starts.load(Ordering::SeqCst), 1);
        assert_eq!(timers.inst_ends.load(Ordering::SeqCst), 1);
        assert_eq!(timers.exec_starts.load(Ordering::SeqCst), 1);
        assert_eq!(timers.exec_ends.load(Ordering::SeqCst), 1);

        let got = std::fs::read_to_string(&stdout_path).unwrap();
        assert_eq!(got.trim(), "result=49995000");
        let _ = std::fs::remove_file(&stdout_path);
        let _ = std::fs::remove_file(&stderr_path);
    }

    #[test]
    fn sightglass_corpus_frontend_parse_check() {
        // If benchmarks/sightglass/*.wasm have been generated, verify every module
        // compiles, executes, and matches its `.stdout.expected` file.
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../benchmarks/sightglass");
        if let Ok(entries) = std::fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.extension().and_then(|s| s.to_str()) != Some("wasm") {
                    continue;
                }
                let bytes = std::fs::read(&p).unwrap();
                let m = parse_module(&bytes).unwrap_or_else(|e| panic!("parse {:?}: {}", p, e));
                let entry_fn = find_entry_func(&m).unwrap();
                let exp_path = p.with_extension("stdout.expected");
                let expected = if exp_path.exists() {
                    Some(std::fs::read_to_string(&exp_path).unwrap())
                } else {
                    None
                };
                for (tier_name, use_t1) in [("tier1-poison", true), ("tier2", false)] {
                    let mut all_cf = Vec::with_capacity(m.bodies.len());
                    for li in 0..m.bodies.len() {
                        let fi = FuncIdx(m.num_imported_funcs + li as u32);
                        let cf = if use_t1 {
                            compile_tier1(&bytes, &m, fi, CompileOptions { poison_upper_bits: true })
                        } else {
                            compile_function_tier2(&bytes, &m, fi, CompileOptions::default())
                        }.unwrap_or_else(|e| panic!("compile {} {:?} {:?}: {}", tier_name, fi, p, e));
                        all_cf.push(cf);
                    }
                    let mut func_refs = vec![0usize; m.num_imported_funcs as usize + all_cf.len()];
                    for (li, cf) in all_cf.iter().enumerate() {
                        func_refs[m.num_imported_funcs as usize + li] = cf.code.entry_ptr();
                    }
                    let mem = m.memories.first().map(|mp| LinearMemory::new(mp.min_pages, mp.max_pages).unwrap());
                    let tbl = SimdUtfHelperTable::resolve();
                    let mut vmctx = VMContext::new(mem.as_ref(), core::ptr::null_mut(), &tbl);
                    vmctx.func_refs_ptr = func_refs.as_ptr() as usize;
                    let entry_ptr = func_refs[entry_fn.0 as usize];
                    let val = unsafe { invoke_jit_i64(entry_ptr, &mut vmctx, 0, 0) }
                        .unwrap_or_else(|t| panic!("exec {} {:?}: {:?}", tier_name, p, t));
                    if let Some(ref exp) = expected {
                        assert_eq!(format!("result={}", val as i32), exp.trim(), "{} mismatch for {:?}", tier_name, p);
                    }
                }
            }
        }
    }
}
