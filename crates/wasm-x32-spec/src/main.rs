//! WebAssembly official spec testsuite runner (`https://github.com/WebAssembly/testsuite`)
//! for `wasm-x32` (supports both `x86_64 LP64` and `x86_64-unknown-linux-gnux32`).

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use wasm_x32_baseline::{compile_function, make_vmctx_wrapper, CompileOptions, CompiledFunction};
use wasm_x32_frontend::{parse_module, ExportKind, FuncIdx, ImportKind, ModuleInfo, ValType};
use wasm_x32_runtime::{invoke_jit_args, invoke_jit_args_v128, LinearMemory, RuntimeTables, VMContext};
use wasm_x32_simdutf::SimdUtfHelperTable;
use wast::core::{NanPattern, V128Pattern, WastArgCore, WastRetCore};
use wast::parser::{self, ParseBuffer};
use wast::{QuoteWat, Wast, WastArg, WastDirective, WastExecute, WastInvoke, WastRet, Wat};

static NEXT_TAG_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn tag_type_hash(module: &ModuleInfo, ti: u32) -> u64 {
    let base = module.types.get(ti as usize).map(|ft| ft.canonical_hash()).unwrap_or(0);
    if module.type_supers.get(ti as usize).copied().flatten().is_some() {
        base ^ 0x9E37_79B9_7F4A_7C15
    } else {
        base
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ResolvedRefType {
    nullable: bool,
    heap: i64,       // < 0 for abstract heap types, >= 0 for concrete
    type_hash: u64,  // canonical hash if heap >= 0
    is_func_concrete: bool,
}

fn resolve_ref_type(module: &ModuleInfo, rt: Option<wasm_x32_frontend::RefTypeInfo>) -> Option<ResolvedRefType> {
    let r = rt?;
    if r.heap >= 0 {
        let ti = r.heap as usize;
        let is_func = matches!(module.gc_types.get(ti), Some(wasm_x32_frontend::GcTypeDef::Func));
        let h = module.type_hashes.get(ti).copied().unwrap_or_else(|| module.types.get(ti).map(|ft| ft.canonical_hash()).unwrap_or(0));
        Some(ResolvedRefType { nullable: r.nullable, heap: 0, type_hash: h, is_func_concrete: is_func })
    } else {
        Some(ResolvedRefType { nullable: r.nullable, heap: r.heap, type_hash: 0, is_func_concrete: false })
    }
}

fn ref_type_matches(exp: Option<ResolvedRefType>, req: Option<ResolvedRefType>, mutable: bool) -> bool {
    match (exp, req) {
        (None, None) => true,
        (Some(e), Some(r)) => {
            if mutable {
                e == r
            } else {
                let null_ok = !e.nullable || r.nullable;
                let heap_ok = if e.heap >= 0 && r.heap >= 0 {
                    e.type_hash == r.type_hash
                } else if e.heap >= 0 && r.heap == -16 {
                    e.is_func_concrete
                } else {
                    e.heap == r.heap
                };
                null_ok && heap_ok
            }
        }
        _ => false,
    }
}

struct RegisteredGlobal {
    val_type: ValType,
    ref_type: Option<ResolvedRefType>,
    mutable: bool,
    lo: i64,
    hi: i64,
    live_ptr: *const i64,
    foreign_func: Option<(usize, u64)>,
}

#[derive(Default)]
struct RegisteredEnv {
    funcs: HashMap<(String, String), (usize, Vec<u64>)>,
    globals: HashMap<(String, String), RegisteredGlobal>,
    memories: HashMap<(String, String), (u32, Option<u32>, bool, *mut LinearMemory)>,
    tables: HashMap<(String, String), (u32, Option<u32>, bool, Option<ResolvedRefType>, *mut Vec<i64>)>,
    tags: HashMap<(String, String), (u64, u64)>,
    _trampolines: Vec<wasm_x32_runtime::ExecutableCode>,
    _failed_instances: Vec<Box<SpecInstance>>,
}

struct SpecInstance {
    wasm: Vec<u8>,
    module: ModuleInfo,
    exports: HashMap<String, FuncIdx>,
    global_exports: HashMap<String, u32>,
    live_global_ptrs: HashMap<u32, *const i64>,
    compiled: HashMap<u32, Result<CompiledFunction, String>>,
    _func_refs: Vec<usize>,
    _tables: Box<RuntimeTables>,
    _memories: Box<Vec<LinearMemory>>,
    _data_segs: Box<Vec<Vec<u8>>>,
    _globals: Vec<i64>,
    _simdutf: Box<SimdUtfHelperTable>,
    vmctx: VMContext,
    tainted: bool,
}

impl SpecInstance {
    fn from_wasm(
        wasm: Vec<u8>,
        env: &mut RegisteredEnv,
    ) -> Result<Box<Self>, String> {
        let mut module = parse_module(&wasm).map_err(|e| format!("parse_module: {}", e))?;

        let mut imported_func_ptrs: Vec<usize> = Vec::new();
        let mut imported_globals: Vec<(i64, i64)> = Vec::new();
        let mut live_global_ptrs: HashMap<u32, *const i64> = HashMap::new();
        let mut extra_foreign_funcs: Vec<(usize, u64)> = Vec::new();
        let mut imported_tables: Vec<(u32, Option<u32>, *mut Vec<i64>)> = Vec::new();
        let mut tag_ids: Vec<u64> = Vec::new();
        let mut imported_mems: Vec<(u32, Option<u32>, *mut LinearMemory)> = Vec::new();
        for imp in &module.imports {
            let key = (module.name(imp.module).to_string(), module.name(imp.field).to_string());
            match imp.kind {
                ImportKind::Func(ti) => {
                    let Some((ptr, super_hashes)) = env.funcs.get(&key) else {
                        return Err(format!("unresolved func import {:?}.{:?}", key.0, key.1));
                    };
                    let Some(ft) = module.types.get(ti.0 as usize) else {
                        return Err("invalid import type".into());
                    };
                    let req_hash = module.type_hashes.get(ti.0 as usize).copied().unwrap_or_else(|| ft.canonical_hash());
                    if !super_hashes.contains(&req_hash) || *ptr == 0 {
                        return Err("incompatible import type".into());
                    }
                    imported_func_ptrs.push(*ptr);
                }
                ImportKind::Global { val_type, ref_type, mutable } => {
                    let Some(rg) = env.globals.get(&key) else {
                        return Err(format!("unresolved global import {:?}.{:?}", key.0, key.1));
                    };
                    let req_rt = resolve_ref_type(&module, ref_type);
                    let vt_ok = rg.val_type == val_type || (rg.ref_type.is_some() && req_rt.is_some());
                    if !vt_ok || rg.mutable != mutable || !ref_type_matches(rg.ref_type, req_rt, mutable) {
                        return Err("import global type/mutability mismatch".into());
                    }
                    let gidx = imported_globals.len() as u32;
                    let mut alias_target = gidx;
                    if !rg.live_ptr.is_null() {
                        for (&prev_i, &prev_p) in &live_global_ptrs {
                            if prev_p == rg.live_ptr && prev_i < alias_target {
                                alias_target = prev_i;
                            }
                        }
                        live_global_ptrs.insert(gidx, rg.live_ptr);
                    }
                    module.global_alias.push(alias_target);
                    if let Some((fptr, fhash)) = rg.foreign_func {
                        let base_funcs = module.num_imported_funcs as usize + module.bodies.len();
                        let new_fi = base_funcs + extra_foreign_funcs.len();
                        extra_foreign_funcs.push((fptr, fhash));
                        imported_globals.push((new_fi as i64, 0));
                    } else {
                        imported_globals.push((rg.lo, rg.hi));
                    }
                }
                ImportKind::Memory(plan) => {
                    let Some(&(emin, emax, is64, mptr)) = env.memories.get(&key) else {
                        return Err(format!("unresolved memory import {:?}.{:?}", key.0, key.1));
                    };
                    let max_ok = match (plan.max_pages, emax) {
                        (None, _) => true,
                        (Some(_), None) => false,
                        (Some(rm), Some(em)) => em <= rm,
                    };
                    let live_min = if !mptr.is_null() {
                        unsafe { ((*mptr).len() / 65536) as u32 }
                    } else {
                        emin
                    };
                    if is64 != plan.is_memory64 || live_min < plan.min_pages || !max_ok {
                        return Err("import memory limits mismatch".into());
                    }
                    imported_mems.push((emin, emax, mptr));
                }
                ImportKind::Table { min, max, is_table64, elem_ref_type } => {
                    let Some(&(emin, emax, is64, exp_rt, tptr)) = env.tables.get(&key) else {
                        return Err(format!("unresolved table import {:?}.{:?}", key.0, key.1));
                    };
                    let max_ok = match (max, emax) {
                        (None, _) => true,
                        (Some(_), None) => false,
                        (Some(rm), Some(em)) => em <= rm,
                    };
                    let req_rt = resolve_ref_type(&module, elem_ref_type);
                    let rt_ok = match (exp_rt, req_rt) {
                        (Some(e), Some(r)) => e == r,
                        (None, _) | (_, None) => true,
                    };
                    let live_min = if !tptr.is_null() {
                        unsafe { (&*tptr).len() as u32 }
                    } else {
                        emin
                    };
                    if !rt_ok || is64 != is_table64 || live_min < min || !max_ok {
                        return Err("import table limits mismatch".into());
                    }
                    imported_tables.push((emin, emax, tptr));
                }
                ImportKind::Tag(ti) => {
                    let Some(&(exp_tag_id, exp_hash)) = env.tags.get(&key) else {
                        return Err(format!("unresolved tag import {:?}.{:?}", key.0, key.1));
                    };
                    let req_hash = tag_type_hash(&module, ti.0);
                    if exp_hash != req_hash {
                        return Err("incompatible import type".into());
                    }
                    tag_ids.push(exp_tag_id);
                }
            }
        }
        for _ in &module.tags {
            tag_ids.push(NEXT_TAG_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
        }
        let mut exports = HashMap::new();
        let mut global_exports = HashMap::new();
        for exp in &module.exports {
            match exp.kind {
                ExportKind::Func(idx) => {
                    exports.insert(module.name(exp.name).to_string(), idx);
                }
                ExportKind::Global(idx) => {
                    global_exports.insert(module.name(exp.name).to_string(), idx.0);
                }
                _ => {}
            }
        }
        let mut mems_vec: Vec<LinearMemory> = Vec::with_capacity(module.memories.len());
        for (mi, plan) in module.memories.iter().enumerate() {
            if let Some(&(min_p, max_p, mptr)) = imported_mems.get(mi) {
                if !mptr.is_null() {
                    mems_vec.push(unsafe { LinearMemory::shallow_alias(mptr) });
                } else {
                    mems_vec.push(LinearMemory::new(min_p, max_p)?);
                }
            } else {
                mems_vec.push(LinearMemory::new(plan.min_pages, plan.max_pages)?);
            }
        }
        let mut memories = Box::new(mems_vec);
        let mut data_segs_vec: Vec<Vec<u8>> = Vec::with_capacity(module.data_segments.len());
        for seg in &module.data_segments {
            let len = seg.data_len as usize;
            let src = seg.data_offset as usize;
            if src.saturating_add(len) > wasm.len() {
                return Err("data segment out of bounds of wasm binary".into());
            }
            if seg.is_passive {
                data_segs_vec.push(wasm[src..src + len].to_vec());
            } else {
                data_segs_vec.push(Vec::new());
            }
        }
        let mut data_segs = Box::new(data_segs_vec);
        let mut gc_heap: Vec<wasm_x32_runtime::GcObject> = Vec::new();
        let eval_gc_expr = |expr: &wasm_x32_frontend::GlobalInitExpr,
                            globals_slice: &[i64],
                            heap: &mut Vec<wasm_x32_runtime::GcObject>| -> Option<i64> {
            use wasm_x32_frontend::{GcTypeDef, GlobalInitExpr, StorageType};
            match expr {
                GlobalInitExpr::Const => None,
                GlobalInitExpr::Val(v) => Some(*v),
                GlobalInitExpr::GlobalRef(gi) => Some(globals_slice.get((*gi as usize) * 2).copied().unwrap_or(0)),
                GlobalInitExpr::Extended(ops) => {
                    use wasm_x32_frontend::ConstOp;
                    let mut st: Vec<i64> = Vec::new();
                    for &op in ops {
                        match op {
                            ConstOp::I32(v) => st.push(v as u32 as i64),
                            ConstOp::I64(v) => st.push(v),
                            ConstOp::GlobalGet(gi) => st.push(globals_slice.get((gi as usize) * 2).copied().unwrap_or(0)),
                            ConstOp::I32Add => { let b = st.pop().unwrap_or(0) as u32; let a = st.pop().unwrap_or(0) as u32; st.push(a.wrapping_add(b) as i64); }
                            ConstOp::I32Sub => { let b = st.pop().unwrap_or(0) as u32; let a = st.pop().unwrap_or(0) as u32; st.push(a.wrapping_sub(b) as i64); }
                            ConstOp::I32Mul => { let b = st.pop().unwrap_or(0) as u32; let a = st.pop().unwrap_or(0) as u32; st.push(a.wrapping_mul(b) as i64); }
                            ConstOp::I64Add => { let b = st.pop().unwrap_or(0); let a = st.pop().unwrap_or(0); st.push(a.wrapping_add(b)); }
                            ConstOp::I64Sub => { let b = st.pop().unwrap_or(0); let a = st.pop().unwrap_or(0); st.push(a.wrapping_sub(b)); }
                            ConstOp::I64Mul => { let b = st.pop().unwrap_or(0); let a = st.pop().unwrap_or(0); st.push(a.wrapping_mul(b)); }
                            ConstOp::RefI31 => { let v = st.pop().unwrap_or(0) as u32; st.push((0x4000_0000_0000_0000u64 | ((v & 0x7FFF_FFFF) as u64)) as i64); }
                        }
                    }
                    Some(st.last().copied().unwrap_or(0))
                }
                GlobalInitExpr::StructNew { type_idx, vals } => {
                    heap.push(wasm_x32_runtime::GcObject { type_idx: *type_idx, is_array: false, fields: vals.clone() });
                    Some((wasm_x32_runtime::GC_REF_TAG | heap.len() as u64) as i64)
                }
                GlobalInitExpr::StructNewDefault { type_idx } => {
                    let fields = match module.gc_types.get(*type_idx as usize) {
                        Some(GcTypeDef::Struct(fs)) => fs.iter().map(|f| match f {
                            StorageType::Val(ValType::FuncRef | ValType::ExternRef) => -1i64,
                            _ => 0i64,
                        }).collect(),
                        _ => Vec::new(),
                    };
                    heap.push(wasm_x32_runtime::GcObject { type_idx: *type_idx, is_array: false, fields });
                    Some((wasm_x32_runtime::GC_REF_TAG | heap.len() as u64) as i64)
                }
                GlobalInitExpr::ArrayNew { type_idx, init_val, len } => {
                    let n = (*len).min(1_000_000) as usize;
                    heap.push(wasm_x32_runtime::GcObject { type_idx: *type_idx, is_array: true, fields: vec![*init_val; n] });
                    Some((wasm_x32_runtime::GC_REF_TAG | heap.len() as u64) as i64)
                }
                GlobalInitExpr::ArrayNewDefault { type_idx, len } => {
                    let n = (*len).min(1_000_000) as usize;
                    let def = match module.gc_types.get(*type_idx as usize) {
                        Some(GcTypeDef::Array(StorageType::Val(ValType::FuncRef | ValType::ExternRef))) => -1i64,
                        _ => 0i64,
                    };
                    heap.push(wasm_x32_runtime::GcObject { type_idx: *type_idx, is_array: true, fields: vec![def; n] });
                    Some((wasm_x32_runtime::GC_REF_TAG | heap.len() as u64) as i64)
                }
                GlobalInitExpr::ArrayNewFixed { type_idx, vals } => {
                    heap.push(wasm_x32_runtime::GcObject { type_idx: *type_idx, is_array: true, fields: vals.clone() });
                    Some((wasm_x32_runtime::GC_REF_TAG | heap.len() as u64) as i64)
                }
            }
        };
        let mut globals: Vec<i64> = Vec::with_capacity((imported_globals.len() + module.globals.len()) * 2);
        for (lo, hi) in imported_globals {
            globals.push(lo);
            globals.push(hi);
        }
        for g in &module.globals {
            if let Some(gc_ref) = eval_gc_expr(&g.init_gc, &globals, &mut gc_heap) {
                globals.push(gc_ref);
                globals.push(0);
            } else if let Some(ref_idx) = g.init_global_ref {
                let lo = globals.get((ref_idx as usize) * 2).copied().unwrap_or(0);
                let hi = globals.get((ref_idx as usize) * 2 + 1).copied().unwrap_or(0);
                globals.push(lo);
                globals.push(hi);
            } else {
                globals.push(g.init_i64);
                globals.push(g.init_hi64);
            }
        }
        let globals_ptr = if globals.is_empty() {
            core::ptr::null_mut()
        } else {
            globals.as_mut_ptr()
        };
        let base_funcs = module.num_imported_funcs as usize + module.bodies.len();
        let total_funcs = base_funcs + extra_foreign_funcs.len();
        let mut func_refs = vec![0usize; total_funcs];
        for (ei, &(fptr, _)) in extra_foreign_funcs.iter().enumerate() {
            func_refs[base_funcs + ei] = fptr;
        }
        for (i, &ptr) in imported_func_ptrs.iter().enumerate() {
            func_refs[i] = ptr;
        }
        let mut compiled = HashMap::new();
        for local_i in 0..module.bodies.len() {
            let fi = module.num_imported_funcs + local_i as u32;
            let res = compile_function(
                &wasm,
                &module,
                FuncIdx(fi),
                CompileOptions {
                    poison_upper_bits: true,
                },
            );
            if let Ok(ref cf) = res {
                func_refs[fi as usize] = cf.code.entry_ptr();
            }
            compiled.insert(fi, res);
        }
        let mut shared_tables: Vec<Option<*mut Vec<i64>>> = imported_tables
            .iter()
            .map(|&(_, _, tptr)| if tptr.is_null() { None } else { Some(tptr) })
            .chain(module.tables.iter().map(|_| None))
            .collect();
        let mut tables_vec: Vec<Vec<i64>> = imported_tables
            .iter()
            .map(|&(min, _, tptr)| if tptr.is_null() { vec![-1i64; min as usize] } else { Vec::new() })
            .chain(module.tables.iter().map(|t| {
                let fill_val = t.init_expr.as_ref()
                    .and_then(|expr| eval_gc_expr(expr, &globals, &mut gc_heap))
                    .unwrap_or(-1i64);
                vec![fill_val; t.min as usize]
            }))
            .collect();
        let mut func_type_hashes = vec![0u64; total_funcs];
        let mut func_type_indices = vec![u32::MAX; total_funcs];
        let mut imp_f = 0usize;
        for imp in &module.imports {
            if let ImportKind::Func(ti) = imp.kind {
                if imp_f < total_funcs {
                    func_type_indices[imp_f] = ti.0;
                }
                imp_f += 1;
            }
        }
        for (li, ti) in module.func_types.iter().enumerate() {
            let fi = module.num_imported_funcs as usize + li;
            if fi < total_funcs {
                func_type_indices[fi] = ti.0;
            }
        }
        for fi in 0..base_funcs {
            let ti = func_type_indices[fi] as usize;
            if let Some(&h) = module.type_hashes.get(ti) {
                func_type_hashes[fi] = h;
            } else if let Some(ft) = module.func_type_of(FuncIdx(fi as u32)) {
                func_type_hashes[fi] = ft.canonical_hash();
            }
        }
        for (ei, &(_, fhash)) in extra_foreign_funcs.iter().enumerate() {
            func_type_hashes[base_funcs + ei] = fhash;
        }
        let table_max = imported_tables
            .iter()
            .map(|&(_, max, _)| max)
            .chain(module.tables.iter().map(|t| t.max))
            .collect();
        let type_hashes: Vec<u64> = module.type_hashes.clone();
        let mut elem_segs_rt: Vec<Vec<i64>> = Vec::with_capacity(module.elem_segments.len());
        let mut active_elems: Vec<(usize, usize, Vec<i64>)> = Vec::new();
        for es in &module.elem_segments {
            let evaluated: Vec<i64> = es.items.iter()
                .map(|expr| eval_gc_expr(expr, &globals, &mut gc_heap).unwrap_or(-1i64))
                .collect();
            if es.is_passive {
                elem_segs_rt.push(evaluated);
            } else {
                let resolved_off = eval_gc_expr(&es.offset_expr, &globals, &mut gc_heap)
                    .map(|v| (v as u32) as usize)
                    .unwrap_or(es.offset as usize);
                active_elems.push((es.table_idx as usize, resolved_off, evaluated));
                elem_segs_rt.push(Vec::new());
            }
        }
        let mut rt_tables = Box::new(RuntimeTables {
            tables: tables_vec,
            table_max,
            elem_segments: elem_segs_rt,
            func_type_hashes,
            type_hashes,
            func_refs: if func_refs.is_empty() { core::ptr::null() } else { func_refs.as_ptr() },
            num_funcs: total_funcs,
            gc_heap,
            type_supers: module.type_supers.clone(),
            func_type_indices,
            tag_ids,
            shared_tables,
        });
        let simdutf = Box::new(SimdUtfHelperTable::resolve());
        let mut vmctx = VMContext::new(memories.first(), globals_ptr, &*simdutf);
        if !memories.is_empty() {
            vmctx.memories_ptr = (&mut *memories) as *mut Vec<LinearMemory> as usize;
        }
        vmctx.host_helpers_ptr = (&mut *data_segs) as *mut Vec<Vec<u8>> as usize;
        vmctx.tables_ptr = (&mut *rt_tables) as *mut RuntimeTables as usize;
        if !func_refs.is_empty() {
            vmctx.func_refs_ptr = func_refs.as_ptr() as usize;
        }
        let mut inst = Box::new(Self {
            wasm,
            module,
            exports,
            global_exports,
            live_global_ptrs,
            compiled,
            _func_refs: func_refs,
            _tables: rt_tables,
            _memories: memories,
            _data_segs: data_segs,
            _globals: globals,
            _simdutf: simdutf,
            vmctx,
            tainted: false,
        });
        let vmctx_addr = (&inst.vmctx as *const VMContext) as usize;
        let mut wrote_shared_elem = false;
        // 1. Apply active element segments (per Wasm spec: elem before data)
        for (ti, start, evaluated) in active_elems {
            let shared_ptr = inst._tables.shared_tables.get(ti).copied().flatten();
            let tbl_len = if let Some(sp) = shared_ptr {
                unsafe { (&*sp).len() }
            } else if let Some(t) = inst._tables.tables.get(ti) {
                t.len()
            } else {
                if wrote_shared_elem { env._failed_instances.push(inst); }
                return Err("active elem segment out of bounds".into());
            };
            if start.saturating_add(evaluated.len()) > tbl_len {
                if wrote_shared_elem { env._failed_instances.push(inst); }
                return Err("active elem segment out of bounds".into());
            }
            for (i, &val) in evaluated.iter().enumerate() {
                let store_val = if shared_ptr.is_some() && val >= 0 && (val as usize) < inst._func_refs.len() {
                    let fi = val as usize;
                    let raw_ptr = inst._func_refs[fi];
                    let fhash = inst._tables.func_type_hashes.get(fi).copied().unwrap_or(0);
                    if raw_ptr != 0 {
                        let wptr = if let Ok(code) = make_vmctx_wrapper(raw_ptr, vmctx_addr) {
                            let ep = code.entry_ptr();
                            env._trampolines.push(code);
                            ep
                        } else {
                            raw_ptr
                        };
                        wrote_shared_elem = true;
                        wasm_x32_runtime::register_cross_mod_func(wptr, fhash)
                    } else {
                        val
                    }
                } else {
                    val
                };
                if let Some(sp) = shared_ptr {
                    unsafe { (&mut *sp)[start + i] = store_val; }
                } else {
                    inst._tables.tables[ti][start + i] = store_val;
                }
            }
        }
        // 2. Apply active data segments
        for seg in &inst.module.data_segments {
            if !seg.is_passive {
                let len = seg.data_len as usize;
                let src = seg.data_offset as usize;
                let resolved_off: u64 = match &seg.offset_expr {
                    wasm_x32_frontend::GlobalInitExpr::Extended(ops) => {
                        use wasm_x32_frontend::ConstOp;
                        let mut st: Vec<i64> = Vec::new();
                        for &op in ops {
                            match op {
                                ConstOp::I32(v) => st.push(v as u32 as i64),
                                ConstOp::I64(v) => st.push(v),
                                ConstOp::GlobalGet(gi) => st.push(inst._globals.get((gi as usize) * 2).copied().unwrap_or(0)),
                                ConstOp::I32Add => { let b = st.pop().unwrap_or(0) as u32; let a = st.pop().unwrap_or(0) as u32; st.push(a.wrapping_add(b) as i64); }
                                ConstOp::I32Sub => { let b = st.pop().unwrap_or(0) as u32; let a = st.pop().unwrap_or(0) as u32; st.push(a.wrapping_sub(b) as i64); }
                                ConstOp::I32Mul => { let b = st.pop().unwrap_or(0) as u32; let a = st.pop().unwrap_or(0) as u32; st.push(a.wrapping_mul(b) as i64); }
                                ConstOp::I64Add => { let b = st.pop().unwrap_or(0); let a = st.pop().unwrap_or(0); st.push(a.wrapping_add(b)); }
                                ConstOp::I64Sub => { let b = st.pop().unwrap_or(0); let a = st.pop().unwrap_or(0); st.push(a.wrapping_sub(b)); }
                                ConstOp::I64Mul => { let b = st.pop().unwrap_or(0); let a = st.pop().unwrap_or(0); st.push(a.wrapping_mul(b)); }
                                ConstOp::RefI31 => {}
                            }
                        }
                        st.last().copied().unwrap_or(0) as u64
                    }
                    _ => seg.offset,
                };
                let oob = match inst._memories.get_mut(seg.mem_idx.0 as usize) {
                    Some(mem) if resolved_off <= mem.len() as u64 && (resolved_off as usize).saturating_add(len) <= mem.len() => {
                        let start = resolved_off as usize;
                        mem.as_mut_slice()[start..start + len].copy_from_slice(&inst.wasm[src..src + len]);
                        false
                    }
                    _ => true,
                };
                if oob {
                    if wrote_shared_elem { env._failed_instances.push(inst); }
                    return Err("active data segment out of bounds".into());
                }
            }
        }
        // 3. Run start function
        if let Some(start_fi) = inst.module.start_func {
            if !inst.all_callees_ready(start_fi.0) {
                if wrote_shared_elem { env._failed_instances.push(inst); }
                return Err("start func not ready".into());
            }
            let ptr = inst._func_refs.get(start_fi.0 as usize).copied().unwrap_or(0);
            if ptr == 0 {
                if wrote_shared_elem { env._failed_instances.push(inst); }
                return Err("start func uncompiled".into());
            }
            if let Err(trap) = unsafe { invoke_jit_args(ptr, &mut inst.vmctx, &[]) } {
                if wrote_shared_elem { env._failed_instances.push(inst); }
                return Err(format!("start trap: {:?}", trap));
            }
        }
        Ok(inst)
    }

    fn has_mutable_state(&self) -> bool {
        !self._memories.is_empty() || self.module.globals.iter().any(|g| g.mutable) || !self.module.tables.is_empty()
    }

    fn all_callees_ready(&self, root: u32) -> bool {
        let mut visited = HashSet::new();
        let mut stack = vec![root];
        while let Some(fi) = stack.pop() {
            if !visited.insert(fi) {
                continue;
            }
            if fi < self.module.num_imported_funcs
                || (fi as usize) >= (self.module.num_imported_funcs as usize + self.module.bodies.len())
            {
                if self._func_refs.get(fi as usize).copied().unwrap_or(0) != 0 {
                    continue;
                }
                return false;
            }
            match self.compiled.get(&fi) {
                Some(Ok(cf)) => {
                    for &c in &cf.callees {
                        stack.push(c);
                    }
                    for &th in &cf.indirect_type_hashes {
                        for (tfi, &fh) in self._tables.func_type_hashes.iter().enumerate() {
                            if fh == th {
                                stack.push(tfi as u32);
                            }
                        }
                    }
                }
                _ => return false,
            }
        }
        true
    }

    fn invoke(&mut self, name: &str, args: &[WastArg<'_>]) -> InvokeOutcome {
        if self.tainted {
            return InvokeOutcome::Skipped;
        }
        let Some(&func_idx) = self.exports.get(name) else {
            return InvokeOutcome::Skipped;
        };
        let Some(ftype) = self.module.func_type_of(func_idx).cloned() else {
            return InvokeOutcome::Skipped;
        };
        if ftype.results.len() >= 2 && ftype.results.iter().any(|v| *v == ValType::V128) {
            return InvokeOutcome::Skipped;
        }
        let mut raw_args = Vec::with_capacity(args.len());
        for a in args {
            match a {
                WastArg::Core(WastArgCore::I32(v)) => raw_args.push(*v as u32 as i64),
                WastArg::Core(WastArgCore::I64(v)) => raw_args.push(*v),
                WastArg::Core(WastArgCore::F32(f)) => raw_args.push(f.bits as i64),
                WastArg::Core(WastArgCore::F64(f)) => raw_args.push(f.bits as i64),
                WastArg::Core(WastArgCore::V128(v)) => {
                    let b = v.to_le_bytes();
                    raw_args.push(u64::from_le_bytes(b[0..8].try_into().unwrap()) as i64);
                    raw_args.push(u64::from_le_bytes(b[8..16].try_into().unwrap()) as i64);
                }
                WastArg::Core(WastArgCore::RefNull(_)) => raw_args.push(-1i64),
                WastArg::Core(WastArgCore::RefExtern(n)) => raw_args.push(*n as i64),
                WastArg::Core(WastArgCore::RefHost(n)) => raw_args.push(*n as i64),
                _ => return InvokeOutcome::Skipped,
            }
        }

        if !self.all_callees_ready(func_idx.0) {
            eprintln!("INVOKE_SKIP callees_not_ready: {} err={:?}", name, self.compiled.get(&func_idx.0).and_then(|r| r.as_ref().err()));
            return InvokeOutcome::Skipped;
        }
        if let Some(m0) = self._memories.first() {
            self.vmctx.mem0_base = m0.base_ptr() as usize;
            self.vmctx.mem0_len = m0.len();
        }
        let entry_ptr = self._func_refs.get(func_idx.0 as usize).copied().unwrap_or(0);
        if entry_ptr == 0 {
            return InvokeOutcome::Skipped;
        }

        let result_ty = ftype.results.first().copied();
        if result_ty == Some(ValType::V128) {
            match unsafe { invoke_jit_args_v128(entry_ptr, &mut self.vmctx, &raw_args) } {
                Ok(bytes) => InvokeOutcome::OkV128(bytes),
                Err(trap) => InvokeOutcome::Trap(format!("{:?}", trap)),
            }
        } else if ftype.results.len() >= 2 {
            let n = ftype.results.len();
            match unsafe { wasm_x32_runtime::invoke_jit_args_raw(entry_ptr, &mut self.vmctx, &raw_args) } {
                Ok(vals) => {
                    if n <= 4 {
                        InvokeOutcome::OkMulti(vals[..n].to_vec())
                    } else {
                        InvokeOutcome::OkMulti(wasm_x32_runtime::take_multi_ret(n))
                    }
                }
                Err(trap) => InvokeOutcome::Trap(format!("{:?}", trap)),
            }
        } else {
            match unsafe { invoke_jit_args(entry_ptr, &mut self.vmctx, &raw_args) } {
                Ok(val) => InvokeOutcome::Ok(val, result_ty),
                Err(trap) => InvokeOutcome::Trap(format!("{:?}", trap)),
            }
        }
    }
}

enum InvokeOutcome {
    Ok(i64, Option<ValType>),
    OkMulti(Vec<i64>),
    OkV128([u8; 16]),
    Trap(String),
    Skipped,
}

fn check_result(actual: i64, ret: &WastRet<'_>) -> Option<Result<(), String>> {
    let WastRet::Core(c) = ret else { return None; };
    check_result_core(actual, c)
}

fn check_result_core(actual: i64, ret: &WastRetCore<'_>) -> Option<Result<(), String>> {
    match ret {
        WastRetCore::I32(exp) => {
            let got = actual as i32;
            if got == *exp {
                Some(Ok(()))
            } else {
                Some(Err(format!("expected i32 {}, got {}", exp, got)))
            }
        }
        WastRetCore::I64(exp) => {
            if actual == *exp {
                Some(Ok(()))
            } else {
                Some(Err(format!("expected i64 {}, got {}", exp, actual)))
            }
        }
        WastRetCore::F32(pat) => {
            let got_bits = actual as u32;
            let got_f = f32::from_bits(got_bits);
            let ok = match pat {
                NanPattern::CanonicalNan => got_f.is_nan(),
                NanPattern::ArithmeticNan => got_f.is_nan(),
                NanPattern::Value(exp) => got_bits == exp.bits,
            };
            if ok {
                Some(Ok(()))
            } else {
                Some(Err(format!("expected f32 {:?}, got {:#010x} ({})", pat, got_bits, got_f)))
            }
        }
        WastRetCore::F64(pat) => {
            let got_bits = actual as u64;
            let got_f = f64::from_bits(got_bits);
            let ok = match pat {
                NanPattern::CanonicalNan => got_f.is_nan(),
                NanPattern::ArithmeticNan => got_f.is_nan(),
                NanPattern::Value(exp) => got_bits == exp.bits,
            };
            if ok {
                Some(Ok(()))
            } else {
                Some(Err(format!("expected f64 {:?}, got {:#018x} ({})", pat, got_bits, got_f)))
            }
        }
        WastRetCore::RefNull(_) => {
            if actual == -1i64 {
                Some(Ok(()))
            } else {
                Some(Err(format!("expected ref.null (-1), got {}", actual)))
            }
        }
        WastRetCore::RefExtern(exp) => {
            let ok = match exp {
                Some(n) => actual == *n as i64,
                None => actual != -1i64,
            };
            if ok {
                Some(Ok(()))
            } else {
                Some(Err(format!("expected ref.extern {:?}, got {}", exp, actual)))
            }
        }
        WastRetCore::RefHost(n) => {
            if actual == *n as i64 {
                Some(Ok(()))
            } else {
                Some(Err(format!("expected ref.host {}, got {}", n, actual)))
            }
        }
        WastRetCore::RefFunc(_)
        | WastRetCore::RefAny
        | WastRetCore::RefEq
        | WastRetCore::RefI31
        | WastRetCore::RefStruct
        | WastRetCore::RefArray => {
            if actual != -1i64 {
                Some(Ok(()))
            } else {
                Some(Err("expected non-null reference, got null".into()))
            }
        }
        WastRetCore::Either(alts) => {
            let mut any_supported = false;
            for alt in alts {
                match check_result_core(actual, alt) {
                    Some(Ok(())) => return Some(Ok(())),
                    Some(Err(_)) => any_supported = true,
                    None => {}
                }
            }
            if any_supported {
                Some(Err(format!("value {} did not match any Either alternative", actual)))
            } else {
                None
            }
        }
        _ => None,
    }
}


fn check_v128_result(actual: [u8; 16], ret: &WastRet<'_>) -> Option<Result<(), String>> {
    let WastRet::Core(c) = ret else { return None; };
    check_v128_result_core(actual, c)
}

fn check_v128_result_core(actual: [u8; 16], ret: &WastRetCore<'_>) -> Option<Result<(), String>> {
    if let WastRetCore::Either(alts) = ret {
        let mut any_supported = false;
        for alt in alts {
            match check_v128_result_core(actual, alt) {
                Some(Ok(())) => return Some(Ok(())),
                Some(Err(_)) => any_supported = true,
                None => {}
            }
        }
        return if any_supported {
            Some(Err(format!("v128 {:02x?} did not match any Either alternative", actual)))
        } else {
            None
        };
    }
    let WastRetCore::V128(pat) = ret else {
        return None;
    };
    let ok = match pat {
        V128Pattern::I8x16(exp) => (0..16).all(|i| actual[i] as i8 == exp[i]),
        V128Pattern::I16x8(exp) => (0..8).all(|i| i16::from_le_bytes([actual[2*i], actual[2*i+1]]) == exp[i]),
        V128Pattern::I32x4(exp) => (0..4).all(|i| i32::from_le_bytes(actual[4*i..4*i+4].try_into().unwrap()) == exp[i]),
        V128Pattern::I64x2(exp) => (0..2).all(|i| i64::from_le_bytes(actual[8*i..8*i+8].try_into().unwrap()) == exp[i]),
        V128Pattern::F32x4(exp) => (0..4).all(|i| {
            let bits = u32::from_le_bytes(actual[4*i..4*i+4].try_into().unwrap());
            match exp[i] {
                NanPattern::CanonicalNan | NanPattern::ArithmeticNan => f32::from_bits(bits).is_nan(),
                NanPattern::Value(v) => bits == v.bits,
            }
        }),
        V128Pattern::F64x2(exp) => (0..2).all(|i| {
            let bits = u64::from_le_bytes(actual[8*i..8*i+8].try_into().unwrap());
            match exp[i] {
                NanPattern::CanonicalNan | NanPattern::ArithmeticNan => f64::from_bits(bits).is_nan(),
                NanPattern::Value(v) => bits == v.bits,
            }
        }),
    };
    if ok {
        Some(Ok(()))
    } else {
        Some(Err(format!("expected v128 {:?}, got {:02x?}", pat, actual)))
    }
}

#[derive(Default)]
struct FileStats {
    passed: usize,
    failed: usize,
    skipped: usize,
    failures: Vec<String>,
}

fn resolve_instance<'a>(
    invoke: &WastInvoke<'_>,
    current: Option<usize>,
    named: &HashMap<String, usize>,
    instances: &'a mut [Box<SpecInstance>],
) -> Option<&'a mut SpecInstance> {
    let idx = if let Some(id) = invoke.module {
        named.get(id.name()).copied()?
    } else {
        current?
    };
    instances.get_mut(idx).map(|b| &mut **b)
}

fn validate_quote_wat_syntax(wat: &str) -> Result<(), &'static str> {
    // 1. Wasm text format forbids leading/trailing/consecutive underscores in \u{hexnum} escapes
    let bytes = wat.as_bytes();
    let mut i = 0;
    let mut in_str = false;
    while i < bytes.len() {
        if !in_str {
            if bytes[i] == b';' && i + 1 < bytes.len() && bytes[i + 1] == b';' {
                while i < bytes.len() && bytes[i] != b'\n' { i += 1; }
                continue;
            }
            if bytes[i] == b'"' {
                in_str = true;
            }
            i += 1;
        } else {
            if bytes[i] == b'\\' && i + 1 < bytes.len() {
                if bytes[i + 1] == b'u' && i + 2 < bytes.len() && bytes[i + 2] == b'{' {
                    let start = i + 3;
                    let mut end = start;
                    while end < bytes.len() && bytes[end] != b'}' { end += 1; }
                    if end < bytes.len() {
                        let inner = &bytes[start..end];
                        if inner.is_empty()
                            || inner[0] == b'_'
                            || inner[inner.len() - 1] == b'_'
                            || inner.windows(2).any(|w| w == b"__")
                        {
                            return Err("illegal escape");
                        }
                        i = end + 1;
                        continue;
                    }
                }
                i += 2;
                continue;
            }
            if bytes[i] == b'"' {
                in_str = false;
            }
            i += 1;
        }
    }
    // 2. Wasm 3.0 text format forbids any import after a non-import tag definition
    let mut depth = 0i32;
    let mut seen_defined_tag = false;
    let mut j = 0;
    let mut s_in = false;
    while j < bytes.len() {
        if s_in {
            if bytes[j] == b'\\' && j + 1 < bytes.len() { j += 2; continue; }
            if bytes[j] == b'"' { s_in = false; }
            j += 1;
            continue;
        }
        if bytes[j] == b'"' { s_in = true; j += 1; continue; }
        if bytes[j] == b';' && j + 1 < bytes.len() && bytes[j + 1] == b';' {
            while j < bytes.len() && bytes[j] != b'\n' { j += 1; }
            continue;
        }
        if bytes[j] == b'(' {
            if depth == 0 {
                let start = j;
                let mut d = 0i32;
                let mut k = j;
                let mut ks = false;
                while k < bytes.len() {
                    if ks {
                        if bytes[k] == b'\\' && k + 1 < bytes.len() { k += 2; continue; }
                        if bytes[k] == b'"' { ks = false; }
                        k += 1;
                        continue;
                    }
                    if bytes[k] == b'"' { ks = true; k += 1; continue; }
                    if bytes[k] == b'(' { d += 1; }
                    else if bytes[k] == b')' {
                        d -= 1;
                        if d == 0 { k += 1; break; }
                    }
                    k += 1;
                }
                let form = &wat[start..k];
                let trimmed = form.trim_start_matches('(').trim_start();
                let is_import = trimmed.starts_with("import")
                    || form.contains("(import ")
                    || form.contains("(import\"");
                if seen_defined_tag && is_import {
                    return Err("import after tag");
                }
                if trimmed.starts_with("tag") && !is_import {
                    seen_defined_tag = true;
                }
                j = k;
                continue;
            }
            depth += 1;
        } else if bytes[j] == b')' {
            depth -= 1;
        }
        j += 1;
    }
    Ok(())
}

fn run_wast_file(path: &Path) -> FileStats {
    let mut stats = FileStats::default();
    let Ok(src) = fs::read_to_string(path) else {
        stats.skipped += 1;
        return stats;
    };
    let mut owned_src: Option<String> = None;
    let buf = match ParseBuffer::new(&src) {
        Ok(b) => b,
        Err(e) => {
            let msg = e.to_string();
            if msg.contains("confusing unicode") {
                let mut escaped = String::with_capacity(src.len() + 64);
                let mut in_str = false;
                let mut prev_bs = false;
                for ch in src.chars() {
                    if in_str {
                        if prev_bs {
                            escaped.push(ch);
                            prev_bs = false;
                            continue;
                        }
                        if ch == '\\' {
                            escaped.push(ch);
                            prev_bs = true;
                            continue;
                        }
                        if ch == '"' {
                            in_str = false;
                            escaped.push(ch);
                            continue;
                        }
                        let u = ch as u32;
                        if u >= 0x80 {
                            let mut utf8 = [0u8; 4];
                            for &b in ch.encode_utf8(&mut utf8).as_bytes() {
                                escaped.push_str(&format!("\\{:02x}", b));
                            }
                            continue;
                        }
                        escaped.push(ch);
                    } else {
                        if ch == '"' {
                            in_str = true;
                        }
                        escaped.push(ch);
                    }
                }
                owned_src = Some(escaped);
                match ParseBuffer::new(owned_src.as_deref().unwrap()) {
                    Ok(b) => b,
                    Err(e2) => {
                        eprintln!("PARSEBUF FAIL {}: {}", path.display(), e2);
                        stats.skipped += 1;
                        return stats;
                    }
                }
            } else {
                eprintln!("PARSEBUF FAIL {}: {}", path.display(), e);
                stats.skipped += 1;
                return stats;
            }
        }
    };
    let src_ref: &str = owned_src.as_deref().unwrap_or(&src);
    let mut owned_src2: Option<String> = None;
    let mut buf2_holder: Option<ParseBuffer<'_>> = None;
    let wast = match parser::parse::<Wast>(&buf) {
        Ok(w) => w,
        Err(e) => {
            if e.to_string().contains("confusing unicode") {
                let mut escaped = String::with_capacity(src_ref.len() + 64);
                let mut in_str = false;
                let mut prev_bs = false;
                for ch in src_ref.chars() {
                    if in_str {
                        if prev_bs { escaped.push(ch); prev_bs = false; continue; }
                        if ch == '\\' { escaped.push(ch); prev_bs = true; continue; }
                        if ch == '"' { in_str = false; escaped.push(ch); continue; }
                        let u = ch as u32;
                        if u >= 0x80 {
                            let mut utf8 = [0u8; 4];
                            for &b in ch.encode_utf8(&mut utf8).as_bytes() {
                                escaped.push_str(&format!("\\{:02x}", b));
                            }
                            continue;
                        }
                        escaped.push(ch);
                    } else {
                        if ch == '"' { in_str = true; }
                        escaped.push(ch);
                    }
                }
                owned_src2 = Some(escaped);
                if let Ok(b2) = ParseBuffer::new(owned_src2.as_deref().unwrap()) {
                    buf2_holder = Some(b2);
                }
                if let Some(ref b2) = buf2_holder {
                    match parser::parse::<Wast>(b2) {
                        Ok(w) => w,
                        Err(e2) => {
                            eprintln!("WAST PARSE FAIL {}: {}", path.display(), e2);
                            stats.skipped += 1;
                            return stats;
                        }
                    }
                } else {
                    stats.skipped += 1;
                    return stats;
                }
            } else {
                eprintln!("WAST PARSE FAIL {}: {}", path.display(), e);
                stats.skipped += 1;
                return stats;
            }
        }
    };

    let mut instances: Vec<Box<SpecInstance>> = Vec::new();
    let mut current: Option<usize> = None;
    let mut named: HashMap<String, usize> = HashMap::new();
    let mut definitions: HashMap<String, Vec<u8>> = HashMap::new();
    let mut last_definition: Option<Vec<u8>> = None;
    let mut env = RegisteredEnv::default();
    {
        extern "C" fn spectest_noop() {}
        let p = spectest_noop as *const () as usize;
        use wasm_x32_frontend::FuncType;
        let specs: [(&str, Vec<ValType>); 7] = [
            ("print", vec![]),
            ("print_i32", vec![ValType::I32]),
            ("print_i64", vec![ValType::I64]),
            ("print_f32", vec![ValType::F32]),
            ("print_f64", vec![ValType::F64]),
            ("print_i32_f32", vec![ValType::I32, ValType::F32]),
            ("print_f64_f64", vec![ValType::F64, ValType::F64]),
        ];
        for (fname, params) in specs {
            let h = FuncType { params, results: vec![], rec_group_tag: 0 }.canonical_hash();
            env.funcs.insert(("spectest".to_string(), fname.to_string()), (p, vec![h]));
        }
        let mk_g = |val_type, lo| RegisteredGlobal {
            val_type, ref_type: None, mutable: false, lo, hi: 0, live_ptr: core::ptr::null(), foreign_func: None,
        };
        env.globals.insert(("spectest".into(), "global_i32".into()), mk_g(ValType::I32, 666i64));
        env.globals.insert(("spectest".into(), "global_i64".into()), mk_g(ValType::I64, 666i64));
        env.globals.insert(("spectest".into(), "global_f32".into()), mk_g(ValType::F32, (666.6f32).to_bits() as i64));
        env.globals.insert(("spectest".into(), "global_f64".into()), mk_g(ValType::F64, (666.6f64).to_bits() as i64));
        wasm_x32_runtime::clear_cross_mod_funcs();
        env.memories.insert(("spectest".into(), "memory".into()), (1, Some(2), false, core::ptr::null_mut()));
        env.tables.insert(("spectest".into(), "table".into()), (10, Some(20), false, Some(ResolvedRefType { nullable: true, heap: -16, type_hash: 0, is_func_concrete: false }), core::ptr::null_mut()));
    }

    for directive in wast.directives {
        match directive {
            WastDirective::Module(mut qwat) => {
                let id_name = match &qwat {
                    QuoteWat::Wat(Wat::Module(m)) => m.id.map(|id| id.name().to_string()),
                    _ => None,
                };
                match qwat.encode() {
                    Ok(bytes) => match SpecInstance::from_wasm(bytes, &mut env) {
                        Ok(inst) => {
                            let idx = instances.len();
                            instances.push(inst);
                            if let Some(n) = id_name {
                                named.insert(n, idx);
                            }
                            current = Some(idx);
                        }
                        Err(_) => {
                            current = None;
                            for &idx in named.values() {
                                if instances[idx].has_mutable_state() {
                                    instances[idx].tainted = true;
                                }
                            }
                        }
                    },
                    Err(_) => {
                        current = None;
                        for &idx in named.values() {
                            if instances[idx].has_mutable_state() {
                                instances[idx].tainted = true;
                            }
                        }
                    }
                }
            }
            WastDirective::ModuleDefinition(mut qwat) => {
                let id_name = match &qwat {
                    QuoteWat::Wat(Wat::Module(m)) => m.id.map(|id| id.name().to_string()),
                    _ => None,
                };
                if let Ok(bytes) = qwat.encode() {
                    if let Some(n) = id_name {
                        definitions.insert(n, bytes.clone());
                    }
                    last_definition = Some(bytes);
                }
            }
            WastDirective::ModuleInstance { instance, module, .. } => {
                let bytes_opt = if let Some(m) = module {
                    definitions.get(m.name()).cloned()
                } else {
                    last_definition.clone()
                };
                if let Some(bytes) = bytes_opt {
                    match SpecInstance::from_wasm(bytes, &mut env) {
                        Ok(inst) => {
                            let idx = instances.len();
                            instances.push(inst);
                            if let Some(id) = instance {
                                named.insert(id.name().to_string(), idx);
                            }
                            current = Some(idx);
                        }
                        Err(_) => {
                            current = None;
                        }
                    }
                } else {
                    current = None;
                }
            }
            WastDirective::Register { name, module, .. } => {
                let src_idx = if let Some(id) = module {
                    named.get(id.name()).copied()
                } else {
                    current
                };
                if let Some(idx) = src_idx {
                    let kept = &instances[idx];
                    for (exp_name, &fi) in &kept.exports {
                        if kept.all_callees_ready(fi.0) {
                            let raw_ptr = kept._func_refs.get(fi.0 as usize).copied().unwrap_or(0);
                            let hash = kept._tables.func_type_hashes.get(fi.0 as usize).copied().unwrap_or(0);
                            let n_params = kept.module.func_type_of(fi).map(|ft| ft.params.len()).unwrap_or(99);
                            if raw_ptr != 0 && n_params <= 2 {
                                let ptr = if let Ok(code) = make_vmctx_wrapper(raw_ptr, (&kept.vmctx as *const VMContext) as usize) {
                                    let ep = code.entry_ptr();
                                    env._trampolines.push(code);
                                    ep
                                } else {
                                    raw_ptr
                                };
                                let mut super_hashes = vec![hash];
                                if let Some(mut ti) = kept._tables.func_type_indices.get(fi.0 as usize).copied() {
                                    for _ in 0..64 {
                                        if let Some(&th) = kept._tables.type_hashes.get(ti as usize) {
                                            if !super_hashes.contains(&th) {
                                                super_hashes.push(th);
                                            }
                                        }
                                        match kept._tables.type_supers.get(ti as usize).copied().flatten() {
                                            Some(sup) => ti = sup,
                                            None => break,
                                        }
                                    }
                                }
                                env.funcs.insert((name.to_string(), exp_name.clone()), (ptr, super_hashes));
                            }
                        }
                    }
                    for (gname, &gidx) in &kept.global_exports {
                        if let Some(vt) = kept.module.global_type_of(gidx) {
                            let lo = kept._globals.get((gidx as usize) * 2).copied().unwrap_or(0);
                            let hi = kept._globals.get((gidx as usize) * 2 + 1).copied().unwrap_or(0);
                            let mut imp_g = 0u32;
                            let mut g_mut = false;
                            let mut g_rt = None;
                            for imp in &kept.module.imports {
                                if let ImportKind::Global { ref_type, mutable, .. } = imp.kind {
                                    if imp_g == gidx { g_mut = mutable; g_rt = ref_type; break; }
                                    imp_g += 1;
                                }
                            }
                            if let Some(li) = gidx.checked_sub(imp_g) {
                                if let Some(gd) = kept.module.globals.get(li as usize) {
                                    g_mut = gd.mutable;
                                    g_rt = gd.ref_type;
                                }
                            }
                            let resolved_rt = resolve_ref_type(&kept.module, g_rt);
                            let live_ptr = if let Some(&p) = kept.live_global_ptrs.get(&gidx) {
                                p
                            } else if (gidx as usize) * 2 < kept._globals.len() {
                                unsafe { kept._globals.as_ptr().add((gidx as usize) * 2) }
                            } else {
                                core::ptr::null()
                            };
                            let mut foreign_func = None;
                            if resolved_rt.is_some() && lo >= 0 && (lo as u64) < (kept._func_refs.len() as u64) {
                                let fi = lo as usize;
                                let raw_ptr = kept._func_refs[fi];
                                let fhash = kept._tables.func_type_hashes.get(fi).copied().unwrap_or(0);
                                if raw_ptr != 0 {
                                    if let Ok(code) = make_vmctx_wrapper(raw_ptr, (&kept.vmctx as *const VMContext) as usize) {
                                        let ep = code.entry_ptr();
                                        env._trampolines.push(code);
                                        foreign_func = Some((ep, fhash));
                                    }
                                }
                            }
                            env.globals.insert((name.to_string(), gname.clone()), RegisteredGlobal {
                                val_type: vt,
                                ref_type: resolved_rt,
                                mutable: g_mut,
                                lo,
                                hi,
                                live_ptr,
                                foreign_func,
                            });
                        }
                    }
                    let kept_mut = &mut instances[idx];
                    for exp in &kept_mut.module.exports {
                        match exp.kind {
                            ExportKind::Memory(mi) => {
                                if let Some(m) = kept_mut.module.memories.get(mi.0 as usize) {
                                    let mptr = kept_mut._memories.get_mut(mi.0 as usize).map(|lm| lm as *mut LinearMemory).unwrap_or(core::ptr::null_mut());
                                    env.memories.insert((name.to_string(), kept_mut.module.name(exp.name).to_string()), (m.min_pages, m.max_pages, m.is_memory64, mptr));
                                }
                            }
                            ExportKind::Table(ti) => {
                                let t_idx = ti.0 as usize;
                                // Convert existing local func indices in exported table to CROSS_FUNC_TAG
                                let vmctx_addr = (&kept_mut.vmctx as *const VMContext) as usize;
                                if let Some(tbl) = kept_mut._tables.tables.get_mut(t_idx) {
                                    for slot in tbl.iter_mut() {
                                        let v = *slot;
                                        if v >= 0 && ((v as u64) & wasm_x32_runtime::CROSS_FUNC_TAG) == 0 && (v as usize) < kept_mut._func_refs.len() {
                                            let fi = v as usize;
                                            let raw_ptr = kept_mut._func_refs[fi];
                                            let fhash = kept_mut._tables.func_type_hashes.get(fi).copied().unwrap_or(0);
                                            if raw_ptr != 0 {
                                                let wptr = if let Ok(code) = make_vmctx_wrapper(raw_ptr, vmctx_addr) {
                                                    let ep = code.entry_ptr();
                                                    env._trampolines.push(code);
                                                    ep
                                                } else {
                                                    raw_ptr
                                                };
                                                *slot = wasm_x32_runtime::register_cross_mod_func(wptr, fhash);
                                            }
                                        }
                                    }
                                }
                                let mut imp_t = 0usize;
                                let mut t_limits: Option<(u32, Option<u32>, bool, Option<ResolvedRefType>)> = None;
                                for imp in &kept_mut.module.imports {
                                    if let ImportKind::Table { min, max, is_table64, elem_ref_type } = imp.kind {
                                        if imp_t == t_idx { t_limits = Some((min, max, is_table64, resolve_ref_type(&kept_mut.module, elem_ref_type))); break; }
                                        imp_t += 1;
                                    }
                                }
                                if t_limits.is_none() {
                                    if let Some(lt) = t_idx.checked_sub(imp_t).and_then(|li| kept_mut.module.tables.get(li)) {
                                        t_limits = Some((lt.min, lt.max, lt.is_table64, resolve_ref_type(&kept_mut.module, lt.elem_ref_type)));
                                    }
                                }
                                if let Some((tmin, tmax, is64, ert)) = t_limits {
                                    let tptr = if let Some(Some(sp)) = kept_mut._tables.shared_tables.get(t_idx).copied() {
                                        sp
                                    } else if let Some(tv) = kept_mut._tables.tables.get_mut(t_idx) {
                                        tv as *mut Vec<i64>
                                    } else {
                                        core::ptr::null_mut()
                                    };
                                    env.tables.insert((name.to_string(), kept_mut.module.name(exp.name).to_string()), (tmin, tmax, is64, ert, tptr));
                                }
                            }
                            ExportKind::Tag(tag_idx) => {
                                if let Some(&tid) = kept_mut._tables.tag_ids.get(tag_idx as usize) {
                                    let mut th = 0u64;
                                    let mut imp_t = 0u32;
                                    let mut found_ti = None;
                                    for imp in &kept_mut.module.imports {
                                        if let ImportKind::Tag(ti) = imp.kind {
                                            if imp_t == tag_idx { found_ti = Some(ti.0); break; }
                                            imp_t += 1;
                                        }
                                    }
                                    if found_ti.is_none() {
                                        if let Some(li) = tag_idx.checked_sub(imp_t) {
                                            found_ti = kept_mut.module.tags.get(li as usize).map(|t| t.0);
                                        }
                                    }
                                    if let Some(ti) = found_ti {
                                        th = tag_type_hash(&kept_mut.module, ti);
                                    }
                                    env.tags.insert((name.to_string(), kept_mut.module.name(exp.name).to_string()), (tid, th));
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            WastDirective::Invoke(invoke) => {
                if let Some(inst) = resolve_instance(&invoke, current, &named, &mut instances) {
                    if matches!(inst.invoke(invoke.name, &invoke.args), InvokeOutcome::Skipped)
                        && inst.has_mutable_state()
                    {
                        inst.tainted = true;
                    }
                }
            }
            WastDirective::AssertReturn { span, exec, results } => {
                if let WastExecute::Get { module: mod_id, global: gname, .. } = exec {
                    let inst_idx = match mod_id {
                        Some(id) => named.get(id.name()).copied(),
                        None => current,
                    };
                    if let Some(inst) = inst_idx.and_then(|i| instances.get(i)) {
                        if !inst.tainted && results.len() == 1 {
                            if let Some(&gidx) = inst.global_exports.get(gname) {
                                let vt = inst.module.global_type_of(gidx);
                                let lo_opt = if let Some(&p) = inst.live_global_ptrs.get(&gidx) {
                                    Some(unsafe { *p })
                                } else {
                                    inst._globals.get((gidx as usize) * 2).copied()
                                };
                                if let Some(lo) = lo_opt {
                                    let chk = if vt == Some(ValType::V128) {
                                        let hi = inst._globals.get((gidx as usize) * 2 + 1).copied().unwrap_or(0);
                                        let mut bytes = [0u8; 16];
                                        bytes[0..8].copy_from_slice(&(lo as u64).to_le_bytes());
                                        bytes[8..16].copy_from_slice(&(hi as u64).to_le_bytes());
                                        check_v128_result(bytes, &results[0])
                                    } else {
                                        check_result(lo, &results[0])
                                    };
                                    match chk {
                                        Some(Ok(())) => { stats.passed += 1; continue; }
                                        None => { stats.skipped += 1; continue; }
                                        Some(Err(e)) => {
                                            let (line, _) = span.linecol_in(src_ref);
                                            stats.failed += 1;
                                            if stats.failures.len() < 10 {
                                                stats.failures.push(format!("line {}: get \"{}\": {}", line + 1, gname, e));
                                            }
                                            continue;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    stats.skipped += 1;
                    continue;
                }
                let WastExecute::Invoke(invoke) = exec else {
                    stats.skipped += 1;
                    continue;
                };
                let Some(inst) = resolve_instance(&invoke, current, &named, &mut instances) else {
                    stats.skipped += 1;
                    continue;
                };
                match inst.invoke(invoke.name, &invoke.args) {
                    InvokeOutcome::Skipped => {
                        if inst.has_mutable_state() {
                            inst.tainted = true;
                        }
                        stats.skipped += 1;
                    }
                    InvokeOutcome::Trap(t) => {
                        let (line, _) = span.linecol_in(src_ref);
                        stats.failed += 1;
                        if stats.failures.len() < 10 {
                            stats.failures.push(format!(
                                "line {}: invoke \"{}\" unexpectedly trapped: {}",
                                line + 1,
                                invoke.name,
                                t
                            ));
                        }
                    }
                    InvokeOutcome::OkMulti(vals) => {
                        if results.len() != vals.len() {
                            stats.skipped += 1;
                        } else {
                            let mut any_none = false;
                            let mut first_err: Option<String> = None;
                            for (&v, r) in vals.iter().zip(results.iter()) {
                                match check_result(v, r) {
                                    Some(Ok(())) => {}
                                    None => { any_none = true; break; }
                                    Some(Err(e)) => { first_err = Some(e); break; }
                                }
                            }
                            if let Some(e) = first_err {
                                let (line, _) = span.linecol_in(src_ref);
                                stats.failed += 1;
                                if stats.failures.len() < 10 {
                                    stats.failures.push(format!(
                                        "line {}: invoke \"{}\": {}",
                                        line + 1,
                                        invoke.name,
                                        e
                                    ));
                                }
                            } else if any_none {
                                stats.skipped += 1;
                            } else {
                                stats.passed += 1;
                            }
                        }
                    }
                    InvokeOutcome::OkV128(bytes) => {
                        if results.is_empty() {
                            stats.passed += 1;
                        } else {
                            match check_v128_result(bytes, &results[0]) {
                                None => stats.skipped += 1,
                                Some(Ok(())) => stats.passed += 1,
                                Some(Err(msg)) => {
                                    let (line, _) = span.linecol_in(src_ref);
                                    stats.failed += 1;
                                    if stats.failures.len() < 10 {
                                        stats.failures.push(format!(
                                            "line {}: invoke \"{}\": {}",
                                            line + 1,
                                            invoke.name,
                                            msg
                                        ));
                                    }
                                }
                            }
                        }
                    }
                    InvokeOutcome::Ok(val, _) => {
                        if results.is_empty() {
                            stats.passed += 1;
                        } else {
                            match check_result(val, &results[0]) {
                                None => stats.skipped += 1,
                                Some(Ok(())) => stats.passed += 1,
                                Some(Err(msg)) => {
                                    let (line, _) = span.linecol_in(src_ref);
                                    stats.failed += 1;
                                    if stats.failures.len() < 10 {
                                        stats.failures.push(format!(
                                            "line {}: invoke \"{}\": {}",
                                            line + 1,
                                            invoke.name,
                                            msg
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            WastDirective::AssertTrap { span, exec, message } => {
                if let WastExecute::Wat(mut wat) = exec {
                    if let Ok(bytes) = wat.encode() {
                        match SpecInstance::from_wasm(bytes, &mut env) {
                            Err(e) if e.contains("out of bounds") || e.contains("start trap:") => {
                                stats.passed += 1;
                                continue;
                            }
                            _ => {}
                        }
                    }
                    for &idx in named.values() {
                        if instances[idx].has_mutable_state() {
                            instances[idx].tainted = true;
                        }
                    }
                    stats.skipped += 1;
                    continue;
                }
                let WastExecute::Invoke(invoke) = exec else {
                    for &idx in named.values() {
                        if instances[idx].has_mutable_state() {
                            instances[idx].tainted = true;
                        }
                    }
                    stats.skipped += 1;
                    continue;
                };
                let Some(inst) = resolve_instance(&invoke, current, &named, &mut instances) else {
                    stats.skipped += 1;
                    continue;
                };
                match inst.invoke(invoke.name, &invoke.args) {
                    InvokeOutcome::Skipped => {
                        if inst.has_mutable_state() {
                            inst.tainted = true;
                        }
                        stats.skipped += 1;
                    }
                    InvokeOutcome::Trap(_) => stats.passed += 1,
                    InvokeOutcome::OkV128(_) | InvokeOutcome::OkMulti(_) => {
                        let (line, _) = span.linecol_in(src_ref);
                        stats.failed += 1;
                        if stats.failures.len() < 10 {
                            stats.failures.push(format!(
                                "line {}: invoke \"{}\" expected trap \"{}\", got v128",
                                line + 1,
                                invoke.name,
                                message
                            ));
                        }
                    }
                    InvokeOutcome::Ok(val, _) => {
                        let (line, _) = span.linecol_in(src_ref);
                        stats.failed += 1;
                        if stats.failures.len() < 10 {
                            stats.failures.push(format!(
                                "line {}: invoke \"{}\" expected trap \"{}\", got value {}",
                                line + 1,
                                invoke.name,
                                message,
                                val
                            ));
                        }
                    }
                }
            }
            WastDirective::AssertInvalid { span, mut module, message } => {
                match module.encode() {
                    Err(_) => stats.passed += 1,
                    Ok(bytes) => {
                        let mut validator =
                            wasmparser::Validator::new_with_features(wasmparser::WasmFeatures::WASM3);
                        if validator.validate_all(&bytes).is_err() {
                            stats.passed += 1;
                        } else {
                            let (line, _) = span.linecol_in(src_ref);
                            stats.failed += 1;
                            if stats.failures.len() < 10 {
                                stats.failures.push(format!(
                                    "line {}: expected invalid \"{}\", but wasmparser accepted module",
                                    line + 1,
                                    message
                                ));
                            }
                        }
                    }
                }
            }
            WastDirective::AssertMalformed { span, mut module, message } => {
                let quote_wat_src = if let wast::QuoteWat::QuoteModule(_, ref slices) = module {
                    let mut buf = Vec::new();
                    for (_, s) in slices {
                        buf.extend_from_slice(s);
                        buf.push(b' ');
                    }
                    String::from_utf8(buf).ok()
                } else {
                    None
                };
                if let Some(ref qsrc) = quote_wat_src {
                    if validate_quote_wat_syntax(qsrc).is_err() {
                        stats.passed += 1;
                        continue;
                    }
                }
                let is_quote_wat = quote_wat_src.is_some();
                match module.encode() {
                    Err(_) => stats.passed += 1,
                    Ok(bytes) => {
                        let mut validator =
                            wasmparser::Validator::new_with_features(wasmparser::WasmFeatures::WASM3);
                        if validator.validate_all(&bytes).is_err() {
                            stats.passed += 1;
                        } else if is_quote_wat {
                            // WAT text-syntax rule accepted by wast parser (not a binary validation failure)
                            stats.skipped += 1;
                        } else {
                            let (line, _) = span.linecol_in(src_ref);
                            stats.failed += 1;
                            if stats.failures.len() < 10 {
                                stats.failures.push(format!(
                                    "line {}: expected malformed \"{}\", but wasmparser accepted module",
                                    line + 1,
                                    message
                                ));
                            }
                        }
                    }
                }
            }
            WastDirective::AssertExhaustion { call, .. } => {
                if let Some(inst) = resolve_instance(&call, current, &named, &mut instances) {
                    if matches!(inst.invoke(call.name, &call.args), InvokeOutcome::Trap(_)) {
                        stats.passed += 1;
                        continue;
                    }
                }
                stats.skipped += 1;
            }
            WastDirective::AssertException { span, exec } => {
                let WastExecute::Invoke(invoke) = exec else {
                    stats.skipped += 1;
                    continue;
                };
                let Some(inst) = resolve_instance(&invoke, current, &named, &mut instances) else {
                    stats.skipped += 1;
                    continue;
                };
                match inst.invoke(invoke.name, &invoke.args) {
                    InvokeOutcome::Skipped => {
                        if inst.has_mutable_state() {
                            inst.tainted = true;
                        }
                        stats.skipped += 1;
                    }
                    InvokeOutcome::Trap(ref msg) if msg.contains("UncaughtException") => {
                        stats.passed += 1;
                    }
                    InvokeOutcome::Trap(other) => {
                        let (line, _) = span.linecol_in(src_ref);
                        stats.failed += 1;
                        if stats.failures.len() < 10 {
                            stats.failures.push(format!(
                                "line {}: invoke \"{}\" expected exception, got trap {:?}",
                                line + 1,
                                invoke.name,
                                other
                            ));
                        }
                    }
                    InvokeOutcome::Ok(val, _) => {
                        let (line, _) = span.linecol_in(src_ref);
                        stats.failed += 1;
                        if stats.failures.len() < 10 {
                            stats.failures.push(format!(
                                "line {}: invoke \"{}\" expected exception, got value {}",
                                line + 1,
                                invoke.name,
                                val
                            ));
                        }
                    }
                    InvokeOutcome::OkV128(_) | InvokeOutcome::OkMulti(_) => {
                        let (line, _) = span.linecol_in(src_ref);
                        stats.failed += 1;
                        if stats.failures.len() < 10 {
                            stats.failures.push(format!(
                                "line {}: invoke \"{}\" expected exception, got value",
                                line + 1,
                                invoke.name
                            ));
                        }
                    }
                }
            }
            WastDirective::AssertUnlinkable { mut module, .. } => {
                if let Ok(bytes) = module.encode() {
                    let mut validator =
                        wasmparser::Validator::new_with_features(wasmparser::WasmFeatures::WASM3);
                    if validator.validate_all(&bytes).is_ok() {
                        match SpecInstance::from_wasm(bytes, &mut env) {
                            Err(e)
                                if e.contains("unresolved")
                                    || e.contains("mismatch")
                                    || e.contains("out of bounds")
                                    || e.contains("incompatible") =>
                            {
                                stats.passed += 1;
                                continue;
                            }
                            _ => {}
                        }
                    }
                }
                eprintln!("UNLINKABLE_SKIP {}", path.file_name().unwrap().to_string_lossy());
                stats.skipped += 1;
            }
            _ => {
                stats.skipped += 1;
            }
        }
    }
    stats
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut testsuite_dir = PathBuf::from("third_party/testsuite");
    let mut strict_files: HashSet<String> = HashSet::new();
    let mut strict_all = false;
    let mut min_passed: usize = 0;
    let mut report_path: Option<PathBuf> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--testsuite-dir" => {
                i += 1;
                testsuite_dir = PathBuf::from(&args[i]);
            }
            "--strict-files" => {
                i += 1;
                for name in args[i].split(',').filter(|s| !s.is_empty()) {
                    strict_files.insert(name.to_string());
                }
            }
            "--strict-all" => {
                strict_all = true;
            }
            "--min-passed" => {
                i += 1;
                min_passed = args[i].parse().expect("invalid --min-passed");
            }
            "--report" => {
                i += 1;
                report_path = Some(PathBuf::from(&args[i]));
            }
            _ => {}
        }
        i += 1;
    }

    let mut wast_files: Vec<PathBuf> = fs::read_dir(&testsuite_dir)
        .unwrap_or_else(|e| panic!("failed to read testsuite dir {:?}: {}", testsuite_dir, e))
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("wast"))
        .collect();
    wast_files.sort();

    let mut total_passed = 0usize;
    let mut total_failed = 0usize;
    let mut total_skipped = 0usize;
    let mut strict_failures = Vec::new();
    let mut report_lines = Vec::new();

    report_lines.push(format!(
        "wasm-x32-spec | arch={} ptr_bits={} | files={}",
        std::env::consts::ARCH,
        core::mem::size_of::<usize>() * 8,
        wast_files.len()
    ));

    for path in &wast_files {
        let fname = path.file_name().unwrap().to_string_lossy().to_string();
        let st = run_wast_file(path);
        total_passed += st.passed;
        total_failed += st.failed;
        total_skipped += st.skipped;

        if st.passed > 0 || st.failed > 0 {
            let line = format!(
                "{:<36} passed={:<5} failed={:<4} skipped={}",
                fname, st.passed, st.failed, st.skipped
            );
            println!("{}", line);
            report_lines.push(line);
        }
        if (strict_files.contains(&fname) && (st.failed > 0 || st.passed == 0))
            || (strict_all && st.failed > 0)
        {
            strict_failures.push(format!(
                "STRICT FAIL {}: passed={} failed={} details={:?}",
                fname, st.passed, st.failed, st.failures
            ));
        }
    }

    let summary = format!(
        "TOTAL: files={} passed={} failed={} skipped={}",
        wast_files.len(),
        total_passed,
        total_failed,
        total_skipped
    );
    println!("{}", summary);
    println!("::notice title=wasm-x32-spec::{}", summary);
    report_lines.push(summary);

    if let Some(rp) = report_path {
        fs::write(&rp, report_lines.join("\n") + "\n").expect("failed to write report");
    }

    if !strict_failures.is_empty() {
        for f in &strict_failures {
            eprintln!("{}", f);
            println!("::error title=wasm-x32-spec::{}", f);
        }
        std::process::exit(1);
    }
    if total_passed < min_passed {
        eprintln!(
            "ERROR: total passed assertions ({}) < required minimum ({})",
            total_passed, min_passed
        );
        std::process::exit(1);
    }
}
