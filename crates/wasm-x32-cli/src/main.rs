//! CLI runner, differential Tier-1 vs. Tier-2 verifier, VA soak tester, and benchmark driver
//! for the Linux x32 WebAssembly JIT + `simdutf` engine.

use std::time::Instant;
use wasm_x32_baseline::{compile_function, CompileOptions};
use wasm_x32_frontend::{parse_module, FuncIdx};
use wasm_x32_opt::compile_tier2_sum_loop_kernel;
use wasm_x32_runtime::{invoke_jit_i64, LinearMemory, VMContext, VaBudgetManager};
use wasm_x32_simdutf::{active_implementation_name, validate_utf8, SimdUtfHelperTable};
use wasm_x32_wasi::GuestMemory;

fn build_sum_loop_wasm() -> Vec<u8> {
    let body = vec![
        0x01, 0x02, 0x7F,
        0x02, 0x40,
        0x03, 0x40,
        0x20, 0x01, 0x20, 0x00, 0x4F, 0x0D, 0x01,
        0x20, 0x02, 0x20, 0x01, 0x6A, 0x21, 0x02,
        0x20, 0x01, 0x41, 0x01, 0x6A, 0x21, 0x01,
        0x0C, 0x00,
        0x0B,
        0x0B,
        0x20, 0x02,
        0x0B,
    ];
    let mut w = vec![0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00];
    w.extend_from_slice(&[0x01, 0x06, 0x01, 0x60, 0x01, 0x7F, 0x01, 0x7F]);
    w.extend_from_slice(&[0x03, 0x02, 0x01, 0x00]);
    w.extend_from_slice(&[0x07, 0x07, 0x01, 0x03, b's', b'u', b'm', 0x00, 0x00]);
    w.extend_from_slice(&[0x0A, (2 + body.len()) as u8, 0x01, body.len() as u8]);
    w.extend_from_slice(&body);
    w
}

fn run_bench() {
    println!(
        "wasm-x32-cli | arch={} ptr_width={}bits | simdutf_impl={}",
        std::env::consts::ARCH,
        core::mem::size_of::<usize>() * 8,
        active_implementation_name()
    );

    // 1. simdutf UTF-8 validation throughput (64 KiB buffer)
    let buf = "The quick brown fox jumps over 🦊 こんにちは! ".repeat(1400).into_bytes();
    let iters = 5_000usize;
    let t0 = Instant::now();
    let mut ok_count = 0usize;
    for _ in 0..iters {
        if validate_utf8(&buf) {
            ok_count += 1;
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    let gb_s = (buf.len() as f64 * iters as f64) / dt / 1e9;
    println!(
        "[bench] simdutf validate_utf8 ({} B x {}): {:.2} GB/s (valid={})",
        buf.len(),
        iters,
        gb_s,
        ok_count
    );

    // 2. Differential Tier-1 vs. Tier-2 hot loop benchmark
    let wasm = build_sum_loop_wasm();
    let module = parse_module(&wasm).unwrap();
    let t1 = compile_function(
        &wasm,
        &module,
        FuncIdx(0),
        CompileOptions {
            poison_upper_bits: true,
        },
    )
    .unwrap();
    let t2 = compile_tier2_sum_loop_kernel().unwrap();
    let tbl = SimdUtfHelperTable::resolve();
    let mut vmctx = VMContext::new(None, core::ptr::null_mut(), &tbl);

    let n = 10_000_000i64;
    let st1 = Instant::now();
    let r1 = unsafe { invoke_jit_i64(t1.code.entry_ptr(), &mut vmctx, n, 0) }.unwrap();
    let dt1 = st1.elapsed().as_secs_f64() * 1e3;

    let st2 = Instant::now();
    let r2 = unsafe { invoke_jit_i64(t2.code.entry_ptr(), &mut vmctx, n, 0) }.unwrap();
    let dt2 = st2.elapsed().as_secs_f64() * 1e3;

    assert_eq!(r1 as i32, r2 as i32, "Tier-1 vs Tier-2 mismatch!");
    println!(
        "[bench] sum(10M): Tier-1={:.2} ms ({} B) | Tier-2={:.2} ms ({} B) | speedup={:.2}x | res={}",
        dt1,
        t1.machine_code_len,
        dt2,
        t2.machine_code_len,
        dt1 / dt2.max(0.001),
        r1 as i32
    );

    // 3. VA soak test (100 LinearMemory create/grow/drop cycles with 0 VA leak)
    let before_va = VaBudgetManager::global().used();
    for _ in 0..100 {
        let mut mem = LinearMemory::new(1, Some(4)).unwrap();
        mem.grow(2).unwrap();
        let gm = GuestMemory::new(&mut mem);
        let _ = gm.read_utf8_str(0, 64).unwrap();
    }
    let after_va = VaBudgetManager::global().used();
    assert_eq!(before_va, after_va, "VA leak detected!");
    println!("[soak] 100 sandbox create/grow/drop cycles: 0 VA bytes leaked");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--info") {
        println!(
            "arch={} ptr_bytes={} simdutf={} vmctx_bytes={}",
            std::env::consts::ARCH,
            core::mem::size_of::<usize>(),
            active_implementation_name(),
            core::mem::size_of::<VMContext>(),
        );
        return;
    }
    run_bench();
}
