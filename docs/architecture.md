# Architecture & Workspace Layout

`wasm-x32` is a two-tier WebAssembly 2.0/3.0 + SIMD128 + Relaxed SIMD + Memory64 + Multi-Memory + GC + Exception Handling JIT compiler in Rust engineered for the **Linux x32 ABI** (`x86_64-unknown-linux-gnux32`, ILP32 on x86-64) with full LP64 (`x86_64-unknown-linux-gnu`) and static `musl` (`x86_64-unknown-linux-musl`) parity, tightly integrated with vendored `simdutf` (`v9.5.1`).

## Workspace Crates

- **`crates/wasm-x32-simdutf`**: Vendored single-header `simdutf` v9.5.1 (`-std=c++17 -O3 -fno-exceptions -fno-rtti`, `-mx32` on x32, fortify/stack-protector/threadsafe-statics disabled on `musl`), flat `extern "C"` shim, SWAR `< 32`-byte ASCII fast path, safe UTF-8/UTF-16LE/Latin-1/Base64 wrappers, and `SimdUtfHelperTable` for direct JIT calls.
- **`crates/wasm-x32-frontend`**: Streaming Wasm 2.0/3.0 + SIMD + Memory64 + Multi-Memory + GC-type parser with 32-bit typed indices, canonical ISO-recursive `type_hashes` (`sub`/`final`/`rec`), 8-byte `NameSpan` arena validated via `simdutf`, and zero-copy `BodySpan` slicing.
- **`crates/wasm-x32-asm`**: `0x67`-free x86-64 machine code encoder (all 16 GPRs & 16 XMMs, 64-bit addressing, 16-byte-aligned RIP-relative constant pools, SSE2/SSE4.1/SSE4.2/v128, `call_reg`/`jmp_reg`, `vzeroupper`, `TrapEntry` metadata).
- **`crates/wasm-x32-runtime`**: Global `VaBudgetManager` (`AtomicU32`), Mode A `LinearMemory` with trailing 64 KiB `PROT_NONE` micro-guard and split-VMA-safe `mmap`+`mprotect` growth, multi-memory & shared table runtime helpers, TLS multi-return spill buffer for `> 4` results, staged 2 MiB W^X `CodeSlabAllocator`, cache-line-0-dense `VMContext`, and Linux `SA_SIGINFO | SA_ONSTACK` signal recovery (`SIGSEGV`/`SIGFPE`/`SIGILL`) with `global_asm!` trampolines.
- **`crates/wasm-x32-baseline`**: Tier-1 single-pass baseline JIT supporting scalar `i32`/`i64`/`f32`/`f64`, arbitrary multi-value returns (4-register fast path + TLS spill for `> 4` results), `simd128` (including `v128` call/call_indirect ABI), Relaxed SIMD, Memory64, Multi-Memory, bulk memory/tables, `call_indirect`/`call_ref`, O(1)-stack tail calls (`return_call`/`return_call_indirect`/`return_call_ref`), Wasm 3.0 GC (`struct.*`/`array.*`/`ref.test`/`ref.cast`/`br_on_cast`/`ref.i31`/`ref.eq`), Exception Handling (`try_table`/`throw`/`throw_ref`/`exnref`), and optional `0xDEAD_BEEF_0000_0000` upper-bit poisoning.
- **`crates/wasm-x32-opt`**: Tier-2 register-allocating optimizing JIT with 4-GPR integer pinning (`r13`, `rbx`, `rdi`, `rsi`), XMM-resident `f32`/`f64` local pinning (`xmm6..xmm9`), unified scalar+SIMD XMM scratch allocator, Loop Bounds-Check Elimination (BCE), multi-function call inlining, inlined self-tail-call optimization, compile-time SIMD constant folding (`i32x4`/`f32x4`/`f64x2`), and 2x counted `f64` loop unrolling.
- **`crates/wasm-x32-wasi`**: Zero-copy `GuestMemory::read_utf8_str`, Canonical ABI UTF-8 ↔ UTF-16LE / Latin-1 transcoding, and Base64 helpers with 64-bit bounds and overlap checks.
- **`crates/wasm-x32-sightglass`**: `BenchApi` `cdylib` (`libwasm_x32_sightglass.so`) for automated Sightglass verification and Tier-1 vs. Tier-2 A/B benchmarking.
- **`crates/wasm-x32-spec`**: Official `WebAssembly/testsuite` `.wast` runner with `wasmparser::Validator` (`WasmFeatures::WASM3`), cross-module `spectest` & `register` linking, `ModuleDefinition`/`ModuleInstance`, and native `linux-x32` execution.
- **`crates/wasm-x32-cli`**: CLI runner, differential Tier-1 vs. Tier-2 verifier, VA soak test, and `simdutf`/JIT benchmark driver.

## Tail Calls

Both Tier-1 and Tier-2 lower `return_call`, `return_call_indirect`, and `return_call_ref` to direct register-allocated `jmp` sequences, providing true $O(1)$ stack usage (verified with 1,000,000-deep mutual tail recursion in `return_call.wast`).
