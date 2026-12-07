# wasm-x32

Two-tier WebAssembly 2.0/3.0 + SIMD128 + Relaxed SIMD + Memory64 + Multi-Memory + GC + Exception Handling JIT compiler in Rust engineered for the **Linux x32 ABI** (`x86_64-unknown-linux-gnux32`, ILP32 on x86-64) with full LP64 (`x86_64-unknown-linux-gnu`) parity, tightly integrated with vendored `simdutf` (`v9.5.1`).

## Key Milestones (CI-Verified)

- **Official WebAssembly Spec Testsuite (`WebAssembly/testsuite`)**: **`62,664` passed, `0` failed, `0` skipped** (**`100.0%`** of all `62,664` directives across 258 `.wast` files) verified natively on **both** `x86_64 LP64` and `x86_64-unknown-linux-gnux32` (QEMU Gentoo x32 VM) with `--strict-all --min-passed 62664`.
- **Sightglass Tier-1 vs. Tier-2 A/B Benchmarks (12 benchmarks)**: **`11.99x – 13.09x` geometric mean speedup** (99% CI, cycles), reaching **`111x+`** on `simd-v128`, **`42x+`** on `simd-f32x4-mem`, **`33x+`** on `simd-i32x4-mem`, and **`29x+`** on `simd-f64x2-mem`.
- **True O(1)-stack tail calls**: Direct register-allocated `jmp` lowering for `return_call`, `return_call_indirect`, and `return_call_ref` in both Tier-1 and Tier-2 (passing 1,000,000-deep mutual tail recursion in `return_call.wast`).

## Sightglass Tier-1 vs. Tier-2 A/B Results

Measured via [`bytecodealliance/sightglass`](https://github.com/bytecodealliance/sightglass) (`--measure cycles --iters 10`, 99% confidence interval) on `x86_64` CI:

| Benchmark | Workload | Tier-1 Mean (cycles) | Tier-2 Mean (cycles) | Tier-2 Speedup (99% CI) |
| :--- | :--- | ---: | ---: | :--- |
| **Geomean (12)** | Full `wasm-x32.suite` | **4,052,748.51** | **326,362.25** | **11.87x – 12.99x** |
| `simd-v128` | Compile-time folded `i32x4` arithmetic | 15,770,843.40 | 140,743.20 | 111.27x – 112.88x |
| `simd-f32x4-mem` | 4-wide `f32x4` SAXPY memory loop (BCE) | 5,322,629.00 | 133,481.40 | 39.07x – 42.96x |
| `simd-i32x4-mem` | 4-wide `i32x4` transform/checksum (BCE) | 6,731,387.00 | 201,515.60 | 32.99x – 33.72x |
| `simd-f64x2-mem` | 2-wide `f64x2` `mulpd`/`addpd`/`sqrtpd` loop | 9,945,283.40 | 331,351.80 | 27.06x – 30.73x |
| `sum-loop` | 1M-iteration counted `i32` accumulation | 7,880,758.60 | 724,804.60 | 10.36x – 11.24x |
| `sha256-hash` | Multi-function SHA-256 compression rounds | 2,834,291.20 | 362,039.60 | 7.86x – 8.04x |
| `mem-subword` | Sub-word load/store + `memory.size` (BCE) | 920,805.60 | 129,313.60 | 7.08x – 7.83x |
| `chacha20-crypt` | Inlined ChaCha20 quarter-round stream cipher | 2,324,930.40 | 357,856.20 | 6.00x – 6.77x |
| `lz-rle-scan` | Byte-run + `f32` scoring scanner | 2,040,779.00 | 348,834.20 | 5.74x – 5.98x |
| `bitwise-wasm2` | `rotl`/`popcnt`/`clz`/`ctz` loop | 4,000,282.00 | 718,000.40 | 5.42x – 5.70x |
| `tail-call-fmix` | 200k-round `return_call` bit-mixing kernel | 2,452,814.00 | 502,840.00 | 4.56x – 5.49x |
| `f64-kernel` | 2x-unrolled `f64.sqrt` accumulation loop | 3,648,811.40 | 761,113.60 | 3.48x – 6.22x |

## Workspace Layout

- `crates/wasm-x32-simdutf`: Vendored single-header `simdutf` v9.5.1 (`-std=c++17 -O3 -fno-exceptions -fno-rtti`, `-mx32` on x32), flat `extern "C"` shim, SWAR `< 32`-byte ASCII fast path, safe UTF-8/UTF-16LE/Latin-1/Base64 wrappers, and `SimdUtfHelperTable` for direct JIT calls.
- `crates/wasm-x32-frontend`: Streaming Wasm 2.0/3.0 + SIMD + Memory64 + Multi-Memory + GC-type parser with 32-bit typed indices, 8-byte `NameSpan` arena validated via `simdutf`, and zero-copy `BodySpan` slicing.
- `crates/wasm-x32-asm`: 0x67-free x86-64 machine code encoder (all 16 GPRs & 16 XMMs, 64-bit addressing, 16-byte-aligned RIP-relative constant pools, SSE2/SSE4.1/SSE4.2/v128, `call_reg`/`jmp_reg`, `vzeroupper`, `TrapEntry` metadata).
- `crates/wasm-x32-runtime`: Global `VaBudgetManager` (`AtomicU32`), Mode A `LinearMemory` with trailing 64 KiB `PROT_NONE` micro-guard and split-VMA-safe `mmap`+`mprotect` growth, multi-memory & table runtime helpers, staged 2 MiB W^X `CodeSlabAllocator`, cache-line-0-dense `VMContext`, and Linux `SA_SIGINFO | SA_ONSTACK` signal recovery (`SIGSEGV`/`SIGFPE`/`SIGILL`) with `global_asm!` trampolines.
- `crates/wasm-x32-baseline`: Tier-1 single-pass baseline JIT supporting scalar `i32`/`i64`/`f32`/`f64`, multi-value (up to 4 results), `simd128`, Memory64, Multi-Memory, bulk memory/tables, `call_indirect`/`call_ref`, O(1)-stack tail calls (`return_call`/`return_call_indirect`/`return_call_ref`), Wasm 3.0 GC (`struct.*`/`array.*`/`ref.test`/`ref.cast`/`br_on_cast`/`ref.i31`/`ref.eq`), Exception Handling (`try_table`/`throw`/`throw_ref`/`exnref`), Relaxed SIMD, and optional `0xDEAD_BEEF_0000_0000` upper-bit poisoning.
- `crates/wasm-x32-opt`: Tier-2 register-allocating optimizing JIT with 4-GPR integer pinning (`r13`, `rbx`, `rdi`, `rsi`), XMM-resident `f32`/`f64` local pinning (`xmm6..xmm9`), unified scalar+SIMD XMM scratch allocator, Loop Bounds-Check Elimination (BCE), multi-function call inlining, inlined self-tail-call optimization, compile-time SIMD constant folding (`i32x4`/`f32x4`/`f64x2`), and 2x counted `f64` loop unrolling.
- `crates/wasm-x32-wasi`: Zero-copy `GuestMemory::read_utf8_str`, Canonical ABI UTF-8 ↔ UTF-16LE / Latin-1 transcoding, and Base64 helpers with 64-bit bounds and overlap checks.
- `crates/wasm-x32-sightglass`: `BenchApi` `cdylib` (`libwasm_x32_sightglass.so`) for automated Sightglass verification and Tier-1 vs. Tier-2 A/B benchmarking.
- `crates/wasm-x32-spec`: Official `WebAssembly/testsuite` `.wast` runner with `wasmparser::Validator` (`WasmFeatures::WASM3`), cross-module `spectest` & `register` linking, and native `linux-x32` execution.
- `crates/wasm-x32-cli`: CLI runner, differential Tier-1 vs. Tier-2 verifier, VA soak test, and `simdutf`/JIT benchmark driver.

## Quick Start

```bash
# 1. Verify vendored simdutf integrity
(cd crates/wasm-x32-simdutf/csrc && sha256sum -c simdutf.sha256)

# 2. Generate the 12-benchmark Sightglass suite & run workspace tests
python3 scripts/generate-sightglass-benchmarks.py
cargo test --workspace -- --nocapture
cargo run --release --bin wasm-x32-cli

# 3. Run the official WebAssembly spec testsuite (strict mode)
git clone --depth 1 https://github.com/WebAssembly/testsuite third_party/testsuite
cargo run --release -p wasm-x32-spec -- \
  --testsuite-dir third_party/testsuite \
  --strict-all --min-passed 62664

# 4. Cross-compile for Linux x32 ABI
rustup target add x86_64-unknown-linux-gnux32
cargo build --release --target x86_64-unknown-linux-gnux32 --bin wasm-x32-cli --bin wasm-x32-spec -p wasm-x32-sightglass
```
