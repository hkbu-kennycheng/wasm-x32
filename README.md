# wasm-x32

Two-tier WebAssembly 2.0 + SIMD JIT compiler in Rust optimized for the Linux x32 ABI (`x86_64-unknown-linux-gnux32`, ILP32 on x86-64, with full LP64 `x86_64-unknown-linux-gnu` support for differential testing and benchmarking), tightly integrated with vendored `simdutf` (`v9.5.1`).

## Workspace Layout

- `crates/wasm-x32-simdutf`: Vendored single-header `simdutf` v9.5.1 (`-std=c++17 -O3 -fno-exceptions -fno-rtti`, `-mx32` on x32), flat `extern "C"` shim, SWAR `< 32`-byte ASCII fast path, safe UTF-8/UTF-16LE/Latin-1/Base64 wrappers, and `SimdUtfHelperTable` for direct JIT calls.
- `crates/wasm-x32-frontend`: Streaming Wasm 2.0 + SIMD parser/validator with 32-bit typed indices, 8-byte `NameSpan` arena validated via `simdutf`, zero-copy `BodySpan` slicing, and `MemoryPlan`/`uses_simd128` profiling.
- `crates/wasm-x32-asm`: 0x67-free x86-64 machine code encoder (all 16 GPRs & 16 XMMs, 64-bit addressing, 16-byte-aligned RIP-relative constant pools, `call rel32` relocations, SSE4.2/v128, `vzeroupper`, `TrapEntry` metadata).
- `crates/wasm-x32-runtime`: Global `VaBudgetManager` (`AtomicU32`), Mode A `LinearMemory` with trailing 64 KiB `PROT_NONE` micro-guard and `mprotect`/`mremap` growth, staged 2 MiB W^X `CodeSlabAllocator`, cache-line-0-dense `VMContext`, and Linux `SA_SIGINFO | SA_ONSTACK` signal recovery (`SIGSEGV`/`SIGFPE`/`SIGILL`) with `global_asm!` trampolines.
- `crates/wasm-x32-baseline`: Tier-1 single-pass baseline JIT with scalar `i32`/`i64`, control flow, linear memory, `simd128`, direct JIT `env::utf8_validate` intrinsic calling `x32_simdutf_validate_utf8`, and optional `0xDEAD_BEEF_0000_0000` upper-bit poisoning.
- `crates/wasm-x32-opt`: Tier-2 compact `<= 16`-byte SSA IR (`u32` handles), Constant Folding/GVN, Loop Bounds-Check Elimination (BCE), register-allocated hot loop codegen, and atomic `TieredDispatchSlot`.
- `crates/wasm-x32-wasi`: Zero-copy `GuestMemory::read_utf8_str`, Canonical ABI UTF-8 ↔ UTF-16LE / Latin-1 transcoding, and Base64 helpers with 64-bit bounds and overlap checks.
- `crates/wasm-x32-cli`: CLI runner, differential Tier-1 vs. Tier-2 verifier, VA soak test, and `simdutf`/JIT benchmark driver.

## Quick Start

```bash
bash crates/wasm-x32-simdutf/verify-simdutf.sh
cargo test --workspace -- --nocapture
cargo run --release --bin wasm-x32-cli
```
