# Benchmarks

`wasm-x32` is continuously verified and benchmarked in CI using [`bytecodealliance/sightglass`](https://github.com/bytecodealliance/sightglass) across a 12-benchmark WebAssembly 2.0 + SIMD suite (`--measure cycles --iters 10`, 99% confidence interval).

## Sightglass Tier-1 vs. Tier-2 A/B Results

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

## Reproducing Locally

```bash
# 1. Verify vendored simdutf integrity
(cd crates/wasm-x32-simdutf/csrc && sha256sum -c simdutf.sha256)

# 2. Generate the 12-benchmark Sightglass suite & run workspace tests
python3 scripts/generate-sightglass-benchmarks.py
cargo test --workspace -- --nocapture

# 3. Run the CLI differential & micro-benchmark driver
cargo run --release --bin wasm-x32-cli

# 4. Build the Sightglass BenchApi engine (cdylib)
cargo build --release -p wasm-x32-sightglass
```
