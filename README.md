# wasm-x32

A fast, two-tier **WebAssembly 3.0 JIT engine** written in Rust for Linux `x86_64` — supporting standard **LP64**, **fully static `musl`**, and the **Linux x32 ABI** (`x86_64-unknown-linux-gnux32`).

- **100% WebAssembly 3.0 Spec Compliant**: `62,664 / 62,664` assertions passing (`0` failed, `0` skipped) across all 258 official `.wast` files on both LP64 and `x32`.
- **Full Modern Wasm Support**: Core Wasm 2.0/3.0, SIMD128, Relaxed SIMD, Memory64, Multi-Memory, Multi-Value, Tail Calls, Garbage Collection (GC), and Exception Handling.
- **Two-Tier JIT**: Fast single-pass baseline compiler (Tier-1) paired with a register-allocating optimizing compiler (Tier-2) delivering ~12× geometric mean speedup on Sightglass benchmarks.
- **Zero-Dependency Static Builds**: Portable static-PIE Linux binaries (`musl`) with no external shared library requirements.

## Installation

Download a prebuilt archive from the [latest release (`v0.2.0`)](https://github.com/hkbu-kennycheng/wasm-x32/releases/tag/v0.2.0):

| Target | Archive | Includes |
| :--- | :--- | :--- |
| **Linux `x86_64` Static (`musl`)** *(recommended)* | [`wasm-x32-v0.2.0-linux-x86_64-static-musl.tar.gz`](https://github.com/hkbu-kennycheng/wasm-x32/releases/download/v0.2.0/wasm-x32-v0.2.0-linux-x86_64-static-musl.tar.gz) ([`.sha256`](https://github.com/hkbu-kennycheng/wasm-x32/releases/download/v0.2.0/wasm-x32-v0.2.0-linux-x86_64-static-musl.tar.gz.sha256)) | `wasm-x32-cli`, `wasm-x32-spec` (zero shared-lib deps) |
| **Linux `x86_64` LP64 (`gnu`)** | [`wasm-x32-v0.2.0-linux-x86_64-lp64.tar.gz`](https://github.com/hkbu-kennycheng/wasm-x32/releases/download/v0.2.0/wasm-x32-v0.2.0-linux-x86_64-lp64.tar.gz) ([`.sha256`](https://github.com/hkbu-kennycheng/wasm-x32/releases/download/v0.2.0/wasm-x32-v0.2.0-linux-x86_64-lp64.tar.gz.sha256)) | `wasm-x32-cli`, `wasm-x32-spec`, `libwasm_x32_sightglass.so` |
| **Linux `x86_64` x32 (`gnux32`)** | [`wasm-x32-v0.2.0-linux-x86_64-x32.tar.gz`](https://github.com/hkbu-kennycheng/wasm-x32/releases/download/v0.2.0/wasm-x32-v0.2.0-linux-x86_64-x32.tar.gz) ([`.sha256`](https://github.com/hkbu-kennycheng/wasm-x32/releases/download/v0.2.0/wasm-x32-v0.2.0-linux-x86_64-x32.tar.gz.sha256)) | `wasm-x32-cli`, `wasm-x32-spec`, `libwasm_x32_sightglass.so` |
| **Linux `x86_64` x32 Static (`gnux32`)** | [`wasm-x32-v0.2.0-linux-x86_64-x32-static.tar.gz`](https://github.com/hkbu-kennycheng/wasm-x32/releases/download/v0.2.0/wasm-x32-v0.2.0-linux-x86_64-x32-static.tar.gz) ([`.sha256`](https://github.com/hkbu-kennycheng/wasm-x32/releases/download/v0.2.0/wasm-x32-v0.2.0-linux-x86_64-x32-static.tar.gz.sha256)) | `wasm-x32-cli`, `wasm-x32-spec` (static ELF32 x32, zero shared-lib deps) |

Example (static Linux `x86_64`):

```bash
curl -LO https://github.com/hkbu-kennycheng/wasm-x32/releases/download/v0.2.0/wasm-x32-v0.2.0-linux-x86_64-static-musl.tar.gz
curl -LO https://github.com/hkbu-kennycheng/wasm-x32/releases/download/v0.2.0/wasm-x32-v0.2.0-linux-x86_64-static-musl.tar.gz.sha256
sha256sum -c wasm-x32-v0.2.0-linux-x86_64-static-musl.tar.gz.sha256
tar -xzf wasm-x32-v0.2.0-linux-x86_64-static-musl.tar.gz
cd wasm-x32-v0.2.0-linux-x86_64-static-musl
```

## Quick Usage

### Run the built-in self-test & benchmark CLI

```bash
./wasm-x32-cli
```

Runs `simdutf` UTF-8 throughput checks, a differential Tier-1 vs. Tier-2 JIT benchmark, and a virtual-address soak test.

### Run WebAssembly `.wast` test suites

```bash
git clone --depth 1 https://github.com/WebAssembly/testsuite third_party/testsuite
./wasm-x32-spec --testsuite-dir third_party/testsuite --strict-all --min-passed 62664
```

### Build from Source

Requires Rust (stable) and a C++17 compiler (`g++`):

```bash
cargo build --release --bin wasm-x32-cli --bin wasm-x32-spec
```

For fully static `musl` or Linux `x32` cross-compilation instructions, see [`docs/spec-conformance.md`](docs/spec-conformance.md).

## Documentation

- **[Architecture & Workspace Crates](docs/architecture.md)** — Crate layout, Tier-1/Tier-2 JIT design, x32 ABI, memory guards, and `simdutf` integration.
- **[Benchmarks](docs/benchmarks.md)** — Sightglass Tier-1 vs. Tier-2 A/B performance results and reproduction guide.
- **[Spec Conformance & Building](docs/spec-conformance.md)** — Official WebAssembly 3.0 testsuite results (`62,664 / 62,664`), supported proposals, and cross-compilation for `musl` and `x32`.

## License

Dual-licensed under MIT or Apache-2.0.
