# Spec Conformance & Cross-Compilation

## Official WebAssembly Spec Testsuite (`WebAssembly/testsuite`)

CI enforces strict zero-failure execution across the full upstream [`WebAssembly/testsuite`](https://github.com/WebAssembly/testsuite) on **both** native `x86_64` LP64 and `x86_64-unknown-linux-gnux32` (running inside a QEMU Gentoo x32 VM):

- **Result**: **`62,664` passed, `0` failed, `0` skipped** (**`100.0%`** across all **258 `.wast` files**)
- **CI gate**: `--strict-all --min-passed 62664`

### Supported WebAssembly 2.0 / 3.0 Proposals

- Core WebAssembly 1.0 / 2.0 / 3.0
- Fixed-width **SIMD128** & **Relaxed SIMD**
- **Memory64** & **Multi-Memory**
- **Bulk Memory** & **Reference Types**
- **Multi-Value** (arbitrary result counts)
- **Extended Constant Expressions**
- **Tail Calls** (`return_call`, `return_call_indirect`, `return_call_ref`)
- **Garbage Collection (GC)** (`struct.*`, `array.*`, `i31`, `ref.test`, `ref.cast`, `br_on_cast`, ISO-recursive `rec`/`sub`/`final` subtyping)
- **Exception Handling** (`try_table`, `throw`, `throw_ref`, `exnref`, `tag` imports/exports)

## Running the Spec Testsuite

```bash
git clone --depth 1 https://github.com/WebAssembly/testsuite third_party/testsuite
cargo run --release -p wasm-x32-spec -- \
  --testsuite-dir third_party/testsuite \
  --strict-all --min-passed 62664
```

## Cross-Compilation

### Fully Static Linux `x86_64` (`musl`)

```bash
sudo apt-get install -y musl-tools
rustup target add x86_64-unknown-linux-musl
RUSTFLAGS="-C target-feature=+crt-static" \
  cargo build --release --target x86_64-unknown-linux-musl \
  --bin wasm-x32-cli --bin wasm-x32-spec
```

### Linux x32 ABI (`x86_64-unknown-linux-gnux32`)

```bash
sudo apt-get install -y g++-multilib
rustup target add x86_64-unknown-linux-gnux32
cargo build --release --target x86_64-unknown-linux-gnux32 \
  -p wasm-x32-cli -p wasm-x32-spec -p wasm-x32-sightglass
```

### Fully Static Linux x32 (`x86_64-unknown-linux-gnux32`)

```bash
sudo apt-get install -y g++-multilib
rustup target add x86_64-unknown-linux-gnux32
RUSTFLAGS="-C target-feature=+sse4.2,+popcnt,+bmi1,+bmi2,+crt-static -C relocation-model=static -C link-arg=-mx32 -C link-arg=-static" \
  cargo build --release --target x86_64-unknown-linux-gnux32 \
  --bin wasm-x32-cli --bin wasm-x32-spec
```
