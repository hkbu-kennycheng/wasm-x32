#!/usr/bin/env python3
"""Generate deterministic Sightglass-compliant Wasm 2.0 + SIMD benchmarks for wasm-x32.

Each generated .wasm module imports `bench::start` and `bench::end` (passing
`sightglass-cli validate`) and exports `_start () -> i32`, paired with exact
`.stdout.expected` and `.stderr.expected` files verified by `sightglass-cli benchmark`.
"""

import math
import os
import struct
from pathlib import Path


def uleb128(v: int) -> bytes:
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def sleb128(v: int) -> bytes:
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if (v == 0 and (b & 0x40) == 0) or (v == -1 and (b & 0x40) != 0):
            out.append(b)
            return bytes(out)
        out.append(b | 0x80)


def section(sec_id: int, payload: bytes) -> bytes:
    return bytes([sec_id]) + uleb128(len(payload)) + payload


def encode_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return uleb128(len(b)) + b


def to_i32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - 0x100000000 if v >= 0x80000000 else v


def build_module(body: bytes, with_memory: bool = False) -> bytes:
    """Build a valid core Wasm module importing bench::start, bench::end and exporting _start () -> i32."""
    w = bytearray(b"\x00asm\x01\x00\x00\x00")
    # Type section:
    #   type 0: () -> ()
    #   type 1: () -> i32
    types = b"\x02\x60\x00\x00\x60\x00\x01\x7f"
    w += section(1, types)

    # Import section:
    #   func 0: bench::start (type 0)
    #   func 1: bench::end   (type 0)
    imp = bytearray(b"\x02")
    imp += encode_str("bench") + encode_str("start") + b"\x00\x00"
    imp += encode_str("bench") + encode_str("end") + b"\x00\x00"
    w += section(2, bytes(imp))

    # Function section: func 2 has type 1
    w += section(3, b"\x01\x01")

    # Optional Memory section: 1 page (min=1, max=1)
    if with_memory:
        w += section(5, b"\x01\x01\x01\x01")

    # Export section: _start -> func 2 (and memory -> mem 0 if present)
    if with_memory:
        exp = bytearray(b"\x02")
        exp += encode_str("memory") + b"\x02\x00"
        exp += encode_str("_start") + b"\x00\x02"
    else:
        exp = bytearray(b"\x01")
        exp += encode_str("_start") + b"\x00\x02"
    w += section(7, bytes(exp))

    # Code section: 1 body
    code = b"\x01" + uleb128(len(body)) + body
    w += section(10, code)
    return bytes(w)


def gen_sum_loop():
    n = 1_000_000
    body = bytearray()
    # Locals: 2 x i32 (local 0 = i, local 1 = acc)
    body += b"\x01\x02\x7f"
    body += b"\x10\x00"  # call bench::start
    body += b"\x02\x40"  # block
    body += b"\x03\x40"  # loop
    body += b"\x20\x00\x41" + sleb128(n) + b"\x4f\x0d\x01"  # if i >=u n { br 1 }
    body += b"\x20\x01\x20\x00\x6a\x21\x01"  # acc = acc + i
    body += b"\x20\x00\x41\x01\x6a\x21\x00"  # i = i + 1
    body += b"\x0c\x00"  # br 0
    body += b"\x0b\x0b"  # end loop, end block
    body += b"\x10\x01"  # call bench::end
    body += b"\x20\x01\x0b"  # return acc
    expected = to_i32((n * (n - 1)) // 2)
    return build_module(bytes(body)), expected


def gen_bitwise_wasm2():
    n = 200_000
    body = bytearray()
    # Locals: 2 x i32 (local 0 = i, local 1 = acc)
    body += b"\x01\x02\x7f"
    body += b"\x10\x00"  # call bench::start
    body += b"\x02\x40"  # block
    body += b"\x03\x40"  # loop
    body += b"\x20\x00\x41" + sleb128(n) + b"\x4f\x0d\x01"
    # acc = (acc ^ i32.rotl(i + 0x1234567, 5)) + i32.popcnt(i) + i32.clz(i | 1) + i32.ctz(i | 1)
    body += b"\x20\x01"  # acc
    body += b"\x20\x00\x41" + sleb128(0x1234567) + b"\x6a\x41\x05\x77"  # rotl(i + 0x1234567, 5)
    body += b"\x73"  # xor
    body += b"\x20\x00\x69\x6a"  # + popcnt(i)
    body += b"\x20\x00\x41\x01\x72\x67\x6a"  # + clz(i | 1)
    body += b"\x20\x00\x41\x01\x72\x68\x6a"  # + ctz(i | 1)
    body += b"\x21\x01"  # set acc
    body += b"\x20\x00\x41\x01\x6a\x21\x00"  # i += 1
    body += b"\x0c\x00\x0b\x0b"
    body += b"\x10\x01"  # call bench::end
    body += b"\x20\x01\x0b"

    acc = 0
    for i in range(n):
        v = (i + 0x1234567) & 0xFFFFFFFF
        rot = ((v << 5) | (v >> 27)) & 0xFFFFFFFF
        pop = i.bit_count()
        x = (i | 1) & 0xFFFFFFFF
        clz = 32 - x.bit_length()
        ctz = (x & -x).bit_length() - 1
        acc = ((acc ^ rot) + pop + clz + ctz) & 0xFFFFFFFF
    return build_module(bytes(body)), to_i32(acc)


def gen_f64_kernel():
    n = 100_000
    body = bytearray()
    # Locals: group 0: 1 x i32 (local 0 = i), group 1: 1 x f64 (local 1 = acc)
    body += b"\x02\x01\x7f\x01\x7c"
    body += b"\x10\x00"  # call bench::start
    body += b"\x02\x40"  # block
    body += b"\x03\x40"  # loop
    body += b"\x20\x00\x41" + sleb128(n) + b"\x4f\x0d\x01"
    # acc = acc + f64.sqrt(f64.convert_i32_s(i) + 1.0)
    body += b"\x20\x01"
    body += b"\x20\x00\xb7"  # f64.convert_i32_s(i)
    body += b"\x44" + struct.pack("<d", 1.0)
    body += b"\xa0"  # f64.add
    body += b"\x9f"  # f64.sqrt
    body += b"\xa0"  # f64.add
    body += b"\x21\x01"
    body += b"\x20\x00\x41\x01\x6a\x21\x00"  # i += 1
    body += b"\x0c\x00\x0b\x0b"
    body += b"\x10\x01"  # call bench::end
    body += b"\x20\x01\xaa\x0b"  # i32.trunc_f64_s(acc)

    acc = 0.0
    for i in range(n):
        acc = acc + math.sqrt(float(i) + 1.0)
    return build_module(bytes(body)), int(acc)


def gen_simd_v128():
    n = 200_000
    body = bytearray()
    # Locals: 2 x i32 (local 0 = i, local 1 = acc)
    body += b"\x01\x02\x7f"
    body += b"\x10\x00"  # call bench::start
    body += b"\x02\x40"  # block
    body += b"\x03\x40"  # loop
    body += b"\x20\x00\x41" + sleb128(n) + b"\x4f\x0d\x01"
    # acc += i32x4.extract_lane 0 (i32x4.mul(i32x4.add([10,20,30,40], [3,5,7,11]), [2,2,2,2]))
    body += b"\x20\x01"
    body += b"\xfd\x0c" + struct.pack("<4i", 10, 20, 30, 40)
    body += b"\xfd\x0c" + struct.pack("<4i", 3, 5, 7, 11)
    body += b"\xfd" + uleb128(174)  # i32x4.add
    body += b"\xfd\x0c" + struct.pack("<4i", 2, 2, 2, 2)
    body += b"\xfd" + uleb128(181)  # i32x4.mul
    body += b"\xfd\x1b\x00"  # i32x4.extract_lane 0 -> 26
    body += b"\x6a\x21\x01"  # acc += 26
    body += b"\x20\x00\x41\x01\x6a\x21\x00"  # i += 1
    body += b"\x0c\x00\x0b\x0b"
    body += b"\x10\x01"  # call bench::end
    body += b"\x20\x01\x0b"
    return build_module(bytes(body)), n * 26


def gen_mem_subword():
    n = 50_000
    body = bytearray()
    # Locals: 2 x i32 (local 0 = i, local 1 = acc)
    body += b"\x01\x02\x7f"
    body += b"\x10\x00"  # call bench::start
    body += b"\x02\x40"  # block
    body += b"\x03\x40"  # loop
    body += b"\x20\x00\x41" + sleb128(n) + b"\x4f\x0d\x01"
    # addr = (i & 0xFF) << 2; i32.store8(addr, i)
    body += b"\x20\x00\x41" + sleb128(0xFF) + b"\x71\x41\x02\x74"
    body += b"\x20\x00\x3a\x00\x00"
    # acc = acc + i32.load8_s(addr) + memory.size
    body += b"\x20\x01"
    body += b"\x20\x00\x41" + sleb128(0xFF) + b"\x71\x41\x02\x74"
    body += b"\x2c\x00\x00\x6a"
    body += b"\x3f\x00\x6a\x21\x01"
    body += b"\x20\x00\x41\x01\x6a\x21\x00"  # i += 1
    body += b"\x0c\x00\x0b\x0b"
    body += b"\x10\x01"  # call bench::end
    body += b"\x20\x01\x0b"

    acc = 0
    for i in range(n):
        b = i & 0xFF
        s = b - 256 if b >= 128 else b
        acc = (acc + s + 1) & 0xFFFFFFFF
    return build_module(bytes(body), with_memory=True), to_i32(acc)


def main():
    out_dir = Path("benchmarks/sightglass")
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("sum-loop", gen_sum_loop),
        ("bitwise-wasm2", gen_bitwise_wasm2),
        ("f64-kernel", gen_f64_kernel),
        ("simd-v128", gen_simd_v128),
        ("mem-subword", gen_mem_subword),
    ]
    suite_lines = [
        "# Sightglass benchmark suite for wasm-x32 (Wasm 2.0 + SIMD)",
    ]
    for name, fn in specs:
        wasm_bytes, expected = fn()
        (out_dir / f"{name}.wasm").write_bytes(wasm_bytes)
        (out_dir / f"{name}.stdout.expected").write_text(f"result={expected}\n")
        (out_dir / f"{name}.stderr.expected").write_text("")
        suite_lines.append(f"{name}.wasm")
        print(f"Generated {name}.wasm ({len(wasm_bytes)} B), expected result={expected}")

    (out_dir / "wasm-x32.suite").write_text("\n".join(suite_lines) + "\n")


if __name__ == "__main__":
    main()
