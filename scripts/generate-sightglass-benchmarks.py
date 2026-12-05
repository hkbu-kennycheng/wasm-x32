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




def build_multi_func_module(
    extra_types: list[bytes],
    func_type_indices: list[int],
    bodies: list[bytes],
    entry_local_idx: int,
    with_memory: bool = False,
) -> bytes:
    """Build a multi-function Wasm module with bench::start (0), bench::end (1),
    helper functions, and exported `_start`."""
    w = bytearray(b"\x00asm\x01\x00\x00\x00")
    # Type 0: () -> (), Type 1: () -> i32, followed by extra_types (2..)
    all_types = [b"\x60\x00\x00", b"\x60\x00\x01\x7f"] + extra_types
    types_payload = uleb128(len(all_types)) + b"".join(all_types)
    w += section(1, types_payload)

    imp = bytearray(b"\x02")
    imp += encode_str("bench") + encode_str("start") + b"\x00\x00"
    imp += encode_str("bench") + encode_str("end") + b"\x00\x00"
    w += section(2, bytes(imp))

    func_payload = uleb128(len(func_type_indices)) + b"".join(uleb128(ti) for ti in func_type_indices)
    w += section(3, func_payload)

    if with_memory:
        w += section(5, b"\x01\x01\x01\x01")

    entry_func_idx = 2 + entry_local_idx
    if with_memory:
        exp = bytearray(b"\x02")
        exp += encode_str("memory") + b"\x02\x00"
        exp += encode_str("_start") + b"\x00" + uleb128(entry_func_idx)
    else:
        exp = bytearray(b"\x01")
        exp += encode_str("_start") + b"\x00" + uleb128(entry_func_idx)
    w += section(7, bytes(exp))

    code = bytearray(uleb128(len(bodies)))
    for b in bodies:
        code += uleb128(len(b)) + b
    w += section(10, bytes(code))
    return bytes(w)


def rotl32(v: int, r: int) -> int:
    v &= 0xFFFFFFFF
    return ((v << r) | (v >> (32 - r))) & 0xFFFFFFFF


def rotr32(v: int, r: int) -> int:
    v &= 0xFFFFFFFF
    return ((v >> r) | (v << (32 - r))) & 0xFFFFFFFF


def rotr64(v: int, r: int) -> int:
    v &= 0xFFFFFFFFFFFFFFFF
    return ((v >> r) | (v << (64 - r))) & 0xFFFFFFFFFFFFFFFF


def gen_chacha20_crypt():
    """ChaCha20 ARX quarter-round crypto kernel with 6 locals, BCE memory & call inlining."""
    n = 40_000
    # Type 2: (i32, i32) -> i32
    t_ii_i = b"\x60\x02\x7f\x7f\x01\x7f"
    # Func 2: qr_rot16(d, a) = rotl(d ^ a, 16)
    f_rot16 = b"\x00\x20\x00\x20\x01\x73\x41\x10\x77\x0b"
    # Func 3: qr_rot12(b, c) = rotl(b ^ c, 12)
    f_rot12 = b"\x00\x20\x00\x20\x01\x73\x41\x0c\x77\x0b"

    # Func 4 (_start): locals 0=i, 1=acc, 2=a, 3=b, 4=c, 5=d (6 x i32)
    body = bytearray()
    body += b"\x01\x06\x7f"
    # Initialize state seeds
    body += b"\x41" + sleb128(0x61707865) + b"\x21\x02"  # a
    body += b"\x41" + sleb128(0x3320646E) + b"\x21\x03"  # b
    body += b"\x41" + sleb128(0x79622D32) + b"\x21\x04"  # c
    body += b"\x41" + sleb128(0x6B206574) + b"\x21\x05"  # d
    body += b"\x10\x00"  # call bench::start
    body += b"\x02\x40\x03\x40"
    body += b"\x20\x00\x41" + sleb128(n) + b"\x4f\x0d\x01"  # i >=u n -> br 1
    # a += b; d = qr_rot16(d, a)
    body += b"\x20\x02\x20\x03\x6a\x21\x02"
    body += b"\x20\x05\x20\x02\x10\x02\x21\x05"
    # c += d; b = qr_rot12(b, c)
    body += b"\x20\x04\x20\x05\x6a\x21\x04"
    body += b"\x20\x03\x20\x04\x10\x03\x21\x03"
    # a += b; d = rotl(d ^ a, 8); c += d; b = rotl(b ^ c, 7)
    body += b"\x20\x02\x20\x03\x6a\x21\x02"
    body += b"\x20\x05\x20\x02\x73\x41\x08\x77\x21\x05"
    body += b"\x20\x04\x20\x05\x6a\x21\x04"
    body += b"\x20\x03\x20\x04\x73\x41\x07\x77\x21\x03"
    # Store & reload masked word (BCE-eliminated!)
    body += b"\x20\x00\x41" + sleb128(0xFF) + b"\x71\x41\x02\x74"  # (i & 0xFF) << 2
    body += b"\x20\x02\x20\x05\x73\x36\x02\x00"  # i32.store(addr, a ^ d)
    body += b"\x20\x01"
    body += b"\x20\x00\x41" + sleb128(0xFF) + b"\x71\x41\x02\x74"
    body += b"\x28\x02\x00\x6a\x21\x01"  # acc += i32.load(addr)
    body += b"\x20\x00\x41\x01\x6a\x21\x00"  # i += 1
    body += b"\x0c\x00\x0b\x0b"
    body += b"\x10\x01"  # call bench::end
    body += b"\x20\x01\x0b"

    a, b, c, d = 0x61707865, 0x3320646E, 0x79622D32, 0x6B206574
    acc = 0
    for _ in range(n):
        a = (a + b) & 0xFFFFFFFF
        d = rotl32(d ^ a, 16)
        c = (c + d) & 0xFFFFFFFF
        b = rotl32(b ^ c, 12)
        a = (a + b) & 0xFFFFFFFF
        d = rotl32(d ^ a, 8)
        c = (c + d) & 0xFFFFFFFF
        b = rotl32(b ^ c, 7)
        acc = (acc + (a ^ d)) & 0xFFFFFFFF
    wasm = build_multi_func_module([t_ii_i], [2, 2, 1], [f_rot16, f_rot12, bytes(body)], 2, with_memory=True)
    return wasm, to_i32(acc)


def gen_sha256_hash():
    """SHA-256 sigma0/sigma1 + 64-bit i64 mixing crypto kernel with call inlining & BCE."""
    n = 50_000
    # Type 2: (i32) -> i32
    t_i_i = b"\x60\x01\x7f\x01\x7f"
    # Func 2: sigma0(x) = rotr(x, 7) ^ rotr(x, 18) ^ (x >>u 3)
    f_sigma0 = (
        b"\x00"
        b"\x20\x00\x41\x07\x78"
        b"\x20\x00\x41\x12\x78\x73"
        b"\x20\x00\x41\x03\x76\x73\x0b"
    )
    # Func 3: sigma1(x) = rotr(x, 17) ^ rotr(x, 19) ^ (x >>u 10)
    f_sigma1 = (
        b"\x00"
        b"\x20\x00\x41\x11\x78"
        b"\x20\x00\x41\x13\x78\x73"
        b"\x20\x00\x41\x0a\x76\x73\x0b"
    )

    # Func 4 (_start): locals 0=i(i32), 1=w0(i32), 2=w1(i32), 3=h64(i64), 4=mix64(i64)
    body = bytearray()
    body += b"\x02\x03\x7f\x02\x7e"
    body += b"\x41" + sleb128(0x6A09E667) + b"\x21\x01"  # w0
    body += b"\x41" + sleb128(0x3C6EF372) + b"\x21\x02"  # w1
    body += b"\x42" + sleb128(0x01234567) + b"\x21\x03"  # h64
    body += b"\x10\x00"  # call bench::start
    body += b"\x02\x40\x03\x40"
    body += b"\x20\x00\x41" + sleb128(n) + b"\x4f\x0d\x01"
    # w0 = sigma0(w0) + sigma1(w1) + i
    body += b"\x20\x01\x10\x02\x20\x02\x10\x03\x6a\x20\x00\x6a\x21\x01"
    # w1 = (w1 ^ w0) + 0x510E527F
    body += b"\x20\x02\x20\x01\x73\x41" + sleb128(0x510E527F) + b"\x6a\x21\x02"
    # mix64 = i64.extend_i32_u(w0) | (i64.extend_i32_u(w1) << 32)
    body += b"\x20\x01\xad\x20\x02\xad\x42\x20\x86\x84\x21\x04"
    # i64.store((i & 0xFF) << 3, mix64)
    body += b"\x20\x00\x41" + sleb128(0xFF) + b"\x71\x41\x03\x74"
    body += b"\x20\x04\x37\x03\x00"
    # h64 = i64.rotr(h64 ^ i64.load((i & 0xFF) << 3), 13) + 0x9E3779B9
    body += b"\x20\x03"
    body += b"\x20\x00\x41" + sleb128(0xFF) + b"\x71\x41\x03\x74"
    body += b"\x29\x03\x00\x85\x42\x0d\x8a\x42" + sleb128(0x1E3779B9) + b"\x7c\x21\x03"
    body += b"\x20\x00\x41\x01\x6a\x21\x00"
    body += b"\x0c\x00\x0b\x0b"
    body += b"\x10\x01"  # call bench::end
    body += b"\x20\x03\xa7\x0b"  # i32.wrap_i64(h64)

    w0 = 0x6A09E667
    w1 = 0x3C6EF372
    h64 = 0x01234567
    for i in range(n):
        s0 = rotr32(w0, 7) ^ rotr32(w0, 18) ^ (w0 >> 3)
        s1 = rotr32(w1, 17) ^ rotr32(w1, 19) ^ (w1 >> 10)
        w0 = (s0 + s1 + i) & 0xFFFFFFFF
        w1 = ((w1 ^ w0) + 0x510E527F) & 0xFFFFFFFF
        mix64 = w0 | (w1 << 32)
        h64 = (rotr64(h64 ^ mix64, 13) + 0x1E3779B9) & 0xFFFFFFFFFFFFFFFF
    wasm = build_multi_func_module([t_i_i], [2, 2, 1], [f_sigma0, f_sigma1, bytes(body)], 2, with_memory=True)
    return wasm, to_i32(h64 & 0xFFFFFFFF)


def gen_lz_rle_scan():
    """bz2-style RLE + pulldown-cmark-style markup scanner with if/else, local.tee, f32 & call inlining."""
    buf_len = 16_384
    passes = 4
    total = buf_len * passes
    # Type 2: (i32) -> i32
    t_i_i = b"\x60\x01\x7f\x01\x7f"
    # Func 2: is_markup(c) = (c == 35) | (c == 42) | (c == 95) | (c == 96)
    f_is_markup = (
        b"\x00"
        b"\x20\x00\x41\x23\x46"
        b"\x20\x00\x41\x2a\x46\x72"
        b"\x20\x00\x41" + sleb128(95) + b"\x46\x72"
        b"\x20\x00\x41" + sleb128(96) + b"\x46\x72\x0b"
    )

    # Func 3 (_start): locals 0=i(i32), 1=tokens(i32), 2=prev(i32), 3=run(i32), 4=ch(i32), 5=score(f32)
    body = bytearray()
    body += b"\x02\x05\x7f\x01\x7d"
    # Pre-fill 16384-byte buffer BEFORE bench::start:
    # mem[i] = 32 + ((i * 7 + (i >> 3)) & 0x3F)  (produces ASCII 32..95 including '#', '*', '_' & runs)
    body += b"\x02\x40\x03\x40"
    body += b"\x20\x00\x41" + sleb128(buf_len) + b"\x4f\x0d\x01"
    body += b"\x20\x00"
    body += b"\x20\x00\x41\x07\x6c\x20\x00\x41\x03\x76\x6a\x41\x3f\x71\x41\x20\x6a"
    body += b"\x3a\x00\x00"
    body += b"\x20\x00\x41\x01\x6a\x21\x00"
    body += b"\x0c\x00\x0b\x0b"
    body += b"\x41\x00\x21\x00"  # i = 0

    body += b"\x10\x00"  # call bench::start
    body += b"\x02\x40\x03\x40"
    body += b"\x20\x00\x41" + sleb128(total) + b"\x4f\x0d\x01"
    # ch = i32.load8_u(i & 0x3FFF)  (BCE-eliminated!)
    body += b"\x20\x00\x41" + sleb128(buf_len - 1) + b"\x71\x2d\x00\x00\x22\x04"
    # if (ch == prev) { run += 1 } else { prev = ch; run = 1 }
    body += b"\x20\x02\x46\x04\x40"
    body += b"\x20\x03\x41\x01\x6a\x21\x03"
    body += b"\x05"
    body += b"\x20\x04\x21\x02\x41\x01\x21\x03"
    body += b"\x0b"
    # if (is_markup(ch)) { tokens += run; score += f32.convert_i32_s(run) * 0.25f32 }
    body += b"\x20\x04\x10\x02\x04\x40"
    body += b"\x20\x01\x20\x03\x6a\x21\x01"
    body += b"\x20\x05\x20\x03\xb2\x43" + struct.pack("<f", 0.25) + b"\x94\x92\x21\x05"
    body += b"\x0b"
    body += b"\x20\x00\x41\x01\x6a\x21\x00"
    body += b"\x0c\x00\x0b\x0b"
    body += b"\x10\x01"  # call bench::end
    body += b"\x20\x01\x20\x05\xa8\x6a\x0b"  # tokens + i32.trunc_f32_s(score)

    buf = [32 + (((i * 7) + (i >> 3)) & 0x3F) for i in range(buf_len)]
    tokens, prev, run = 0, 0, 0
    score = 0.0
    for i in range(total):
        ch = buf[i & (buf_len - 1)]
        if ch == prev:
            run += 1
        else:
            prev = ch
            run = 1
        if ch in (35, 42, 95, 96):
            tokens = (tokens + run) & 0xFFFFFFFF
            score = struct.unpack("<f", struct.pack("<f", score + float(run) * 0.25))[0]
    wasm = build_multi_func_module([t_i_i], [2, 1], [f_is_markup, bytes(body)], 1, with_memory=True)
    return wasm, to_i32((tokens + int(score)) & 0xFFFFFFFF)




def gen_simd_f32x4_mem():
    """Vectorized 4-wide f32x4 SAXPY memory loop using v128.load/store (BCE) + f32x4.mul/add."""
    n = 50_000
    body = bytearray()
    # Locals: 0=i, 1=acc (2 x i32)
    body += b"\x01\x02\x7f"
    # Pre-seed 256 x 16B vectors in linear memory (4 KiB) BEFORE bench::start
    body += b"\x02\x40\x03\x40"
    body += b"\x20\x00\x41" + sleb128(256) + b"\x4f\x0d\x01"
    body += b"\x20\x00\x41\x04\x74"  # i << 4
    body += b"\xfd\x0c" + struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
    body += b"\xfd\x0b\x04\x00"  # v128.store align=4 offset=0
    body += b"\x20\x00\x41\x01\x6a\x21\x00"
    body += b"\x0c\x00\x0b\x0b"
    body += b"\x41\x00\x21\x00"

    body += b"\x10\x00"  # call bench::start
    body += b"\x02\x40\x03\x40"
    body += b"\x20\x00\x41" + sleb128(n) + b"\x4f\x0d\x01"
    # addr = (i & 0xFF) << 4  (max 4080, +16 = 4096 <= 65536 -> BCE eliminated!)
    # v = f32x4.add(f32x4.mul(v128.load(addr), [1.0, 1.0, 1.0, 1.0]), [0.25, 0.5, 0.75, 1.0])
    # v128.store(addr, v)
    body += b"\x20\x00\x41" + sleb128(0xFF) + b"\x71\x41\x04\x74"
    body += b"\x20\x00\x41" + sleb128(0xFF) + b"\x71\x41\x04\x74"
    body += b"\xfd\x00\x04\x00"  # v128.load
    body += b"\xfd\x0c" + struct.pack("<4f", 1.0, 1.0, 1.0, 1.0)
    body += b"\xfd" + uleb128(230)  # f32x4.mul
    body += b"\xfd\x0c" + struct.pack("<4f", 0.25, 0.5, 0.75, 1.0)
    body += b"\xfd" + uleb128(228)  # f32x4.add
    body += b"\xfd\x0b\x04\x00"  # v128.store
    # acc += i32x4.extract_lane 0 (v128.load(addr))
    body += b"\x20\x01"
    body += b"\x20\x00\x41" + sleb128(0xFF) + b"\x71\x41\x04\x74"
    body += b"\xfd\x00\x04\x00"
    body += b"\xfd\x1b\x00"
    body += b"\x6a\x21\x01"
    body += b"\x20\x00\x41\x01\x6a\x21\x00"
    body += b"\x0c\x00\x0b\x0b"
    body += b"\x10\x01"  # call bench::end
    body += b"\x20\x01\x0b"

    lanes = [1.0] * 256
    acc = 0
    for i in range(n):
        idx = i & 0xFF
        v = struct.unpack("<f", struct.pack("<f", lanes[idx] * 1.0 + 0.25))[0]
        lanes[idx] = v
        bits = struct.unpack("<I", struct.pack("<f", v))[0]
        acc = (acc + bits) & 0xFFFFFFFF
    return build_module(bytes(body), with_memory=True), to_i32(acc)




def gen_tail_call_fmix():
    """Tail-recursive crypto-style bit-mixing kernel exercising Tier-2 return_call TCO."""
    t_ii_i = b"\x60\x02\x7f\x7f\x01\x7f"  # type 2: (i32, i32) -> i32

    # func 2: tail_fmix(n: i32, acc: i32) -> i32
    f_tail = bytearray(b"\x00")  # 0 extra locals
    f_tail += b"\x20\x00\x04\x40"  # if n != 0
    f_tail += b"\x20\x00\x41\x01\x6b"  # n - 1
    f_tail += b"\x20\x01\x20\x00\x6a\x41\x07\x77"  # rotl(acc + n, 7)
    f_tail += b"\x20\x00\x41" + sleb128(to_i32(0x9E3779B9)) + b"\x6c"  # n * 0x9e3779b9
    f_tail += b"\x73"  # xor
    f_tail += b"\x12\x02"  # return_call 2 (self)
    f_tail += b"\x0b"  # end if
    f_tail += b"\x20\x01\x0b"  # return acc

    # func 3: _start() -> i32: 25 rounds * 8000 tail-call steps = 200,000 mixing rounds
    rounds = 25
    depth = 8_000
    body = bytearray(b"\x01\x02\x7f")  # local 0 = r, local 1 = acc
    body += b"\x10\x00"  # call bench::start
    body += b"\x41" + sleb128(0x12345678) + b"\x21\x01"  # acc = 0x12345678
    body += b"\x02\x40\x03\x40"
    body += b"\x20\x00\x41" + sleb128(rounds) + b"\x4f\x0d\x01"
    body += b"\x41" + sleb128(depth) + b"\x20\x01\x10\x02\x21\x01"  # acc = tail_fmix(depth, acc)
    body += b"\x20\x00\x41\x01\x6a\x21\x00"  # r += 1
    body += b"\x0c\x00\x0b\x0b"
    body += b"\x10\x01"  # call bench::end
    body += b"\x20\x01\x0b"

    acc = 0x12345678
    for _ in range(rounds):
        for n in range(depth, 0, -1):
            s = (acc + n) & 0xFFFFFFFF
            rot = ((s << 7) | (s >> 25)) & 0xFFFFFFFF
            acc = (rot ^ ((n * 0x9E3779B9) & 0xFFFFFFFF)) & 0xFFFFFFFF
    wasm = build_multi_func_module([t_ii_i], [2, 1], [bytes(f_tail), bytes(body)], 1, with_memory=False)
    return wasm, to_i32(acc)




def gen_simd_i32x4_mem():
    """Vectorized 4-wide i32x4 memory transform & lane-reduce checksum (BCE + splat + xor + mul + add)."""
    n = 50_000
    body = bytearray()
    # Locals: 0=i, 1=acc (2 x i32)
    body += b"\x01\x02\x7f"
    # Pre-seed 256 x 16B i32x4 vectors in linear memory (4 KiB) BEFORE bench::start
    body += b"\x02\x40\x03\x40"
    body += b"\x20\x00\x41" + sleb128(256) + b"\x4f\x0d\x01"
    body += b"\x20\x00\x41\x04\x74"  # i << 4
    body += b"\x20\x00\xfd\x11"  # i32x4.splat(i)
    body += b"\xfd\x0c" + struct.pack("<4i", 1, 3, 5, 7)
    body += b"\xfd" + uleb128(174)  # i32x4.add
    body += b"\xfd\x0b\x04\x00"  # v128.store
    body += b"\x20\x00\x41\x01\x6a\x21\x00"
    body += b"\x0c\x00\x0b\x0b"
    body += b"\x41\x00\x21\x00"

    body += b"\x10\x00"  # call bench::start
    body += b"\x02\x40\x03\x40"
    body += b"\x20\x00\x41" + sleb128(n) + b"\x4f\x0d\x01"
    # addr = (i & 0xFF) << 4  (max 4080 + 16 = 4096 <= 65536 -> BCE proven!)
    # v = (v128.load(addr) * [3,5,7,11] + i32x4.splat(i)) ^ [0x5a5a5a5a; 4]
    # v128.store(addr, v)
    body += b"\x20\x00\x41" + sleb128(0xFF) + b"\x71\x41\x04\x74"
    body += b"\x20\x00\x41" + sleb128(0xFF) + b"\x71\x41\x04\x74"
    body += b"\xfd\x00\x04\x00"  # v128.load
    body += b"\xfd\x0c" + struct.pack("<4i", 3, 5, 7, 11)
    body += b"\xfd" + uleb128(181)  # i32x4.mul
    body += b"\x20\x00\xfd\x11"  # i32x4.splat(i)
    body += b"\xfd" + uleb128(174)  # i32x4.add
    body += b"\xfd\x0c" + struct.pack("<4i", 0x5A5A5A5A, 0x5A5A5A5A, 0x5A5A5A5A, 0x5A5A5A5A)
    body += b"\xfd" + uleb128(81)   # v128.xor
    body += b"\xfd\x0b\x04\x00"  # v128.store
    # acc += extract_lane 0 (v128.load(addr)) + extract_lane 3 (v128.load(addr))
    body += b"\x20\x01"
    body += b"\x20\x00\x41" + sleb128(0xFF) + b"\x71\x41\x04\x74"
    body += b"\xfd\x00\x04\x00\xfd\x1b\x00\x6a"
    body += b"\x20\x00\x41" + sleb128(0xFF) + b"\x71\x41\x04\x74"
    body += b"\xfd\x00\x04\x00\xfd\x1b\x03\x6a"
    body += b"\x21\x01"
    body += b"\x20\x00\x41\x01\x6a\x21\x00"
    body += b"\x0c\x00\x0b\x0b"
    body += b"\x10\x01"  # call bench::end
    body += b"\x20\x01\x0b"

    lanes = [[(j + 1) & 0xFFFFFFFF, (j + 3) & 0xFFFFFFFF, (j + 5) & 0xFFFFFFFF, (j + 7) & 0xFFFFFFFF] for j in range(256)]
    mults = [3, 5, 7, 11]
    acc = 0
    for i in range(n):
        idx = i & 0xFF
        cur = lanes[idx]
        nxt = [(((cur[k] * mults[k] + i) & 0xFFFFFFFF) ^ 0x5A5A5A5A) for k in range(4)]
        lanes[idx] = nxt
        acc = (acc + nxt[0] + nxt[3]) & 0xFFFFFFFF
    return build_module(bytes(body), with_memory=True), to_i32(acc)




def gen_simd_f64x2_mem():
    """Vectorized 2-wide f64x2 memory kernel using v128.load/store (BCE) + mulpd + addpd + sqrtpd."""
    n = 50_000
    body = bytearray()
    # Locals: group 0: 1 x i32 (local 0 = i), group 1: 1 x f64 (local 1 = acc)
    body += b"\x02\x01\x7f\x01\x7c"
    # Pre-seed 256 x 16B f64x2 vectors in linear memory (4 KiB) BEFORE bench::start
    body += b"\x02\x40\x03\x40"
    body += b"\x20\x00\x41" + sleb128(256) + b"\x4f\x0d\x01"
    body += b"\x20\x00\x41\x04\x74"  # i << 4
    body += b"\xfd\x0c" + struct.pack("<2d", 4.0, 9.0)
    body += b"\xfd\x0b\x04\x00"  # v128.store
    body += b"\x20\x00\x41\x01\x6a\x21\x00"
    body += b"\x0c\x00\x0b\x0b"
    body += b"\x41\x00\x21\x00"

    body += b"\x10\x00"  # call bench::start
    body += b"\x02\x40\x03\x40"
    body += b"\x20\x00\x41" + sleb128(n) + b"\x4f\x0d\x01"
    # addr = (i & 0xFF) << 4
    # v = f64x2.sqrt(f64x2.add(f64x2.mul(v128.load(addr), [1.0, 1.0]), [2.0, 3.0]))
    # v128.store(addr, v)
    body += b"\x20\x00\x41" + sleb128(0xFF) + b"\x71\x41\x04\x74"
    body += b"\x20\x00\x41" + sleb128(0xFF) + b"\x71\x41\x04\x74"
    body += b"\xfd\x00\x04\x00"  # v128.load
    body += b"\xfd\x0c" + struct.pack("<2d", 1.0, 1.0)
    body += b"\xfd" + uleb128(242)  # f64x2.mul
    body += b"\xfd\x0c" + struct.pack("<2d", 2.0, 3.0)
    body += b"\xfd" + uleb128(240)  # f64x2.add
    body += b"\xfd" + uleb128(239)  # f64x2.sqrt
    body += b"\xfd\x0b\x04\x00"  # v128.store
    # acc = acc + f64x2.extract_lane 0 (v128.load(addr)) + f64x2.extract_lane 1 (v128.load(addr))
    body += b"\x20\x01"
    body += b"\x20\x00\x41" + sleb128(0xFF) + b"\x71\x41\x04\x74"
    body += b"\xfd\x00\x04\x00\xfd\x22\x00\xa0"
    body += b"\x20\x00\x41" + sleb128(0xFF) + b"\x71\x41\x04\x74"
    body += b"\xfd\x00\x04\x00\xfd\x22\x01\xa0"
    body += b"\x21\x01"
    body += b"\x20\x00\x41\x01\x6a\x21\x00"
    body += b"\x0c\x00\x0b\x0b"
    body += b"\x10\x01"  # call bench::end
    body += b"\x20\x01\xaa\x0b"  # i32.trunc_f64_s(acc)

    lanes = [[4.0, 9.0] for _ in range(256)]
    acc = 0.0
    for i in range(n):
        idx = i & 0xFF
        x0 = math.sqrt(lanes[idx][0] * 1.0 + 2.0)
        x1 = math.sqrt(lanes[idx][1] * 1.0 + 3.0)
        lanes[idx] = [x0, x1]
        acc = (acc + x0) + x1
    return build_module(bytes(body), with_memory=True), int(acc)


def main():
    out_dir = Path("benchmarks/sightglass")
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("sum-loop", gen_sum_loop),
        ("bitwise-wasm2", gen_bitwise_wasm2),
        ("f64-kernel", gen_f64_kernel),
        ("simd-v128", gen_simd_v128),
        ("mem-subword", gen_mem_subword),
        ("chacha20-crypt", gen_chacha20_crypt),
        ("sha256-hash", gen_sha256_hash),
        ("lz-rle-scan", gen_lz_rle_scan),
        ("simd-f32x4-mem", gen_simd_f32x4_mem),
        ("tail-call-fmix", gen_tail_call_fmix),
        ("simd-i32x4-mem", gen_simd_i32x4_mem),
        ("simd-f64x2-mem", gen_simd_f64x2_mem),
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
