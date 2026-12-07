//! Streaming WebAssembly 2.0 + SIMD binary parser and validator with compact 32-bit
//! typed indices, a contiguous UTF-8 name arena, and `wasm-x32-simdutf` string validation.

use std::fmt;
use wasm_x32_simdutf::validate_utf8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FuncIdx(pub u32);
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TypeIdx(pub u32);
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MemIdx(pub u32);
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GlobalIdx(pub u32);
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TableIdx(pub u32);

/// Compact 8-byte string reference into `ModuleInfo::name_arena` (vs 24-byte LP64 `String`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NameSpan {
    pub offset: u32,
    pub len: u32,
}

/// Zero-copy slice of a function body in the original Wasm binary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BodySpan {
    pub offset: u32,
    pub len: u32,
    pub uses_simd128: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValType {
    I32,
    I64,
    F32,
    F64,
    V128,
    FuncRef,
    ExternRef,
}

impl ValType {
    fn from_byte(b: u8) -> Result<Self, DecodeError> {
        match b {
            0x7F => Ok(Self::I32),
            0x7E => Ok(Self::I64),
            0x7D => Ok(Self::F32),
            0x7C => Ok(Self::F64),
            0x7B => Ok(Self::V128),
            0x70 | 0x72 => Ok(Self::FuncRef),
            0x6F | 0x6E | 0x6D | 0x6C | 0x6B | 0x6A | 0x69 | 0x71 | 0x73 | 0x74 => Ok(Self::ExternRef),
            other => Err(DecodeError::InvalidValType(other)),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageType {
    I8,
    I16,
    Val(ValType),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GcTypeDef {
    Func,
    Struct(Vec<StorageType>),
    Array(StorageType),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FuncType {
    pub params: Vec<ValType>,
    pub results: Vec<ValType>,
    pub rec_group_tag: u64,
}

impl FuncType {
    pub fn canonical_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        let mix = |h: &mut u64, b: u8| {
            *h ^= b as u64;
            *h = h.wrapping_mul(0x100000001b3);
        };
        let vt_tag = |v: ValType| -> u8 {
            match v {
                ValType::I32 => 1,
                ValType::I64 => 2,
                ValType::F32 => 3,
                ValType::F64 => 4,
                ValType::V128 => 5,
                ValType::FuncRef => 6,
                ValType::ExternRef => 7,
            }
        };
        for &p in &self.params {
            mix(&mut h, vt_tag(p));
        }
        mix(&mut h, 0xFF);
        for &r in &self.results {
            mix(&mut h, vt_tag(r));
        }
        if self.rec_group_tag != 0 {
            for b in self.rec_group_tag.to_le_bytes() {
                mix(&mut h, b);
            }
        }
        h
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryGuardMode {
    /// Default x32 mode: explicit bounds check + 64 KiB trailing PROT_NONE micro-guard.
    MicroGuard64K,
    /// Power-of-two masking mode when memory is bounded and fixed.
    Pow2Mask,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryPlan {
    pub min_pages: u32,
    pub max_pages: Option<u32>,
    pub mode: MemoryGuardMode,
    pub is_memory64: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConstOp {
    I32(i32),
    I64(i64),
    GlobalGet(u32),
    I32Add,
    I32Sub,
    I32Mul,
    I64Add,
    I64Sub,
    I64Mul,
    RefI31,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GlobalInitExpr {
    Const,
    Val(i64),
    GlobalRef(u32),
    Extended(Vec<ConstOp>),
    ArrayNewDefault { type_idx: u32, len: u32 },
    ArrayNew { type_idx: u32, init_val: i64, len: u32 },
    ArrayNewFixed { type_idx: u32, vals: Vec<i64> },
    StructNewDefault { type_idx: u32 },
    StructNew { type_idx: u32, vals: Vec<i64> },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RefTypeInfo {
    pub nullable: bool,
    pub heap: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlobalDecl {
    pub val_type: ValType,
    pub ref_type: Option<RefTypeInfo>,
    pub mutable: bool,
    pub init_i64: i64,
    pub init_hi64: i64,
    pub init_global_ref: Option<u32>,
    pub init_gc: GlobalInitExpr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImportKind {
    Func(TypeIdx),
    Memory(MemoryPlan),
    Global { val_type: ValType, ref_type: Option<RefTypeInfo>, mutable: bool },
    Table { min: u32, max: Option<u32>, is_table64: bool, elem_ref_type: Option<RefTypeInfo> },
    Tag(TypeIdx),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImportDecl {
    pub module: NameSpan,
    pub field: NameSpan,
    pub kind: ImportKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportKind {
    Func(FuncIdx),
    Table(TableIdx),
    Memory(MemIdx),
    Global(GlobalIdx),
    Tag(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExportDecl {
    pub name: NameSpan,
    pub kind: ExportKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TablePlan {
    pub min: u32,
    pub max: Option<u32>,
    pub elem_type: u8,
    pub elem_ref_type: Option<RefTypeInfo>,
    pub is_table64: bool,
    pub init_expr: Option<GlobalInitExpr>,
}

#[derive(Debug, Clone)]
pub struct ElemSegment {
    pub table_idx: u32,
    pub offset: u32,
    pub offset_expr: GlobalInitExpr,
    pub items: Vec<GlobalInitExpr>,
    pub is_passive: bool,
}

#[derive(Debug, Clone)]
pub struct DataSegment {
    pub mem_idx: MemIdx,
    pub offset: u64,
    pub offset_expr: GlobalInitExpr,
    pub data_offset: u32,
    pub data_len: u32,
    pub is_passive: bool,
}

#[derive(Debug, Clone)]
pub struct ModuleInfo {
    pub types: Vec<FuncType>,
    pub gc_types: Vec<GcTypeDef>,
    pub type_supers: Vec<Option<u32>>,
    pub type_hashes: Vec<u64>,
    pub imports: Vec<ImportDecl>,
    pub num_imported_funcs: u32,
    pub num_imported_tags: u32,
    pub tags: Vec<TypeIdx>,
    pub func_types: Vec<TypeIdx>,
    pub tables: Vec<TablePlan>,
    pub memories: Vec<MemoryPlan>,
    pub globals: Vec<GlobalDecl>,
    pub global_alias: Vec<u32>,
    pub exports: Vec<ExportDecl>,
    pub start_func: Option<FuncIdx>,
    pub bodies: Vec<BodySpan>,
    pub elem_segments: Vec<ElemSegment>,
    pub data_segments: Vec<DataSegment>,
    pub name_arena: Vec<u8>,
    pub any_simd128: bool,
}

impl ModuleInfo {
    #[inline]
    pub fn name(&self, span: NameSpan) -> &str {
        let start = span.offset as usize;
        let end = start + span.len as usize;
        // All spans in name_arena were validated with simdutf::validate_utf8.
        unsafe { core::str::from_utf8_unchecked(&self.name_arena[start..end]) }
    }

    pub fn find_export_func(&self, name: &str) -> Option<FuncIdx> {
        for exp in &self.exports {
            if self.name(exp.name) == name {
                if let ExportKind::Func(idx) = exp.kind {
                    return Some(idx);
                }
            }
        }
        None
    }

    pub fn global_type_of(&self, global_idx: u32) -> Option<ValType> {
        let mut imp_i = 0u32;
        for imp in &self.imports {
            if let ImportKind::Global { val_type, .. } = imp.kind {
                if imp_i == global_idx {
                    return Some(val_type);
                }
                imp_i += 1;
            }
        }
        let local_i = global_idx.checked_sub(imp_i)? as usize;
        self.globals.get(local_i).map(|g| g.val_type)
    }

    pub fn tag_type_of(&self, tag_idx: u32) -> Option<&FuncType> {
        let mut imp_t = 0u32;
        for imp in &self.imports {
            if let ImportKind::Tag(ti) = imp.kind {
                if imp_t == tag_idx {
                    return self.types.get(ti.0 as usize);
                }
                imp_t += 1;
            }
        }
        let local_t = tag_idx.checked_sub(imp_t)? as usize;
        let ti = self.tags.get(local_t)?;
        self.types.get(ti.0 as usize)
    }

    pub fn func_type_of(&self, idx: FuncIdx) -> Option<&FuncType> {
        let i = idx.0 as usize;
        let mut import_fi = 0usize;
        for imp in &self.imports {
            if let ImportKind::Func(ti) = imp.kind {
                if import_fi == i {
                    return self.types.get(ti.0 as usize);
                }
                import_fi += 1;
            }
        }
        let local_idx = i.checked_sub(self.num_imported_funcs as usize)?;
        let ti = self.func_types.get(local_idx)?;
        self.types.get(ti.0 as usize)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodeError {
    UnexpectedEof,
    BadMagic,
    UnsupportedVersion(u32),
    InvalidSectionId(u8),
    InvalidUtf8 { offset: usize },
    InvalidValType(u8),
    InvalidLeb128,
    InvalidTypeTag(u8),
    InvalidLimitsFlag(u8),
    SectionOrder,
    FunctionCodeCountMismatch { funcs: usize, bodies: usize },
    InvalidExportKind(u8),
    InvalidImportKind(u8),
    DuplicateExport(String),
    MemoryLimitExceeded(u32),
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self)
    }
}

impl std::error::Error for DecodeError {}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    #[inline]
    fn read_u8(&mut self) -> Result<u8, DecodeError> {
        if self.pos >= self.bytes.len() {
            return Err(DecodeError::UnexpectedEof);
        }
        let b = self.bytes[self.pos];
        self.pos += 1;
        Ok(b)
    }

    #[inline]
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], DecodeError> {
        let end = self.pos.checked_add(n).ok_or(DecodeError::UnexpectedEof)?;
        if end > self.bytes.len() {
            return Err(DecodeError::UnexpectedEof);
        }
        let s = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_u32_leb(&mut self) -> Result<u32, DecodeError> {
        let mut result = 0u32;
        let mut shift = 0u32;
        for _ in 0..5 {
            let b = self.read_u8()?;
            result |= ((b & 0x7F) as u32) << shift;
            if (b & 0x80) == 0 {
                return Ok(result);
            }
            shift += 7;
        }
        Err(DecodeError::InvalidLeb128)
    }

    fn read_i64_leb(&mut self) -> Result<i64, DecodeError> {
        let mut result = 0i64;
        let mut shift = 0u32;
        for _ in 0..10 {
            let b = self.read_u8()?;
            result |= ((b & 0x7F) as i64) << shift;
            shift += 7;
            if (b & 0x80) == 0 {
                if shift < 64 && (b & 0x40) != 0 {
                    result |= !0i64 << shift;
                }
                return Ok(result);
            }
        }
        Err(DecodeError::InvalidLeb128)
    }

    fn read_u64_leb(&mut self) -> Result<u64, DecodeError> {
        let mut result = 0u64;
        let mut shift = 0u32;
        for _ in 0..10 {
            let b = self.read_u8()?;
            result |= ((b & 0x7F) as u64) << shift;
            if (b & 0x80) == 0 {
                return Ok(result);
            }
            shift += 7;
        }
        Err(DecodeError::InvalidLeb128)
    }

    fn read_limits_ex(&mut self) -> Result<(u32, Option<u32>, bool), DecodeError> {
        let flag = self.read_u8()?;
        match flag {
            0x00 => {
                let min = self.read_u32_leb()?;
                Ok((min, None, false))
            }
            0x01 => {
                let min = self.read_u32_leb()?;
                let max = self.read_u32_leb()?;
                if min > max {
                    return Err(DecodeError::MemoryLimitExceeded(min));
                }
                Ok((min, Some(max), false))
            }
            0x04 => {
                let min = self.read_u64_leb()?;
                if min > 65536 {
                    return Err(DecodeError::MemoryLimitExceeded(min.min(u32::MAX as u64) as u32));
                }
                Ok((min as u32, None, true))
            }
            0x05 => {
                let min = self.read_u64_leb()?;
                let max = self.read_u64_leb()?;
                if min > max || min > 65536 {
                    return Err(DecodeError::MemoryLimitExceeded(min.min(u32::MAX as u64) as u32));
                }
                Ok((min as u32, Some(max.min(65536) as u32), true))
            }
            other => Err(DecodeError::InvalidLimitsFlag(other)),
        }
    }

    fn read_val_type_ex(&mut self) -> Result<(ValType, Option<RefTypeInfo>), DecodeError> {
        let b = self.read_u8()?;
        if b == 0x63 || b == 0x64 {
            let ht = self.read_i64_leb()?;
            Ok((ValType::FuncRef, Some(RefTypeInfo { nullable: b == 0x63, heap: ht })))
        } else {
            let vt = ValType::from_byte(b)?;
            let rt = match b {
                0x70 => Some(RefTypeInfo { nullable: true, heap: -16 }),
                0x6F => Some(RefTypeInfo { nullable: true, heap: -17 }),
                0x6E => Some(RefTypeInfo { nullable: true, heap: -18 }),
                0x6D => Some(RefTypeInfo { nullable: true, heap: -19 }),
                0x6C => Some(RefTypeInfo { nullable: true, heap: -20 }),
                0x6B => Some(RefTypeInfo { nullable: true, heap: -21 }),
                0x6A => Some(RefTypeInfo { nullable: true, heap: -22 }),
                0x69 => Some(RefTypeInfo { nullable: true, heap: -23 }),
                0x71 => Some(RefTypeInfo { nullable: true, heap: -15 }),
                0x72 => Some(RefTypeInfo { nullable: true, heap: -14 }),
                0x73 => Some(RefTypeInfo { nullable: true, heap: -13 }),
                0x74 => Some(RefTypeInfo { nullable: true, heap: -12 }),
                _ => None,
            };
            Ok((vt, rt))
        }
    }

    fn read_offset_expr(&mut self) -> Result<(u64, GlobalInitExpr), DecodeError> {
        let mut ops: Vec<ConstOp> = Vec::new();
        let mut simple_val = 0u64;
        let mut has_ext = false;
        loop {
            let op = self.read_u8()?;
            match op {
                0x0B => break,
                0x41 => {
                    let v = self.read_i64_leb()? as i32;
                    simple_val = (v as u32) as u64;
                    ops.push(ConstOp::I32(v));
                }
                0x42 => {
                    let v = self.read_i64_leb()?;
                    simple_val = v as u64;
                    ops.push(ConstOp::I64(v));
                }
                0x23 => {
                    has_ext = true;
                    ops.push(ConstOp::GlobalGet(self.read_u32_leb()?));
                }
                0x6A => { has_ext = true; ops.push(ConstOp::I32Add); }
                0x6B => { has_ext = true; ops.push(ConstOp::I32Sub); }
                0x6C => { has_ext = true; ops.push(ConstOp::I32Mul); }
                0x7C => { has_ext = true; ops.push(ConstOp::I64Add); }
                0x7D => { has_ext = true; ops.push(ConstOp::I64Sub); }
                0x7E => { has_ext = true; ops.push(ConstOp::I64Mul); }
                other => return Err(DecodeError::InvalidTypeTag(other)),
            }
        }
        if has_ext {
            Ok((0, GlobalInitExpr::Extended(ops)))
        } else {
            Ok((simple_val, GlobalInitExpr::Const))
        }
    }

    fn read_val_type(&mut self) -> Result<ValType, DecodeError> {
        Ok(self.read_val_type_ex()?.0)
    }

    fn read_ref_type_byte(&mut self) -> Result<u8, DecodeError> {
        let b = self.read_u8()?;
        if b == 0x63 || b == 0x64 {
            let _ht = self.read_i64_leb()?;
            Ok(0x70)
        } else {
            Ok(b)
        }
    }

    fn read_limits(&mut self) -> Result<(u32, Option<u32>), DecodeError> {
        let (min, max, _is64) = self.read_limits_ex()?;
        Ok((min, max))
    }

    fn read_name_into(&mut self, arena: &mut Vec<u8>) -> Result<NameSpan, DecodeError> {
        let len = self.read_u32_leb()? as usize;
        let start_pos = self.pos;
        let raw = self.read_bytes(len)?;
        if !validate_utf8(raw) {
            return Err(DecodeError::InvalidUtf8 { offset: start_pos });
        }
        let offset = arena.len() as u32;
        arena.extend_from_slice(raw);
        Ok(NameSpan {
            offset,
            len: len as u32,
        })
    }
}

/// Quick single-pass scan of a function body's opcodes to detect `0xFD` (simd128) usage.
fn body_uses_simd128(body: &[u8]) -> bool {
    let mut r = Reader::new(body);
    let Ok(local_groups) = r.read_u32_leb() else {
        return false;
    };
    for _ in 0..local_groups {
        if r.read_u32_leb().is_err() || r.read_u8().is_err() {
            return false;
        }
    }
    while r.remaining() > 0 {
        let Ok(op) = r.read_u8() else { break };
        if op == 0xFD {
            return true;
        }
        match op {
            0x41 => { let _ = r.read_i64_leb(); }
            0x42 => { let _ = r.read_i64_leb(); }
            0x43 => { let _ = r.read_bytes(4); }
            0x44 => { let _ = r.read_bytes(8); }
            0x28..=0x3E => {
                let _ = r.read_u32_leb();
                let _ = r.read_u32_leb();
            }
            0x0C | 0x0D | 0x10 | 0x20..=0x24 | 0x3F | 0x40 => {
                let _ = r.read_u32_leb();
            }
            0x02..=0x04 => {
                let _ = r.read_u8();
            }
            0x11 => {
                let _ = r.read_u32_leb();
                let _ = r.read_u32_leb();
            }
            0x0E => {
                if let Ok(cnt) = r.read_u32_leb() {
                    for _ in 0..=cnt {
                        let _ = r.read_u32_leb();
                    }
                }
            }
            0xFC => {
                if let Ok(sub) = r.read_u32_leb() {
                    match sub {
                        10 => { let _ = r.read_u32_leb(); let _ = r.read_u32_leb(); }
                        11 => { let _ = r.read_u32_leb(); }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    false
}

/// Parse and validate a WebAssembly 2.0 + SIMD binary into a compact `ModuleInfo`.
pub fn parse_module(wasm: &[u8]) -> Result<ModuleInfo, DecodeError> {
    let mut r = Reader::new(wasm);
    let magic = r.read_bytes(4)?;
    if magic != b"\0asm" {
        return Err(DecodeError::BadMagic);
    }
    let ver_bytes = r.read_bytes(4)?;
    let ver = u32::from_le_bytes(ver_bytes.try_into().unwrap());
    if ver != 1 {
        return Err(DecodeError::UnsupportedVersion(ver));
    }

    let mut info = ModuleInfo {
        types: Vec::new(),
        gc_types: Vec::new(),
        type_supers: Vec::new(),
        type_hashes: Vec::new(),
        imports: Vec::new(),
        num_imported_funcs: 0,
        num_imported_tags: 0,
        tags: Vec::new(),
        func_types: Vec::new(),
        tables: Vec::new(),
        memories: Vec::new(),
        globals: Vec::new(),
        global_alias: Vec::new(),
        exports: Vec::new(),
        start_func: None,
        bodies: Vec::new(),
        elem_segments: Vec::new(),
        data_segments: Vec::new(),
        name_arena: Vec::new(),
        any_simd128: false,
    };

    let mut last_section_id = 0u8;
    let mut seen_exports = std::collections::HashSet::<String>::new();

    while r.remaining() > 0 {
        let sec_id = r.read_u8()?;
        let sec_len = r.read_u32_leb()? as usize;
        let sec_start = r.pos;
        let sec_bytes = r.read_bytes(sec_len)?;

        if sec_id != 0 {
            if sec_id <= last_section_id && sec_id != 12 && sec_id != 13 {
                return Err(DecodeError::SectionOrder);
            }
            if sec_id != 12 && sec_id != 13 {
                last_section_id = sec_id;
            }
        }

        let mut sr = Reader::new(sec_bytes);
        match sec_id {
            0 => {
                // Custom section: validate its name via simdutf.
                let name_span = sr.read_name_into(&mut info.name_arena)?;
                let _ = info.name(name_span);
            }
            1 => {
                // Type section (Wasm 2.0 func + Wasm 3.0 GC struct/array/sub/rec)
                #[derive(Clone)]
                enum CanonRef {
                    Simple(ValType),
                    Typed { nullable: bool, heap: i64 },
                }
                #[derive(Clone)]
                enum CanonStorage {
                    I8,
                    I16,
                    Ref(CanonRef),
                }
                enum CanonKind {
                    Func(Vec<CanonRef>, Vec<CanonRef>),
                    Struct(Vec<(CanonStorage, bool)>),
                    Array(CanonStorage, bool),
                }
                struct RawType {
                    is_final: bool,
                    sup: Option<u32>,
                    kind: CanonKind,
                }
                let read_canon_ref = |sr: &mut Reader<'_>| -> Result<(ValType, CanonRef), DecodeError> {
                    let b = sr.read_u8()?;
                    match b {
                        0x63 | 0x64 => {
                            let heap = sr.read_i64_leb()?;
                            let vt = if heap == -17 || heap == -18 || heap == -19 || heap == -20 || heap == -21 || heap == -22 || heap == -15 || heap == -13 {
                                ValType::ExternRef
                            } else {
                                ValType::FuncRef
                            };
                            Ok((vt, CanonRef::Typed { nullable: b == 0x63, heap }))
                        }
                        _ => {
                            let vt = ValType::from_byte(b)?;
                            Ok((vt, CanonRef::Simple(vt)))
                        }
                    }
                };
                let read_canon_storage = |sr: &mut Reader<'_>| -> Result<(StorageType, CanonStorage), DecodeError> {
                    let b = sr.read_u8()?;
                    match b {
                        0x78 => Ok((StorageType::I8, CanonStorage::I8)),
                        0x77 => Ok((StorageType::I16, CanonStorage::I16)),
                        0x63 | 0x64 => {
                            let heap = sr.read_i64_leb()?;
                            let vt = if heap == -17 || heap == -18 || heap == -19 || heap == -20 || heap == -21 || heap == -22 || heap == -15 || heap == -13 {
                                ValType::ExternRef
                            } else {
                                ValType::FuncRef
                            };
                            Ok((StorageType::Val(vt), CanonStorage::Ref(CanonRef::Typed { nullable: b == 0x63, heap })))
                        }
                        _ => {
                            let vt = ValType::from_byte(b)?;
                            Ok((StorageType::Val(vt), CanonStorage::Ref(CanonRef::Simple(vt))))
                        }
                    }
                };
                let parse_subtype = |sr: &mut Reader<'_>, types: &mut Vec<FuncType>, gc_types: &mut Vec<GcTypeDef>, type_supers: &mut Vec<Option<u32>>, raw_types: &mut Vec<RawType>, rec_tag: u64| -> Result<(), DecodeError> {
                    let mut tag = sr.read_u8()?;
                    let mut is_final = true;
                    let mut sup: Option<u32> = None;
                    if tag == 0x50 || tag == 0x4F {
                        is_final = tag == 0x4F;
                        let n_supers = sr.read_u32_leb()?;
                        for si in 0..n_supers {
                            let s = sr.read_u32_leb()?;
                            if si == 0 { sup = Some(s); }
                        }
                        tag = sr.read_u8()?;
                    }
                    match tag {
                        0x60 => {
                            let n_params = sr.read_u32_leb()?;
                            let mut params = Vec::with_capacity(n_params as usize);
                            let mut c_params = Vec::with_capacity(n_params as usize);
                            for _ in 0..n_params {
                                let (vt, cr) = read_canon_ref(sr)?;
                                params.push(vt);
                                c_params.push(cr);
                            }
                            let n_results = sr.read_u32_leb()?;
                            let mut results = Vec::with_capacity(n_results as usize);
                            let mut c_results = Vec::with_capacity(n_results as usize);
                            for _ in 0..n_results {
                                let (vt, cr) = read_canon_ref(sr)?;
                                results.push(vt);
                                c_results.push(cr);
                            }
                            types.push(FuncType { params, results, rec_group_tag: rec_tag });
                            gc_types.push(GcTypeDef::Func);
                            type_supers.push(sup);
                            raw_types.push(RawType { is_final, sup, kind: CanonKind::Func(c_params, c_results) });
                            Ok(())
                        }
                        0x5F => {
                            let n_fields = sr.read_u32_leb()?;
                            let mut fields = Vec::with_capacity(n_fields as usize);
                            let mut c_fields = Vec::with_capacity(n_fields as usize);
                            for _ in 0..n_fields {
                                let (st, cs) = read_canon_storage(sr)?;
                                let mut_b = sr.read_u8()?;
                                fields.push(st);
                                c_fields.push((cs, mut_b != 0));
                            }
                            types.push(FuncType { params: Vec::new(), results: Vec::new(), rec_group_tag: rec_tag });
                            gc_types.push(GcTypeDef::Struct(fields));
                            type_supers.push(sup);
                            raw_types.push(RawType { is_final, sup, kind: CanonKind::Struct(c_fields) });
                            Ok(())
                        }
                        0x5E => {
                            let (elem, cs) = read_canon_storage(sr)?;
                            let mut_b = sr.read_u8()?;
                            types.push(FuncType { params: Vec::new(), results: Vec::new(), rec_group_tag: rec_tag });
                            gc_types.push(GcTypeDef::Array(elem));
                            type_supers.push(sup);
                            raw_types.push(RawType { is_final, sup, kind: CanonKind::Array(cs, mut_b != 0) });
                            Ok(())
                        }
                        other => Err(DecodeError::InvalidTypeTag(other)),
                    }
                };
                let mut raw_types: Vec<RawType> = Vec::new();
                let mut rec_groups: Vec<(usize, usize)> = Vec::new();
                let count = sr.read_u32_leb()?;
                info.types.reserve(count as usize);
                for _ in 0..count {
                    let peek = sr.bytes.get(sr.pos).copied().ok_or(DecodeError::UnexpectedEof)?;
                    let rec_start = raw_types.len();
                    if peek == 0x4E {
                        let _ = sr.read_u8()?;
                        let rec_n = sr.read_u32_leb()?;
                        for pos_in_rec in 0..rec_n {
                            let tag = if rec_n > 1 {
                                ((rec_n as u64) << 32) | (pos_in_rec as u64 + 1)
                            } else {
                                0
                            };
                            parse_subtype(&mut sr, &mut info.types, &mut info.gc_types, &mut info.type_supers, &mut raw_types, tag)?;
                        }
                        rec_groups.push((rec_start, rec_n as usize));
                    } else {
                        parse_subtype(&mut sr, &mut info.types, &mut info.gc_types, &mut info.type_supers, &mut raw_types, 0)?;
                        rec_groups.push((rec_start, 1));
                    }
                }
                // Compute canonical ISO-recursive type_hashes
                let mix_b = |h: &mut u64, b: u8| {
                    *h ^= b as u64;
                    *h = h.wrapping_mul(0x100000001b3);
                };
                let mix_u64 = |h: &mut u64, v: u64| {
                    for b in v.to_le_bytes() {
                        mix_b(h, b);
                    }
                };
                let vt_byte = |v: ValType| -> u8 {
                    match v {
                        ValType::I32 => 1,
                        ValType::I64 => 2,
                        ValType::F32 => 3,
                        ValType::F64 => 4,
                        ValType::V128 => 5,
                        ValType::FuncRef => 6,
                        ValType::ExternRef => 7,
                    }
                };
                let hash_ref = |h: &mut u64, cr: &CanonRef, rec_start: usize, rec_n: usize, hashes: &[u64]| {
                    match cr {
                        CanonRef::Simple(vt) => mix_b(h, vt_byte(*vt)),
                        CanonRef::Typed { nullable, heap } => {
                            mix_b(h, if *nullable { 0x63 } else { 0x64 });
                            if *heap < 0 {
                                mix_b(h, 0x01);
                                mix_u64(h, *heap as u64);
                            } else {
                                let hi = *heap as usize;
                                if hi >= rec_start && hi < rec_start + rec_n {
                                    mix_b(h, 0x02);
                                    mix_u64(h, (hi - rec_start) as u64);
                                } else {
                                    mix_b(h, 0x03);
                                    mix_u64(h, hashes.get(hi).copied().unwrap_or(0));
                                }
                            }
                        }
                    }
                };
                let hash_storage = |h: &mut u64, cs: &CanonStorage, rec_start: usize, rec_n: usize, hashes: &[u64]| {
                    match cs {
                        CanonStorage::I8 => mix_b(h, 0x78),
                        CanonStorage::I16 => mix_b(h, 0x77),
                        CanonStorage::Ref(cr) => hash_ref(h, cr, rec_start, rec_n, hashes),
                    }
                };
                let mut hashes = vec![0u64; raw_types.len()];
                for (rec_start, rec_n) in rec_groups {
                    let is_simple_func = if rec_n == 1 {
                        let rt = &raw_types[rec_start];
                        if rt.is_final && rt.sup.is_none() {
                            if let CanonKind::Func(ref ps, ref rs) = rt.kind {
                                ps.iter().all(|c| matches!(c, CanonRef::Simple(_)))
                                    && rs.iter().all(|c| matches!(c, CanonRef::Simple(_)))
                            } else {
                                false
                            }
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if is_simple_func {
                        hashes[rec_start] = info.types[rec_start].canonical_hash();
                        continue;
                    }
                    let mut group_h: u64 = 0xcbf29ce484222325;
                    mix_b(&mut group_h, 0x4E);
                    mix_u64(&mut group_h, rec_n as u64);
                    for pos in 0..rec_n {
                        let rt = &raw_types[rec_start + pos];
                        mix_b(&mut group_h, if rt.is_final { 0x4F } else { 0x50 });
                        match rt.sup {
                            None => mix_b(&mut group_h, 0x00),
                            Some(s) => {
                                let si = s as usize;
                                if si >= rec_start && si < rec_start + rec_n {
                                    mix_b(&mut group_h, 0x01);
                                    mix_u64(&mut group_h, (si - rec_start) as u64);
                                } else {
                                    mix_b(&mut group_h, 0x02);
                                    mix_u64(&mut group_h, hashes.get(si).copied().unwrap_or(0));
                                }
                            }
                        }
                        match &rt.kind {
                            CanonKind::Func(ps, rs) => {
                                mix_b(&mut group_h, 0x60);
                                mix_u64(&mut group_h, ps.len() as u64);
                                for p in ps { hash_ref(&mut group_h, p, rec_start, rec_n, &hashes); }
                                mix_u64(&mut group_h, rs.len() as u64);
                                for r in rs { hash_ref(&mut group_h, r, rec_start, rec_n, &hashes); }
                            }
                            CanonKind::Struct(fs) => {
                                mix_b(&mut group_h, 0x5F);
                                mix_u64(&mut group_h, fs.len() as u64);
                                for (cs, m) in fs {
                                    hash_storage(&mut group_h, cs, rec_start, rec_n, &hashes);
                                    mix_b(&mut group_h, *m as u8);
                                }
                            }
                            CanonKind::Array(cs, m) => {
                                mix_b(&mut group_h, 0x5E);
                                hash_storage(&mut group_h, cs, rec_start, rec_n, &hashes);
                                mix_b(&mut group_h, *m as u8);
                            }
                        }
                    }
                    for pos in 0..rec_n {
                        let mut th = group_h;
                        mix_u64(&mut th, pos as u64);
                        if th == 0 { th = 1; }
                        hashes[rec_start + pos] = th;
                    }
                }
                info.type_hashes = hashes;
            }
            2 => {
                // Import section
                let count = sr.read_u32_leb()?;
                info.imports.reserve(count as usize);
                for _ in 0..count {
                    let module = sr.read_name_into(&mut info.name_arena)?;
                    let field = sr.read_name_into(&mut info.name_arena)?;
                    let kind_byte = sr.read_u8()?;
                    let kind = match kind_byte {
                        0x00 => {
                            info.num_imported_funcs += 1;
                            ImportKind::Func(TypeIdx(sr.read_u32_leb()?))
                        }
                        0x01 => {
                            let (_, elem_ref_type) = sr.read_val_type_ex()?;
                            let (min, max, is_table64) = sr.read_limits_ex()?;
                            ImportKind::Table { min, max, is_table64, elem_ref_type }
                        }
                        0x02 => {
                            let (min_pages, max_pages, is_memory64) = sr.read_limits_ex()?;
                            let plan = MemoryPlan {
                                min_pages,
                                max_pages,
                                mode: MemoryGuardMode::MicroGuard64K,
                                is_memory64,
                            };
                            info.memories.push(plan);
                            ImportKind::Memory(plan)
                        }
                        0x03 => {
                            let (val_type, ref_type) = sr.read_val_type_ex()?;
                            let mutable = sr.read_u8()? != 0;
                            ImportKind::Global { val_type, ref_type, mutable }
                        }
                        0x04 => {
                            let _attr = sr.read_u8()?;
                            info.num_imported_tags += 1;
                            ImportKind::Tag(TypeIdx(sr.read_u32_leb()?))
                        }
                        other => return Err(DecodeError::InvalidImportKind(other)),
                    };
                    info.imports.push(ImportDecl {
                        module,
                        field,
                        kind,
                    });
                }
            }
            3 => {
                // Function section
                let count = sr.read_u32_leb()?;
                info.func_types.reserve(count as usize);
                for _ in 0..count {
                    info.func_types.push(TypeIdx(sr.read_u32_leb()?));
                }
            }
            4 => {
                // Table section (supports Wasm 3.0 0x40 0x00 table initializer exprs + table64)
                let count = sr.read_u32_leb()?;
                for _ in 0..count {
                    let peek = sr.bytes.get(sr.pos).copied().ok_or(DecodeError::UnexpectedEof)?;
                    let has_init = if peek == 0x40 {
                        let _ = sr.read_u8()?;
                        let _zero = sr.read_u8()?;
                        true
                    } else {
                        false
                    };
                    let (_, elem_ref_type) = sr.read_val_type_ex()?;
                    let elem_type = 0x70u8;
                    let (min, max, is_table64) = sr.read_limits_ex()?;
                    let init_expr = if has_init {
                        let mut ops: Vec<ConstOp> = Vec::new();
                        let mut simple: Option<GlobalInitExpr> = None;
                        let mut has_ext = false;
                        loop {
                            let op = sr.read_u8()?;
                            match op {
                                0x0B => break,
                                0x41 => { ops.push(ConstOp::I32(sr.read_i64_leb()? as i32)); }
                                0xD0 => { let _ = sr.read_i64_leb()?; simple = Some(GlobalInitExpr::Val(-1i64)); }
                                0xD2 => { simple = Some(GlobalInitExpr::Val(sr.read_u32_leb()? as i64)); }
                                0x23 => {
                                    let gi = sr.read_u32_leb()?;
                                    ops.push(ConstOp::GlobalGet(gi));
                                    simple = Some(GlobalInitExpr::GlobalRef(gi));
                                }
                                0xFB => {
                                    let sub = sr.read_u32_leb()?;
                                    if sub == 28 {
                                        has_ext = true;
                                        ops.push(ConstOp::RefI31);
                                    } else {
                                        return Err(DecodeError::InvalidTypeTag(0xFB));
                                    }
                                }
                                other => return Err(DecodeError::InvalidTypeTag(other)),
                            }
                        }
                        if has_ext {
                            Some(GlobalInitExpr::Extended(ops))
                        } else {
                            simple
                        }
                    } else {
                        None
                    };
                    info.tables.push(TablePlan { min, max, elem_type, elem_ref_type, is_table64, init_expr });
                }
            }
            5 => {
                // Memory section
                let count = sr.read_u32_leb()?;
                for _ in 0..count {
                    let (min_pages, max_pages, is_memory64) = sr.read_limits_ex()?;
                    if min_pages > 65536 {
                        return Err(DecodeError::MemoryLimitExceeded(min_pages));
                    }
                    let mode = match max_pages {
                        Some(m) if m == min_pages && m.is_power_of_two() && m <= 1024 => {
                            MemoryGuardMode::Pow2Mask
                        }
                        _ => MemoryGuardMode::MicroGuard64K,
                    };
                    info.memories.push(MemoryPlan {
                        min_pages,
                        max_pages,
                        mode,
                        is_memory64,
                    });
                }
            }
            6 => {
                // Global section
                let count = sr.read_u32_leb()?;
                for _ in 0..count {
                    let (val_type, ref_type) = sr.read_val_type_ex()?;
                    let mutable = sr.read_u8()? != 0;
                    let mut init_i64 = 0i64;
                    let mut init_hi64 = 0i64;
                    let mut init_global_ref = None;
                    let mut init_gc = GlobalInitExpr::Const;
                    let mut cstack: Vec<i64> = Vec::new();
                    let mut ext_ops: Vec<ConstOp> = Vec::new();
                    let mut has_ext_arith = false;
                    loop {
                        let op = sr.read_u8()?;
                        match op {
                            0x0B => break,
                            0x41 => {
                                let v = sr.read_i64_leb()?;
                                cstack.push(v);
                                ext_ops.push(ConstOp::I32(v as i32));
                            }
                            0x42 => {
                                let v = sr.read_i64_leb()?;
                                cstack.push(v);
                                ext_ops.push(ConstOp::I64(v));
                            }
                            0x43 => cstack.push(u32::from_le_bytes(sr.read_bytes(4)?.try_into().unwrap()) as i64),
                            0x44 => cstack.push(i64::from_le_bytes(sr.read_bytes(8)?.try_into().unwrap())),
                            0xD0 => { let _ = sr.read_i64_leb()?; cstack.push(-1i64); }
                            0xD2 => cstack.push(sr.read_u32_leb()? as i64),
                            0x23 => {
                                let gi = sr.read_u32_leb()?;
                                init_global_ref = Some(gi);
                                cstack.push(0);
                                ext_ops.push(ConstOp::GlobalGet(gi));
                            }
                            0x6A => { has_ext_arith = true; ext_ops.push(ConstOp::I32Add); }
                            0x6B => { has_ext_arith = true; ext_ops.push(ConstOp::I32Sub); }
                            0x6C => { has_ext_arith = true; ext_ops.push(ConstOp::I32Mul); }
                            0x7C => { has_ext_arith = true; ext_ops.push(ConstOp::I64Add); }
                            0x7D => { has_ext_arith = true; ext_ops.push(ConstOp::I64Sub); }
                            0x7E => { has_ext_arith = true; ext_ops.push(ConstOp::I64Mul); }
                            0xFD => {
                                let sub = sr.read_u32_leb()?;
                                if sub != 12 {
                                    return Err(DecodeError::InvalidTypeTag(0xFD));
                                }
                                let b = sr.read_bytes(16)?;
                                let lo = i64::from_le_bytes(b[0..8].try_into().unwrap());
                                init_hi64 = i64::from_le_bytes(b[8..16].try_into().unwrap());
                                cstack.push(lo);
                            }
                            0xFB => {
                                let sub = sr.read_u32_leb()?;
                                match sub {
                                    0 => {
                                        let type_idx = sr.read_u32_leb()?;
                                        let n = match info.gc_types.get(type_idx as usize) {
                                            Some(GcTypeDef::Struct(f)) => f.len(),
                                            _ => return Err(DecodeError::InvalidTypeTag(0xFB)),
                                        };
                                        if cstack.len() < n { return Err(DecodeError::InvalidTypeTag(0xFB)); }
                                        let vals = cstack.split_off(cstack.len() - n);
                                        init_gc = GlobalInitExpr::StructNew { type_idx, vals };
                                        cstack.push(0);
                                    }
                                    1 => {
                                        let type_idx = sr.read_u32_leb()?;
                                        init_gc = GlobalInitExpr::StructNewDefault { type_idx };
                                        cstack.push(0);
                                    }
                                    6 => {
                                        let type_idx = sr.read_u32_leb()?;
                                        let len = cstack.pop().ok_or(DecodeError::InvalidTypeTag(0xFB))? as u32;
                                        let init_val = cstack.pop().ok_or(DecodeError::InvalidTypeTag(0xFB))?;
                                        init_gc = GlobalInitExpr::ArrayNew { type_idx, init_val, len };
                                        cstack.push(0);
                                    }
                                    7 => {
                                        let type_idx = sr.read_u32_leb()?;
                                        let len = cstack.pop().ok_or(DecodeError::InvalidTypeTag(0xFB))? as u32;
                                        init_gc = GlobalInitExpr::ArrayNewDefault { type_idx, len };
                                        cstack.push(0);
                                    }
                                    8 => {
                                        let type_idx = sr.read_u32_leb()?;
                                        let len = sr.read_u32_leb()? as usize;
                                        if cstack.len() < len { return Err(DecodeError::InvalidTypeTag(0xFB)); }
                                        let vals = cstack.split_off(cstack.len() - len);
                                        init_gc = GlobalInitExpr::ArrayNewFixed { type_idx, vals };
                                        cstack.push(0);
                                    }
                                    26 | 27 => {}
                                    28 => {
                                        let v = cstack.pop().ok_or(DecodeError::InvalidTypeTag(0xFB))?;
                                        let tagged = (0x4000_0000_0000_0000u64 | ((v as u32 & 0x7FFF_FFFF) as u64)) as i64;
                                        cstack.push(tagged);
                                        if init_global_ref.is_some() {
                                            has_ext_arith = true;
                                        }
                                        ext_ops.push(ConstOp::RefI31);
                                    }
                                    _ => return Err(DecodeError::InvalidTypeTag(0xFB)),
                                }
                            }
                            other => return Err(DecodeError::InvalidTypeTag(other)),
                        }
                    }
                    if has_ext_arith && matches!(init_gc, GlobalInitExpr::Const) {
                        init_gc = GlobalInitExpr::Extended(ext_ops);
                    }
                    if let Some(&v) = cstack.last() {
                        init_i64 = v;
                    }
                    info.globals.push(GlobalDecl {
                        val_type,
                        ref_type,
                        mutable,
                        init_i64,
                        init_hi64,
                        init_global_ref,
                        init_gc,
                    });
                }
            }
            7 => {
                // Export section
                let count = sr.read_u32_leb()?;
                info.exports.reserve(count as usize);
                for _ in 0..count {
                    let name = sr.read_name_into(&mut info.name_arena)?;
                    let name_str = info.name(name).to_string();
                    if !seen_exports.insert(name_str.clone()) {
                        return Err(DecodeError::DuplicateExport(name_str));
                    }
                    let kind_byte = sr.read_u8()?;
                    let idx = sr.read_u32_leb()?;
                    let kind = match kind_byte {
                        0x00 => ExportKind::Func(FuncIdx(idx)),
                        0x01 => ExportKind::Table(TableIdx(idx)),
                        0x02 => ExportKind::Memory(MemIdx(idx)),
                        0x03 => ExportKind::Global(GlobalIdx(idx)),
                        0x04 => ExportKind::Tag(idx),
                        other => return Err(DecodeError::InvalidExportKind(other)),
                    };
                    info.exports.push(ExportDecl { name, kind });
                }
            }
            8 => {
                info.start_func = Some(FuncIdx(sr.read_u32_leb()?));
            }
            9 => {
                // Element section
                let count = sr.read_u32_leb()?;
                for _ in 0..count {
                    let flags = sr.read_u32_leb()?;
                    match flags {
                        0 => {
                            let (off, offset_expr) = sr.read_offset_expr()?;
                            let n = sr.read_u32_leb()?;
                            let mut items = Vec::with_capacity(n as usize);
                            for _ in 0..n { items.push(GlobalInitExpr::Val(sr.read_u32_leb()? as i64)); }
                            info.elem_segments.push(ElemSegment {
                                table_idx: 0,
                                offset: off as u32,
                                offset_expr,
                                items,
                                is_passive: false,
                            });
                        }
                        1 | 3 => {
                            let _kind = sr.read_u8()?;
                            let n = sr.read_u32_leb()?;
                            let mut items = Vec::with_capacity(n as usize);
                            for _ in 0..n { items.push(GlobalInitExpr::Val(sr.read_u32_leb()? as i64)); }
                            info.elem_segments.push(ElemSegment {
                                table_idx: 0,
                                offset: 0,
                                offset_expr: GlobalInitExpr::Const,
                                items: if flags == 3 { Vec::new() } else { items },
                                is_passive: true,
                            });
                        }
                        2 => {
                            let table_idx = sr.read_u32_leb()?;
                            let (off, offset_expr) = sr.read_offset_expr()?;
                            let _kind = sr.read_u8()?;
                            let n = sr.read_u32_leb()?;
                            let mut items = Vec::with_capacity(n as usize);
                            for _ in 0..n { items.push(GlobalInitExpr::Val(sr.read_u32_leb()? as i64)); }
                            info.elem_segments.push(ElemSegment {
                                table_idx,
                                offset: off as u32,
                                offset_expr,
                                items,
                                is_passive: false,
                            });
                        }
                        4 | 5 | 6 | 7 => {
                            let is_passive = flags == 5 || flags == 7;
                            let table_idx = if flags == 6 { sr.read_u32_leb()? } else { 0 };
                            let (offset, offset_expr) = if !is_passive {
                                let (o, e) = sr.read_offset_expr()?;
                                (o as u32, e)
                            } else {
                                (0, GlobalInitExpr::Const)
                            };
                            if flags != 4 {
                                let _reftype = sr.read_ref_type_byte()?;
                            }
                            let n = sr.read_u32_leb()?;
                            let mut items = Vec::with_capacity(n as usize);
                            for _ in 0..n {
                                let mut cstack: Vec<i64> = Vec::new();
                                let mut item_expr: Option<GlobalInitExpr> = None;
                                loop {
                                    let eop = sr.read_u8()?;
                                    match eop {
                                        0x0B => break,
                                        0x41 => cstack.push(sr.read_i64_leb()?),
                                        0x42 => cstack.push(sr.read_i64_leb()?),
                                        0x43 => cstack.push(u32::from_le_bytes(sr.read_bytes(4)?.try_into().unwrap()) as i64),
                                        0x44 => cstack.push(i64::from_le_bytes(sr.read_bytes(8)?.try_into().unwrap())),
                                        0xD0 => { let _ht = sr.read_i64_leb()?; cstack.push(-1i64); }
                                        0xD2 => cstack.push(sr.read_u32_leb()? as i64),
                                        0x23 => {
                                            let gi = sr.read_u32_leb()?;
                                            item_expr = Some(GlobalInitExpr::GlobalRef(gi));
                                            cstack.push(0);
                                        }
                                        0xFB => {
                                            let sub = sr.read_u32_leb()?;
                                            match sub {
                                                0 => {
                                                    let type_idx = sr.read_u32_leb()?;
                                                    let nf = match info.gc_types.get(type_idx as usize) {
                                                        Some(GcTypeDef::Struct(f)) => f.len(),
                                                        _ => return Err(DecodeError::InvalidTypeTag(0xFB)),
                                                    };
                                                    if cstack.len() < nf { return Err(DecodeError::InvalidTypeTag(0xFB)); }
                                                    let vals = cstack.split_off(cstack.len() - nf);
                                                    item_expr = Some(GlobalInitExpr::StructNew { type_idx, vals });
                                                    cstack.push(0);
                                                }
                                                1 => {
                                                    let type_idx = sr.read_u32_leb()?;
                                                    item_expr = Some(GlobalInitExpr::StructNewDefault { type_idx });
                                                    cstack.push(0);
                                                }
                                                6 => {
                                                    let type_idx = sr.read_u32_leb()?;
                                                    let len = cstack.pop().ok_or(DecodeError::InvalidTypeTag(0xFB))? as u32;
                                                    let init_val = cstack.pop().ok_or(DecodeError::InvalidTypeTag(0xFB))?;
                                                    item_expr = Some(GlobalInitExpr::ArrayNew { type_idx, init_val, len });
                                                    cstack.push(0);
                                                }
                                                7 => {
                                                    let type_idx = sr.read_u32_leb()?;
                                                    let len = cstack.pop().ok_or(DecodeError::InvalidTypeTag(0xFB))? as u32;
                                                    item_expr = Some(GlobalInitExpr::ArrayNewDefault { type_idx, len });
                                                    cstack.push(0);
                                                }
                                                8 => {
                                                    let type_idx = sr.read_u32_leb()?;
                                                    let len = sr.read_u32_leb()? as usize;
                                                    if cstack.len() < len { return Err(DecodeError::InvalidTypeTag(0xFB)); }
                                                    let vals = cstack.split_off(cstack.len() - len);
                                                    item_expr = Some(GlobalInitExpr::ArrayNewFixed { type_idx, vals });
                                                    cstack.push(0);
                                                }
                                                26 | 27 => {}
                                                28 => {
                                                    let v = cstack.pop().ok_or(DecodeError::InvalidTypeTag(0xFB))?;
                                                    let tagged = (0x4000_0000_0000_0000u64 | ((v as u32 & 0x7FFF_FFFF) as u64)) as i64;
                                                    cstack.push(tagged);
                                                }
                                                _ => return Err(DecodeError::InvalidTypeTag(0xFB)),
                                            }
                                        }
                                        other_op => return Err(DecodeError::InvalidTypeTag(other_op)),
                                    }
                                }
                                items.push(item_expr.unwrap_or_else(|| GlobalInitExpr::Val(cstack.last().copied().unwrap_or(-1i64))));
                            }
                            info.elem_segments.push(ElemSegment {
                                table_idx,
                                offset,
                                offset_expr,
                                items: if flags == 7 { Vec::new() } else { items },
                                is_passive,
                            });
                        }
                        other => return Err(DecodeError::InvalidLimitsFlag(other as u8)),
                    }
                }
            }
            12 => {
                // DataCount section (accepted)
            }
            13 => {
                // Tag section (Wasm 3.0 exception handling)
                let count = sr.read_u32_leb()?;
                info.tags.reserve(count as usize);
                for _ in 0..count {
                    let _attr = sr.read_u8()?;
                    info.tags.push(TypeIdx(sr.read_u32_leb()?));
                }
            }
            10 => {
                // Code section: record zero-copy BodySpan slices into `wasm`
                let count = sr.read_u32_leb()?;
                info.bodies.reserve(count as usize);
                for _ in 0..count {
                    let body_len = sr.read_u32_leb()? as usize;
                    let rel_off = sr.pos;
                    let body_slice = sr.read_bytes(body_len)?;
                    let uses_simd128 = body_uses_simd128(body_slice);
                    if uses_simd128 {
                        info.any_simd128 = true;
                    }
                    info.bodies.push(BodySpan {
                        offset: (sec_start + rel_off) as u32,
                        len: body_len as u32,
                        uses_simd128,
                    });
                }
            }
            11 => {
                // Data section
                let count = sr.read_u32_leb()?;
                for _ in 0..count {
                    let mode = sr.read_u32_leb()?;
                    if mode == 0 {
                        let (offset, offset_expr) = sr.read_offset_expr()?;
                        let dlen = sr.read_u32_leb()? as usize;
                        let doff = sec_start + sr.pos;
                        let _ = sr.read_bytes(dlen)?;
                        info.data_segments.push(DataSegment {
                            mem_idx: MemIdx(0),
                            offset,
                            offset_expr,
                            data_offset: doff as u32,
                            data_len: dlen as u32,
                            is_passive: false,
                        });
                    } else if mode == 1 {
                        let dlen = sr.read_u32_leb()? as usize;
                        let doff = sec_start + sr.pos;
                        let _ = sr.read_bytes(dlen)?;
                        info.data_segments.push(DataSegment {
                            mem_idx: MemIdx(0),
                            offset: 0,
                            offset_expr: GlobalInitExpr::Const,
                            data_offset: doff as u32,
                            data_len: dlen as u32,
                            is_passive: true,
                        });
                    } else if mode == 2 {
                        let mem_idx = MemIdx(sr.read_u32_leb()?);
                        let (offset, offset_expr) = sr.read_offset_expr()?;
                        let dlen = sr.read_u32_leb()? as usize;
                        let doff = sec_start + sr.pos;
                        let _ = sr.read_bytes(dlen)?;
                        info.data_segments.push(DataSegment {
                            mem_idx,
                            offset,
                            offset_expr,
                            data_offset: doff as u32,
                            data_len: dlen as u32,
                            is_passive: false,
                        });
                    } else {
                        return Err(DecodeError::InvalidLimitsFlag(mode as u8));
                    }
                }
            }
            other => return Err(DecodeError::InvalidSectionId(other)),
        }
    }

    if info.func_types.len() != info.bodies.len() {
        return Err(DecodeError::FunctionCodeCountMismatch {
            funcs: info.func_types.len(),
            bodies: info.bodies.len(),
        });
    }

    Ok(info)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal_add_wasm() -> Vec<u8> {
        vec![
            0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00,
            // Type section: (i32, i32) -> i32
            0x01, 0x07, 0x01, 0x60, 0x02, 0x7F, 0x7F, 0x01, 0x7F,
            // Func section: 1 func of type 0
            0x03, 0x02, 0x01, 0x00,
            // Export section: "add" -> func 0
            0x07, 0x07, 0x01, 0x03, b'a', b'd', b'd', 0x00, 0x00,
            // Code section: local.get 0, local.get 1, i32.add, end
            0x0A, 0x09, 0x01, 0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6A, 0x0B,
        ]
    }

    #[test]
    fn parses_valid_module_and_rejects_bad_utf8() {
        let bytes = minimal_add_wasm();
        let m = parse_module(&bytes).unwrap();
        assert_eq!(m.types.len(), 1);
        assert_eq!(m.find_export_func("add"), Some(FuncIdx(0)));
        assert_eq!(m.bodies.len(), 1);
        assert!(!m.any_simd128);

        // Corrupt export name with invalid UTF-8 byte 0xFF
        let mut bad = bytes.clone();
        let pos = bad.windows(3).position(|w| w == b"add").unwrap();
        bad[pos] = 0xFF;
        assert!(matches!(parse_module(&bad), Err(DecodeError::InvalidUtf8 { .. })));
    }
}
