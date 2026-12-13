//! Cranelift-backed `kw_host_jit_*` implementation for `unkernel`'s `kwemu` aarch64 JIT.
//!
//! Each compiled ARM64 basic block is emitted by the guest kernel as a tiny Wasm module
//! importing `env.memory` and `env.table` and exporting function `f`. Each block is compiled
//! once per vCPU by threads beside it, which takes about as long as a short program does, and the
//! guest goes on meanwhile: the function that is in a slot before its block's own does nothing
//! and leaves the block to the interpreter. What is compiled is shared by that CPU's per-task
//! `Store`s, each of which takes it up when its task resumes or, in a task that runs on, when
//! the engine's epoch moves.

use serde::Serialize;
use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;
use wasmtime::{
    format_err, AsContextMut, Engine, Extern, Instance, Module, Ref, Result, SharedMemory, Table,
};

// Matches upstream `JitHost` capability bitmask (`core.mjs`)
const CAP_AVAILABLE: i32 = 1;
const CAP_MEM32: i32 = 2;
const CAP_SHARED: i32 = 8;
const CAP_TABLE: i32 = 16;
const CAP_SIMD: i32 = 32;
pub(crate) const MAX_JIT_MODULE_BYTES: usize = 64 * 1024;
const MAX_JIT_FUNCTIONS: u32 = 8;

/// Runtime statistics for `kwemu` -> Cranelift dynamic guest block compilation.
#[derive(Debug, Clone, Default, Serialize)]
pub struct JitStats {
    pub enabled: bool,
    pub requested: bool,
    pub compiled: u64,
    pub live: u64,
    pub max_live: u64,
    pub freed: u64,
    pub failed: u64,
    pub compile_ms: f64,
    pub max_compile_ms: f64,
    pub bytes: u64,
}

impl std::iter::Sum for JitStats {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::default(), |mut all, cpu| {
            all.enabled |= cpu.enabled;
            all.requested |= cpu.requested;
            all.compiled += cpu.compiled;
            all.live += cpu.live;
            all.max_live += cpu.max_live;
            all.freed += cpu.freed;
            all.failed += cpu.failed;
            all.compile_ms += cpu.compile_ms;
            all.max_compile_ms = all.max_compile_ms.max(cpu.max_compile_ms);
            all.bytes += cpu.bytes;
            all
        })
    }
}

struct JitSlotEntry {
    epoch: u64,
    module: Option<Module>, // None = freed, restore original table entry
}

struct JitInner {
    slots: HashMap<u32, JitSlotEntry>,
    /// Which block each slot waits for. A slot that was freed, or given to another block, has
    /// no use for one that was compiled before.
    awaited: HashMap<u32, u64>,
    asked: u64,
    live_slots: usize,
    stats: JitStats,
}

#[derive(Default)]
pub(crate) struct JitBudget {
    attempts: usize,
    input_bytes: usize,
    native_bytes: usize,
    instances: usize,
}

impl JitBudget {
    fn accepts(&self, len: usize) -> bool {
        len > 0
            && len <= MAX_JIT_MODULE_BYTES
            && self.attempts < 16_384
            && len <= (32 << 20) - self.input_bytes
            && self.instances < 65_536
            && self.native_bytes < 128 << 20
    }
    fn instance(&mut self) -> bool {
        if self.instances >= 65_536 {
            return false;
        }
        self.instances += 1;
        true
    }
}

/// How many threads compile for one vCPU.
const COMPILERS: usize = 3;

/// A block to compile, the slot it is for, and which of the slot's blocks it is.
struct Block {
    wasm: Vec<u8>,
    slot: u32,
    asked: u64,
}

/// JIT table synchronized across one vCPU's kernel task `Store`s via `epoch`.
pub struct SharedJitState {
    enabled: bool,
    compiled: Arc<Compiled>,
    /// The threads that compile, from the first block on.
    compilers: Mutex<Option<mpsc::Sender<Block>>>,
}

/// What the vCPU and the threads that compile for it share.
struct Compiled {
    budget: Arc<Mutex<JitBudget>>,
    epoch: AtomicU64,
    inner: Mutex<JitInner>,
    ended: AtomicBool,
}

impl Drop for SharedJitState {
    fn drop(&mut self) {
        self.compiled.ended.store(true, Ordering::Relaxed);
    }
}

impl Compiled {
    fn work(&self, engine: &Engine, blocks: &Mutex<mpsc::Receiver<Block>>) {
        loop {
            let next = blocks.lock().unwrap().recv();
            let Ok(block) = next else { return };
            if self.ended.load(Ordering::Relaxed) {
                return;
            }
            if self.inner.lock().unwrap().awaited.get(&block.slot) != Some(&block.asked) {
                continue;
            }
            let begun = Instant::now();
            let made = self.make(engine, &block.wasm);
            if self.put(&block, made, begun) {
                engine.increment_epoch();
            }
        }
    }

    fn make(&self, engine: &Engine, wasm: &[u8]) -> Result<Module> {
        validate_jit_wasm(wasm)?;
        let module = Module::new(engine, wasm)?;
        let image = module.image_range();
        let bytes = (image.end as usize).saturating_sub(image.start as usize);
        let mut budget = self.budget.lock().unwrap();
        if bytes > (128 << 20) - budget.native_bytes {
            return Err(format_err!("guest JIT budget exhausted"));
        }
        budget.native_bytes += bytes;
        Ok(module)
    }

    /// Puts a block in its slot, for each task to take up. False when nothing has changed.
    fn put(&self, block: &Block, made: Result<Module>, begun: Instant) -> bool {
        let mut inner = self.inner.lock().unwrap();
        if inner.awaited.get(&block.slot) != Some(&block.asked) {
            return false;
        }
        inner.awaited.remove(&block.slot);
        let Ok(module) = made else {
            inner.stats.failed += 1;
            return false;
        };
        let epoch = self.epoch.load(Ordering::Relaxed) + 1;
        inner.slots.insert(
            block.slot,
            JitSlotEntry {
                epoch,
                module: Some(module),
            },
        );
        inner.live_slots += 1;
        let ms = begun.elapsed().as_secs_f64() * 1000.0;
        let live = inner.live_slots as u64;
        let stats = &mut inner.stats;
        stats.compiled += 1;
        stats.bytes += block.wasm.len() as u64;
        stats.compile_ms += ms;
        stats.max_compile_ms = stats.max_compile_ms.max(ms);
        stats.live = live;
        stats.max_live = stats.max_live.max(live);
        self.epoch.store(epoch, Ordering::Release);
        true
    }
}

/// Per-task (`Store`-local) mirror of `__indirect_function_table` JIT slots.
#[derive(Default)]
pub struct TaskJitState {
    pub table: Option<Table>,
    saved_originals: HashMap<u32, Ref>,
    synced_epoch: u64,
}

impl SharedJitState {
    pub fn new(enabled: bool) -> Self {
        Self::with_budget(enabled, Arc::default())
    }

    pub(crate) fn with_budget(enabled: bool, budget: Arc<Mutex<JitBudget>>) -> Self {
        Self {
            enabled,
            compiled: Arc::new(Compiled {
                budget,
                epoch: AtomicU64::new(0),
                inner: Mutex::new(JitInner {
                    slots: HashMap::new(),
                    awaited: HashMap::new(),
                    asked: 0,
                    live_slots: 0,
                    stats: JitStats {
                        enabled,
                        ..Default::default()
                    },
                }),
                ended: AtomicBool::new(false),
            }),
            compilers: Mutex::new(None),
        }
    }

    pub(crate) fn accepts(&self, len: usize) -> bool {
        self.enabled && self.compiled.budget.lock().unwrap().accepts(len)
    }

    pub fn stats(&self) -> JitStats {
        self.compiled.inner.lock().unwrap().stats.clone()
    }

    /// Return the `kw_host_jit_caps()` bitmask.
    pub fn caps(&self, has_table: bool, memory64: bool) -> i32 {
        let mut inner = self.compiled.inner.lock().unwrap();
        inner.stats.requested = true;
        if !self.enabled || !has_table {
            return 0;
        }
        CAP_AVAILABLE | if memory64 { 0 } else { CAP_MEM32 } | CAP_SHARED | CAP_TABLE | CAP_SIMD
    }

    /// Lock-free fast-path check; instantiates any newly compiled/freed JIT slots into `store`.
    pub fn sync_task<T: 'static>(
        &self,
        mut store: impl AsContextMut<Data = T>,
        engine: &Engine,
        memory: &SharedMemory,
        task_jit: &mut TaskJitState,
    ) -> Result<()> {
        if !self.enabled {
            return Ok(());
        }
        let current_epoch = self.compiled.epoch.load(Ordering::Acquire);
        if task_jit.synced_epoch == current_epoch {
            return Ok(());
        }
        let Some(table) = task_jit.table else {
            task_jit.synced_epoch = current_epoch;
            return Ok(());
        };

        // Collect updates newer than task_jit.synced_epoch while holding the lock briefly
        let updates: Vec<(u32, Option<Module>)> = {
            let inner = self.compiled.inner.lock().unwrap();
            inner
                .slots
                .iter()
                .filter(|(_, e)| e.epoch > task_jit.synced_epoch)
                .map(|(&slot, e)| (slot, e.module.clone()))
                .collect()
        };

        for (slot, maybe_mod) in updates {
            let idx = slot as u64;
            if idx >= table.size(&store) {
                continue;
            }
            match maybe_mod {
                Some(module) => {
                    // JIT is an optional speedup: if instantiation fails (e.g. Store instance cap),
                    // keep the safe interpreter fallback entry rather than trapping the kernel task.
                    let allowed = self.compiled.budget.lock().unwrap().instance();
                    let made = allowed.then(|| {
                        instantiate_jit_module(&mut store, engine, memory, table, &module)
                    });
                    if let Some(Ok(func)) = made {
                        if let Entry::Vacant(original) = task_jit.saved_originals.entry(slot) {
                            if let Some(orig) = table.get(&mut store, idx) {
                                original.insert(orig);
                            }
                        }
                        let _ = table.set(&mut store, idx, Ref::Func(Some(func)));
                    } else if let Some(orig) = task_jit.saved_originals.remove(&slot) {
                        let _ = table.set(&mut store, idx, orig);
                    }
                }
                None => {
                    if let Some(orig) = task_jit.saved_originals.remove(&slot) {
                        let _ = table.set(&mut store, idx, orig);
                    }
                }
            }
        }
        task_jit.synced_epoch = current_epoch;
        Ok(())
    }

    /// Has a guest-emitted Wasm module compiled for `slot`. 0 when it will be, and -1 when not.
    pub fn compile<T: 'static>(
        &self,
        mut store: impl AsContextMut<Data = T>,
        engine: &Engine,
        task_jit: &mut TaskJitState,
        wasm: Vec<u8>,
        slot: u32,
    ) -> i32 {
        let there = task_jit
            .table
            .is_some_and(|table| u64::from(slot) < table.size(&store));
        if !self.enabled || !there {
            return -1;
        }
        {
            let mut budget = self.compiled.budget.lock().unwrap();
            if !budget.accepts(wasm.len()) {
                return -1;
            }
            budget.attempts += 1;
            budget.input_bytes += wasm.len();
        }
        // Another block's code may be in the slot still, and must not run in place of this one's.
        self.free(&mut store, task_jit, slot);
        let asked = {
            let mut inner = self.compiled.inner.lock().unwrap();
            inner.asked += 1;
            let asked = inner.asked;
            inner.awaited.insert(slot, asked);
            asked
        };
        let mut compilers = self.compilers.lock().unwrap();
        let compilers = compilers.get_or_insert_with(|| self.start_compilers(engine));
        match compilers.send(Block { wasm, slot, asked }) {
            Ok(()) => 0,
            Err(_) => -1,
        }
    }

    fn start_compilers(&self, engine: &Engine) -> mpsc::Sender<Block> {
        let (blocks, next) = mpsc::channel();
        let next = Arc::new(Mutex::new(next));
        for _ in 0..COMPILERS {
            let (engine, next) = (engine.clone(), next.clone());
            let compiled = self.compiled.clone();
            let _ = std::thread::Builder::new()
                .name("nautra-linux-jit".into())
                .spawn(move || compiled.work(&engine, &next));
        }
        blocks
    }

    /// Free `slot`, restoring the saved fallback entry in this task and marking it freed globally.
    pub fn free<T: 'static>(
        &self,
        mut store: impl AsContextMut<Data = T>,
        task_jit: &mut TaskJitState,
        slot: u32,
    ) {
        if !self.enabled {
            return;
        }
        if let Some(table) = task_jit.table {
            if let Some(orig) = task_jit.saved_originals.remove(&slot) {
                let _ = table.set(&mut store, slot as u64, orig);
            }
        }
        let mut inner = self.compiled.inner.lock().unwrap();
        inner.awaited.remove(&slot);
        if let Some(entry) = inner.slots.get_mut(&slot) {
            if entry.module.is_some() {
                let next_ep = self.compiled.epoch.load(Ordering::Relaxed) + 1;
                entry.module = None;
                entry.epoch = next_ep;
                inner.live_slots = inner.live_slots.saturating_sub(1);
                inner.stats.freed += 1;
                inner.stats.live = inner.live_slots as u64;
                self.compiled.epoch.store(next_ep, Ordering::Release);
            }
        }
    }
}

fn validate_jit_wasm(wasm_bytes: &[u8]) -> Result<()> {
    use wasmparser::{Operator, Parser, Payload};

    if wasm_bytes.is_empty() || wasm_bytes.len() > MAX_JIT_MODULE_BYTES {
        return Err(format_err!(
            "JIT module size {} exceeds limit {}",
            wasm_bytes.len(),
            MAX_JIT_MODULE_BYTES
        ));
    }

    let mut defined_functions: u32 = 0;
    for payload in Parser::new(0).parse_all(wasm_bytes) {
        match payload? {
            Payload::MemorySection(_) => {
                return Err(format_err!("JIT module must not define local memories"));
            }
            Payload::TableSection(_) => {
                return Err(format_err!("JIT module must not define local tables"));
            }
            Payload::StartSection { .. } => {
                return Err(format_err!("JIT module must not define a start section"));
            }
            Payload::FunctionSection(reader) if reader.count() > MAX_JIT_FUNCTIONS => {
                return Err(format_err!(
                    "JIT module defines {} functions (max {MAX_JIT_FUNCTIONS})",
                    reader.count()
                ));
            }
            Payload::CodeSectionStart { count, .. } if count > MAX_JIT_FUNCTIONS => {
                return Err(format_err!(
                    "JIT module code section has {count} functions (max {MAX_JIT_FUNCTIONS})"
                ));
            }
            Payload::CodeSectionEntry(body) => {
                defined_functions = defined_functions.saturating_add(1);
                if defined_functions > MAX_JIT_FUNCTIONS {
                    return Err(format_err!(
                        "JIT module exceeds {MAX_JIT_FUNCTIONS} defined functions"
                    ));
                }
                let mut ops = body.get_operators_reader()?;
                while !ops.eof() {
                    match ops.read()? {
                        Operator::MemoryGrow { .. } => {
                            return Err(format_err!("JIT module forbids memory.grow"));
                        }
                        Operator::TableGrow { .. } => {
                            return Err(format_err!("JIT module forbids table.grow"));
                        }
                        Operator::MemoryAtomicWait32 { .. } => {
                            return Err(format_err!("JIT module forbids memory.atomic.wait32"));
                        }
                        Operator::MemoryAtomicWait64 { .. } => {
                            return Err(format_err!("JIT module forbids memory.atomic.wait64"));
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn instantiate_jit_module<T: 'static>(
    mut store: impl AsContextMut<Data = T>,
    _engine: &Engine,
    memory: &SharedMemory,
    table: Table,
    module: &Module,
) -> Result<wasmtime::Func> {
    let mut imports = Vec::with_capacity(2);
    for imp in module.imports() {
        match (imp.module(), imp.name()) {
            ("env", "memory") => imports.push(Extern::SharedMemory(memory.clone())),
            ("env", "table") => imports.push(Extern::Table(table)),
            (m, n) => return Err(format_err!("unexpected jit import {m}.{n}")),
        }
    }
    let inst = Instance::new(&mut store, module, &imports)?;
    inst.get_func(&mut store, "f")
        .ok_or_else(|| format_err!("jit module exports no function 'f'"))
}

#[cfg(test)]
mod budget_tests {
    use super::*;
    #[test]
    fn vcpus_and_task_stores_share_cumulative_limits() {
        let budget = Arc::new(Mutex::new(JitBudget::default()));
        let first = SharedJitState::with_budget(true, budget.clone());
        let second = SharedJitState::with_budget(true, budget.clone());
        assert!(first.accepts(1));
        budget.lock().unwrap().attempts = 16_384;
        assert!(!second.accepts(1));
        let mut budget = budget.lock().unwrap();
        budget.instances = 65_535;
        assert!(budget.instance());
        assert!(!budget.instance());
    }

    fn build_test_module(
        num_funcs: u32,
        add_memory: bool,
        add_table: bool,
        add_start: bool,
        body_ops: &[wasm_encoder::Instruction<'_>],
    ) -> Vec<u8> {
        use wasm_encoder::{
            CodeSection, EntityType, ExportKind, ExportSection, Function, FunctionSection,
            ImportSection, Instruction, MemoryType, Module, RefType, StartSection, TableSection,
            TableType, TypeSection, ValType,
        };

        let mut module = Module::new();
        let mut types = TypeSection::new();
        types.ty().function([], []);
        module.section(&types);

        let mut imports = ImportSection::new();
        imports.import(
            "env",
            "memory",
            MemoryType {
                minimum: 1,
                maximum: Some(1),
                memory64: false,
                shared: true,
                page_size_log2: None,
            },
        );
        imports.import(
            "env",
            "table",
            TableType {
                element_type: RefType::FUNCREF,
                minimum: 1,
                maximum: None,
                table64: false,
                shared: false,
            },
        );
        module.section(&imports);

        let mut funcs = FunctionSection::new();
        for _ in 0..num_funcs {
            funcs.function(0);
        }
        module.section(&funcs);

        if add_table {
            let mut tables = TableSection::new();
            tables.table(TableType {
                element_type: RefType::FUNCREF,
                minimum: 1,
                maximum: None,
                table64: false,
                shared: false,
            });
            module.section(&tables);
        }

        if add_memory {
            let mut mems = wasm_encoder::MemorySection::new();
            mems.memory(MemoryType {
                minimum: 1,
                maximum: Some(1),
                memory64: false,
                shared: false,
                page_size_log2: None,
            });
            module.section(&mems);
        }

        let mut exports = ExportSection::new();
        if num_funcs > 0 {
            exports.export("f", ExportKind::Func, 0);
        }
        module.section(&exports);

        if add_start && num_funcs > 0 {
            module.section(&StartSection { function_index: 0 });
        }

        let mut code = CodeSection::new();
        for i in 0..num_funcs {
            let mut f = Function::new(Vec::<(u32, ValType)>::new());
            if i == 0 {
                for op in body_ops {
                    f.instruction(op);
                }
            }
            f.instruction(&Instruction::End);
            code.function(&f);
        }
        module.section(&code);
        let _ = EntityType::Global(wasm_encoder::GlobalType {
            val_type: ValType::I32,
            mutable: false,
            shared: false,
        });
        module.finish()
    }

    #[test]
    fn jit_validation_enforces_structural_and_opcode_invariants() {
        use wasm_encoder::{Instruction, MemArg};

        let valid = build_test_module(1, false, false, false, &[Instruction::Nop]);
        assert!(validate_jit_wasm(&valid).is_ok());

        let max_funcs = build_test_module(8, false, false, false, &[Instruction::Nop]);
        assert!(validate_jit_wasm(&max_funcs).is_ok());

        let too_many_funcs = build_test_module(9, false, false, false, &[Instruction::Nop]);
        assert!(validate_jit_wasm(&too_many_funcs).is_err());

        let with_memory = build_test_module(1, true, false, false, &[Instruction::Nop]);
        assert!(validate_jit_wasm(&with_memory).is_err());

        let with_table = build_test_module(1, false, true, false, &[Instruction::Nop]);
        assert!(validate_jit_wasm(&with_table).is_err());

        let with_start = build_test_module(1, false, false, true, &[Instruction::Nop]);
        assert!(validate_jit_wasm(&with_start).is_err());

        let with_mem_grow = build_test_module(
            1,
            false,
            false,
            false,
            &[
                Instruction::I32Const(1),
                Instruction::MemoryGrow(0),
                Instruction::Drop,
            ],
        );
        assert!(validate_jit_wasm(&with_mem_grow).is_err());

        let with_table_grow = build_test_module(
            1,
            false,
            false,
            false,
            &[
                Instruction::RefNull(wasm_encoder::HeapType::Abstract {
                    shared: false,
                    ty: wasm_encoder::AbstractHeapType::Func,
                }),
                Instruction::I32Const(1),
                Instruction::TableGrow(0),
                Instruction::Drop,
            ],
        );
        assert!(validate_jit_wasm(&with_table_grow).is_err());

        let with_wait32 = build_test_module(
            1,
            false,
            false,
            false,
            &[
                Instruction::I32Const(0),
                Instruction::I32Const(0),
                Instruction::I64Const(-1),
                Instruction::MemoryAtomicWait32(MemArg {
                    offset: 0,
                    align: 2,
                    memory_index: 0,
                }),
                Instruction::Drop,
            ],
        );
        assert!(validate_jit_wasm(&with_wait32).is_err());

        let with_wait64 = build_test_module(
            1,
            false,
            false,
            false,
            &[
                Instruction::I32Const(0),
                Instruction::I64Const(0),
                Instruction::I64Const(-1),
                Instruction::MemoryAtomicWait64(MemArg {
                    offset: 0,
                    align: 3,
                    memory_index: 0,
                }),
                Instruction::Drop,
            ],
        );
        assert!(validate_jit_wasm(&with_wait64).is_err());

        let oversized = vec![0u8; MAX_JIT_MODULE_BYTES + 1];
        assert!(validate_jit_wasm(&oversized).is_err());
    }
}
