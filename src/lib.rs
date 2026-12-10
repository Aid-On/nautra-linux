//! Boots Linux compiled to WebAssembly, for Nautra.

pub mod cache;
pub mod disk;
pub mod fs9p;
pub mod host;
pub mod jit;
mod kernel_wait;
pub mod kwpatch;
pub mod kwtty;
mod limits;
pub mod sandbox;
mod snapshot;
pub mod vsock;

pub use cache::{
    DEFAULT_ALPINE_SHA256, DEFAULT_BUNDLE_SHA256, DEFAULT_DEBIAN_SHA256, DEFAULT_SMP_SHA256,
    DEFAULT_UNKERNEL_VERSION, default_cache_dir,
};
pub use fs9p::{WorkspaceDiff, WorkspaceSnapshot};
pub use host::{BootTimings, MountSpec, RamSnapshot, Vm, VmConfig};
pub use jit::JitStats;
pub use kwtty::{ExecOptions, ExecResult};
pub use sandbox::{SandboxPathGrant, SandboxStatus, peak_rss_mib};
pub use vsock::{VsockListener, VsockStream};
