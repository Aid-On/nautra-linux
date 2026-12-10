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
pub mod monitor;
pub mod sandbox;
mod snapshot;
pub mod vmi;
pub mod vsock;

pub use cache::{
    DEFAULT_ALPINE_SHA256, DEFAULT_BUNDLE_SHA256, DEFAULT_DEBIAN_SHA256, DEFAULT_SMP_SHA256,
    DEFAULT_UNKERNEL_VERSION, default_cache_dir,
};
pub use disk::DiskSnapshot;
pub use fs9p::{WorkspaceDiff, WorkspaceSnapshot};
pub use host::{BootTimings, MountSpec, RamSnapshot, Vm, VmConfig};
pub use jit::JitStats;
pub use kwtty::{ExecOptions, ExecResult};
pub use monitor::{
    ApprovalCallback, ApprovalDecision, ApprovalKind, ApprovalRequest, AuditCallback, AuditEvent,
    Monitor, MonitorConfig, PauseController, is_sensitive_path, open_audit_file,
    terminal_approval_callback,
};
pub use sandbox::{SandboxPathGrant, SandboxStatus, peak_rss_mib};
pub use vmi::{ProcInfo, TaskStructOffsets, VmiTracker};
pub use vsock::{VsockListener, VsockStream};
