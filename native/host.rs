//! The Linux guest and what it stands on, for src/main.almd: the kernel, its
//! processors, its disks, and the pipes to it. What is asked of a shared
//! directory is not answered here but handed to Almide, one frame at a time.

#[path = "host/cache.rs"]
pub mod cache;
#[path = "host/command.rs"]
mod command;
#[path = "host/disk.rs"]
pub mod disk;
#[path = "host/jit.rs"]
pub mod jit;
#[path = "host/kernel_wait.rs"]
mod kernel_wait;
#[path = "host/kwpatch.rs"]
pub mod kwpatch;
#[path = "host/kwtty.rs"]
pub mod kwtty;
#[path = "host/limits.rs"]
mod limits;
#[path = "host/sandbox.rs"]
pub mod sandbox;
#[path = "host/shares.rs"]
pub mod shares;
#[path = "host/vm.rs"]
pub mod vm;
#[path = "host/vsock.rs"]
pub mod vsock;

pub use jit::JitStats;
pub use kwtty::{ExecOptions, ExecResult};
pub use sandbox::{peak_rss_mib, SandboxPathGrant, SandboxStatus};
pub use vm::{BootTimings, MountSpec, RamSnapshot, Vm, VmConfig};
pub use vsock::{VsockListener, VsockStream};

/// Starts what the command line asks for, beside the caller.
pub fn gh_start(_nothing: i64) -> i64 {
    std::thread::spawn(|| shares::finished(command::run()));
    0
}

/// Waits for what a guest asks next: the connection's number (8 bytes) and
/// its frame, without the data of a write, or nothing when it ended. The number is 0 when
/// the command ended, and its exit code (8 bytes) follows.
pub fn gh_next(_nothing: i64) -> Vec<u8> {
    shares::next()
}

/// The directories no connection has yet, one a line: number, "ro" or "rw",
/// and the name that only the guest's mount is told.
pub fn gh_shares(_nothing: i64) -> String {
    shares::untaken()
}

pub fn gh_taken(share: i64) -> i64 {
    shares::taken(share)
}

pub fn gh_answer(connection: i64, frame: &[u8]) -> i64 {
    shares::answer(connection, shares::Answer::Say(frame.to_vec()))
}

pub fn gh_read(connection: i64, file: i64, offset: i64, count: i64) -> i64 {
    let answer = shares::Answer::Read {
        file,
        offset,
        count,
    };
    shares::answer(connection, answer)
}

pub fn gh_write(connection: i64, file: i64, offset: i64) -> i64 {
    shares::answer(connection, shares::Answer::Write { file, offset })
}

/// What the guest gets when Almide says to read a file, or to write one, for
/// src/share_test.almd.
pub fn gh_moved(reads: bool, file: i64, offset: i64, count: i64, asked: &[u8]) -> Vec<u8> {
    let answer = if reads {
        shares::Answer::Read {
            file,
            offset,
            count,
        }
    } else {
        shares::Answer::Write { file, offset }
    };
    shares::carry_out(answer, asked)
}

pub fn gh_exit(code: i64) -> i64 {
    std::process::exit(code as i32)
}
