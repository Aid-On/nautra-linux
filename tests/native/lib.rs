//! The native half of nautra-linux as a library, so that Cargo can test it.
//! The program itself is built by Almide, from src/main.almd.

#[path = "../../native/host.rs"]
pub mod host;
#[path = "../../native/share_files.rs"]
pub mod share_files;
