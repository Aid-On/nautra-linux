//! What the host does for src/files.almd: one call for one operation on a
//! file of a shared directory.
//!
//! A path arrives as the guest's, already split into names by src/share.almd,
//! and is walked again here from the directory that was opened when the share
//! was made. No part of it is followed when it is a symbolic link, so no path
//! leaves the share, and a share that is read-only changes nothing.

use std::cell::Cell;
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Error};
use std::os::fd::AsRawFd;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::{Component, Path};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

use cap_fs_ext::{DirExt, FollowSymlinks, OpenOptionsFollowExt};
use cap_std::fs::{Dir, Metadata, OpenOptions, OpenOptionsExt as _};

const MOST_OPEN: usize = 1024;
const MOST_ENTRIES: usize = 65_536;

struct Share {
    root: Dir,
    read_only: bool,
}

static SHARES: LazyLock<Mutex<HashMap<i64, Arc<Share>>>> = LazyLock::new(Mutex::default);
static FILES: LazyLock<Mutex<HashMap<i64, Arc<File>>>> = LazyLock::new(Mutex::default);
static NEXT: AtomicI64 = AtomicI64::new(1);

thread_local! {
    static FAILED: Cell<i64> = const { Cell::new(0) };
}

pub fn sf_share(directory: &str, read_only: bool) -> i64 {
    told(
        Dir::open_ambient_dir(directory, cap_std::ambient_authority()).map(|root| {
            let number = NEXT.fetch_add(1, Ordering::Relaxed);
            let share = Share { root, read_only };
            SHARES.lock().unwrap().insert(number, Arc::new(share));
            number
        }),
    )
}

/// The number Linux gives an error, which is not always the host's.
fn errno(error: &Error) -> i64 {
    let Some(raw) = error.raw_os_error() else {
        return match error.kind() {
            io::ErrorKind::NotFound => 2,
            io::ErrorKind::PermissionDenied => 13,
            io::ErrorKind::AlreadyExists => 17,
            io::ErrorKind::InvalidInput => 22,
            _ => 5,
        };
    };
    match raw {
        libc::EPERM => 1,
        libc::ENOENT => 2,
        libc::ENXIO => 6,
        libc::EBADF => 9,
        libc::EAGAIN => 11,
        libc::ENOMEM => 12,
        libc::EACCES => 13,
        libc::EBUSY => 16,
        libc::EEXIST => 17,
        libc::EXDEV => 18,
        libc::ENODEV => 19,
        libc::ENOTDIR => 20,
        libc::EISDIR => 21,
        libc::EINVAL => 22,
        libc::ENFILE => 23,
        libc::EMFILE => 24,
        libc::ETXTBSY => 26,
        libc::EFBIG => 27,
        libc::ENOSPC => 28,
        libc::ESPIPE => 29,
        libc::EROFS => 30,
        libc::EMLINK => 31,
        libc::ENAMETOOLONG => 36,
        libc::ENOTEMPTY => 39,
        libc::ELOOP => 40,
        libc::EOVERFLOW => 75,
        libc::ENOTSUP => 95,
        libc::EDQUOT => 122,
        _ => 5,
    }
}

fn told(outcome: io::Result<i64>) -> i64 {
    outcome.unwrap_or_else(|error| -errno(&error))
}

fn bytes(outcome: io::Result<Vec<u8>>) -> Vec<u8> {
    FAILED.set(outcome.as_ref().err().map_or(0, errno));
    outcome.unwrap_or_default()
}

/// Why the last call on this thread that gives bytes gave none: 0 for no
/// reason but that there are none.
pub fn sf_failed(_nothing: i64) -> i64 {
    FAILED.get()
}

fn share(number: i64) -> io::Result<Arc<Share>> {
    let shares = SHARES.lock().unwrap();
    shares
        .get(&number)
        .cloned()
        .ok_or_else(|| Error::from_raw_os_error(libc::ENOENT))
}

fn file(number: i64) -> io::Result<Arc<File>> {
    let files = FILES.lock().unwrap();
    files
        .get(&number)
        .cloned()
        .ok_or_else(|| Error::from_raw_os_error(libc::EBADF))
}

/// The directory that holds what `path` names, and its name in it.
fn within(share: &Share, path: &str) -> io::Result<(Dir, std::ffi::OsString)> {
    let mut at = share.root.try_clone()?;
    let mut parts = Path::new(path).components().peekable();
    while let Some(part) = parts.next() {
        let Component::Normal(name) = part else {
            return Err(Error::from_raw_os_error(libc::EINVAL));
        };
        if parts.peek().is_none() {
            return Ok((at, name.to_owned()));
        }
        at = at.open_dir_nofollow(name)?;
    }
    Ok((at, ".".into()))
}

fn to_change(number: i64, path: &str) -> io::Result<(Dir, std::ffi::OsString)> {
    let share = share(number)?;
    if share.read_only {
        return Err(Error::from_raw_os_error(libc::EROFS));
    }
    within(&share, path)
}

struct Times {
    size: u64,
    links: u64,
    inode: u64,
    mode: u32,
    times: [i64; 6],
}

fn facts(kind: i64, of: Times) -> Vec<i64> {
    let mut facts = vec![
        kind,
        i64::from(of.mode & 0o7777),
        of.links as i64,
        of.size as i64,
        of.inode as i64,
    ];
    facts.extend(of.times);
    facts
}

fn path_facts(found: &Metadata) -> Vec<i64> {
    use cap_std::fs::MetadataExt as _;
    let kind = match found.file_type() {
        kind if kind.is_dir() => 1,
        kind if kind.is_symlink() => 2,
        _ => 0,
    };
    facts(
        kind,
        Times {
            size: found.len(),
            links: found.nlink(),
            inode: found.ino(),
            mode: found.mode(),
            times: [
                found.atime(),
                found.atime_nsec(),
                found.mtime(),
                found.mtime_nsec(),
                found.ctime(),
                found.ctime_nsec(),
            ],
        },
    )
}

pub fn sf_stat(number: i64, path: &str) -> Vec<i64> {
    let found = share(number)
        .and_then(|share| within(&share, path))
        .and_then(|(directory, name)| directory.symlink_metadata(name));
    match found {
        Ok(found) => path_facts(&found),
        Err(error) => vec![-errno(&error)],
    }
}

pub fn sf_stat_file(number: i64) -> Vec<i64> {
    match file(number).and_then(|file| file.metadata()) {
        Ok(found) => facts(
            0,
            Times {
                size: found.len(),
                links: found.nlink(),
                inode: found.ino(),
                mode: found.mode(),
                times: [
                    found.atime(),
                    found.atime_nsec(),
                    found.mtime(),
                    found.mtime_nsec(),
                    found.ctime(),
                    found.ctime_nsec(),
                ],
            },
        ),
        Err(error) => vec![-errno(&error)],
    }
}

/// `how` is the TO_ numbers of src/files.almd.
pub fn sf_open(number: i64, path: &str, how: i64, mode: i64) -> i64 {
    told((|| {
        let share = share(number)?;
        let reads_only = how == 1;
        if share.read_only && !reads_only {
            return Err(Error::from_raw_os_error(libc::EROFS));
        }
        let (directory, name) = within(&share, path)?;
        let mut options = OpenOptions::new();
        options
            .read(how & 1 != 0)
            .write(how & 2 != 0)
            .append(how & 4 != 0)
            .truncate(how & 8 != 0)
            .create(how & 16 != 0)
            .create_new(how & 32 != 0)
            .follow(FollowSymlinks::No)
            .mode(mode as u32 & 0o1777)
            .custom_flags(libc::O_NONBLOCK);
        let mut files = FILES.lock().unwrap();
        if files.len() >= MOST_OPEN {
            return Err(Error::from_raw_os_error(libc::EMFILE));
        }
        let file = directory.open_with(name, &options)?.into_std();
        if !file.metadata()?.is_file() {
            return Err(Error::from_raw_os_error(libc::EACCES));
        }
        let number = NEXT.fetch_add(1, Ordering::Relaxed);
        files.insert(number, Arc::new(file));
        Ok(number)
    })())
}

pub fn sf_close(number: i64) -> i64 {
    i64::from(FILES.lock().unwrap().remove(&number).is_some())
}

/// Adds up to `count` bytes of a file after what `answer` holds, or gives
/// the error's number. The host program calls this, and not Almide.
pub fn read_into(answer: &mut Vec<u8>, number: i64, offset: i64, count: i64) -> Result<(), i64> {
    let from = answer.len();
    let read = file(number).and_then(|file| {
        answer.resize(from + count.clamp(0, 1 << 20) as usize, 0);
        file.read_at(&mut answer[from..], offset as u64)
    });
    answer.truncate(from + read.as_ref().copied().unwrap_or_default());
    read.map(drop).map_err(|error| errno(&error))
}

/// Writes to a file, and gives how much or the error's number. The host
/// program calls this, and not Almide.
pub fn write_from(data: &[u8], number: i64, offset: i64) -> Result<u32, i64> {
    file(number)
        .and_then(|file| file.write_at(data, offset as u64))
        .map(|count| count as u32)
        .map_err(|error| errno(&error))
}

pub fn sf_sync(number: i64) -> i64 {
    told(file(number).and_then(|file| file.sync_all()).map(|()| 0))
}

pub fn sf_resize(number: i64, size: i64) -> i64 {
    told(
        file(number)
            .and_then(|file| file.set_len(size as u64))
            .map(|()| 0),
    )
}

pub fn sf_list(number: i64, path: &str) -> Vec<u8> {
    bytes((|| {
        let (directory, name) = within(&*share(number)?, path)?;
        let directory = if name == "." {
            directory
        } else {
            directory.open_dir_nofollow(name)?
        };
        let mut listed = Vec::new();
        for (count, entry) in directory.entries()?.enumerate() {
            if count == MOST_ENTRIES {
                return Err(Error::from_raw_os_error(libc::ENOSPC));
            }
            let entry = entry?;
            // One that went away since is not there.
            let Ok(found) = entry.metadata() else {
                continue;
            };
            let facts = path_facts(&found);
            let name = entry.file_name();
            listed.push(facts[0] as u8);
            listed.extend(facts[4].to_le_bytes());
            listed.extend((name.len() as u16).to_le_bytes());
            listed.extend(name.as_bytes());
        }
        Ok(listed)
    })())
}

pub fn sf_read_link(number: i64, path: &str) -> Vec<u8> {
    bytes((|| {
        let (directory, name) = within(&*share(number)?, path)?;
        Ok(directory
            .read_link_contents(name)?
            .as_os_str()
            .as_bytes()
            .to_vec())
    })())
}

fn name(name: &std::ffi::OsStr) -> io::Result<std::ffi::CString> {
    std::ffi::CString::new(name.as_bytes()).map_err(|_| Error::from_raw_os_error(libc::EINVAL))
}

fn set_mode(directory: &Dir, of: &std::ffi::OsStr, mode: i64) -> io::Result<()> {
    let of = name(of)?;
    // SAFETY: the directory is open for the call, and the name ends in a NUL.
    let failed = unsafe {
        libc::fchmodat(
            directory.as_raw_fd(),
            of.as_ptr(),
            (mode & 0o1777) as libc::mode_t,
            libc::AT_SYMLINK_NOFOLLOW,
        )
    };
    if failed == 0 {
        Ok(())
    } else {
        Err(Error::last_os_error())
    }
}

fn set_times(directory: &Dir, of: &std::ffi::OsStr, numbers: &[i64]) -> io::Result<()> {
    let &[accessed, accessed_rest, modified, modified_rest] = numbers else {
        return Err(Error::from_raw_os_error(libc::EINVAL));
    };
    let time = |seconds: i64, rest: i64| libc::timespec {
        tv_sec: seconds as libc::time_t,
        tv_nsec: match rest {
            -1 => libc::UTIME_NOW,
            -2 => libc::UTIME_OMIT,
            rest => rest as _,
        },
    };
    let times = [time(accessed, accessed_rest), time(modified, modified_rest)];
    let of = name(of)?;
    // SAFETY: the directory is open for the call, the name ends in a NUL and
    // `times` holds the two times the call reads.
    let failed = unsafe {
        libc::utimensat(
            directory.as_raw_fd(),
            of.as_ptr(),
            times.as_ptr(),
            libc::AT_SYMLINK_NOFOLLOW,
        )
    };
    if failed == 0 {
        Ok(())
    } else {
        Err(Error::last_os_error())
    }
}

/// `what` is which of the changes of src/files.almd.
pub fn sf_change(number: i64, what: i64, path: &str, other: &str, numbers: &[i64]) -> i64 {
    told((|| {
        let (directory, name) = to_change(number, path)?;
        let first = numbers.first().copied().unwrap_or_default();
        match what {
            1 => {
                directory.create_dir(&name)?;
                set_mode(&directory, &name, first)
            }
            2 => directory.symlink_contents(other, &name),
            3 => directory.remove_file(&name),
            4 => directory.remove_dir(&name),
            5 => {
                let (to, as_name) = to_change(number, other)?;
                directory.rename(&name, &to, as_name)
            }
            6 => set_mode(&directory, &name, first),
            7 => set_times(&directory, &name, numbers),
            _ => Err(Error::from_raw_os_error(libc::EINVAL)),
        }
        .map(|()| 0)
    })())
}
