//! Block device abstraction (`wda` read-only distro image, `wdb` persistent writable ext4
//! overlay disk) and native `KWSPARS1` (optional gzip) sparse disk template unpacker.

use flate2::bufread::GzDecoder;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, Mutex};
use wasmtime::error::Context;
use wasmtime::{Result, bail};

pub(crate) fn file_read_exact_at(file: &File, dst: &mut [u8], off: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(dst, off)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut pos = 0usize;
        while pos < dst.len() {
            let n = file.seek_read(&mut dst[pos..], off + pos as u64)?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "unexpected EOF reading block device",
                ));
            }
            pos += n;
        }
        Ok(())
    }
}

fn file_write_all_at(file: &File, src: &[u8], off: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.write_all_at(src, off)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut pos = 0usize;
        while pos < src.len() {
            let n = file.seek_write(&src[pos..], off + pos as u64)?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "short write to block device",
                ));
            }
            pos += n;
        }
        Ok(())
    }
}

fn erofs_error() -> io::Error {
    #[cfg(unix)]
    {
        io::Error::from_raw_os_error(libc::EROFS)
    }
    #[cfg(not(unix))]
    {
        io::Error::new(io::ErrorKind::ReadOnlyFilesystem, "read-only disk")
    }
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn DeviceIoControl(
        h_device: *mut core::ffi::c_void,
        dw_io_control_code: u32,
        lp_in_buffer: *const core::ffi::c_void,
        n_in_buffer_size: u32,
        lp_out_buffer: *mut core::ffi::c_void,
        n_out_buffer_size: u32,
        lp_bytes_returned: *mut u32,
        lp_overlapped: *mut core::ffi::c_void,
    ) -> i32;
}

#[cfg(windows)]
pub(crate) fn mark_sparse(file: &File) {
    use std::os::windows::io::AsRawHandle;
    const FSCTL_SET_SPARSE: u32 = 0x0009_00C4;
    let mut bytes_returned: u32 = 0;
    unsafe {
        let _ = DeviceIoControl(
            file.as_raw_handle(),
            FSCTL_SET_SPARSE,
            std::ptr::null(),
            0,
            std::ptr::null_mut(),
            0,
            &mut bytes_returned,
            std::ptr::null_mut(),
        );
    }
}

pub const F_RO: u32 = 1;
pub const F_FLUSH: u32 = 2;
pub const F_DISCARD: u32 = 4;
pub const F_WRITE_ZEROES: u32 = 8;

const KWSPARSE_MAGIC: &[u8; 8] = b"KWSPARS1";
const KWSPARSE_HEADER: usize = 24;
const COW_BLOCK_SIZE: usize = 4096;

/// Create a sparse ext4 disk file at `dest` from a bundled `unkernel.datadisk` (`KWSPARS1`,
/// gzipped or raw). Written atomically via a temporary sibling file.
pub fn create_disk_from_kwsparse(dest: &Path, raw_or_gz: &[u8]) -> Result<u64> {
    if raw_or_gz.is_empty() {
        bail!("bundle contains no unkernel.datadisk template");
    }
    if raw_or_gz.starts_with(&[0x1f, 0x8b]) {
        let mut gz = GzDecoder::new(raw_or_gz.take(64 * 1024));
        if gz.header().is_none() {
            bail!("invalid or oversized gzip disk header");
        }
        gz.get_mut().set_limit(u64::MAX);
        let (file, size) = unpack_sparse(dest, &mut gz)?;
        if !gz.into_inner().into_inner().is_empty() {
            bail!("trailing gzip disk data");
        }
        file.persist(dest)?;
        Ok(size)
    } else {
        let (file, size) = unpack_sparse(dest, &mut &*raw_or_gz)?;
        file.persist(dest)?;
        Ok(size)
    }
}

fn unpack_sparse(dest: &Path, reader: &mut impl Read) -> Result<(tempfile::NamedTempFile, u64)> {
    let mut header = [0; KWSPARSE_HEADER];
    reader.read_exact(&mut header)?;
    if &header[..8] != KWSPARSE_MAGIC {
        bail!("not a KWSPARS1 disk template");
    }
    let size = u64::from_le_bytes(header[8..16].try_into().unwrap());
    let block = u32::from_le_bytes(header[16..20].try_into().unwrap()) as usize;
    let count = u32::from_le_bytes(header[20..24].try_into().unwrap()) as usize;
    if size == 0
        || size > MAX_DISK_SIZE
        || !(512..=1 << 20).contains(&block)
        || !block.is_power_of_two()
        || count as u64 > size / block as u64
        || count > (256 << 20) / block
    {
        bail!("invalid or oversized sparse disk geometry");
    }
    let mut offsets = Vec::new();
    offsets.try_reserve_exact(count)?;
    for _ in 0..count {
        let mut bytes = [0; 8];
        reader.read_exact(&mut bytes)?;
        let index = u64::from_le_bytes(bytes);
        if index >= size / block as u64 || offsets.last().is_some_and(|&last| index <= last) {
            bail!("invalid sparse disk index");
        }
        offsets.push(index);
    }
    let parent = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let file = tempfile::NamedTempFile::new_in(parent)?;
    #[cfg(windows)]
    mark_sparse(file.as_file());
    file.as_file().set_len(size)?;
    let mut buf = vec![0; block];
    for index in offsets {
        reader.read_exact(&mut buf)?;
        file_write_all_at(file.as_file(), &buf, index * block as u64)?;
    }
    if reader.read(&mut [0])? != 0 {
        bail!("trailing sparse disk bytes");
    }
    file.as_file().sync_all()?;
    Ok((file, size))
}

const MAX_DISK_SIZE: u64 = 64 << 30;
const MAX_OVERLAY_BLOCKS: usize = (256 << 20) / COW_BLOCK_SIZE;

type DirtyBlocks = HashMap<u64, Arc<[u8; COW_BLOCK_SIZE]>>;

/// What a guest wrote over its data disk, and which disk that was.
#[derive(Clone)]
pub(crate) struct DiskOverlay {
    base: DiskIdentity,
    blocks: DirtyBlocks,
}

/// Tells a disk from another one, and from itself after a guest wrote to it: the first block of
/// an ext4 disk has its UUID and the time of its last write. It is no proof against a disk made
/// to look the same.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct DiskIdentity {
    size: u64,
    read_only: bool,
    first_block_sha256: [u8; 32],
}

/// The overlay as a checkpoint's header has it. The blocks themselves follow the pages.
#[derive(Serialize, Deserialize)]
pub(crate) struct DiskOverlayIndex {
    base: DiskIdentity,
    blocks: Vec<u64>,
}

impl DiskOverlay {
    pub(crate) fn index(&self) -> DiskOverlayIndex {
        let mut blocks: Vec<u64> = self.blocks.keys().copied().collect();
        blocks.sort_unstable();
        DiskOverlayIndex {
            base: self.base.clone(),
            blocks,
        }
    }

    pub(crate) fn write_blocks(
        &self,
        index: &DiskOverlayIndex,
        out: &mut impl Write,
    ) -> io::Result<()> {
        for number in &index.blocks {
            out.write_all(self.blocks[number].as_slice())?;
        }
        Ok(())
    }
}

impl DiskOverlayIndex {
    pub(crate) fn validate(&self) -> Result<()> {
        let end = self.base.size.div_ceil(COW_BLOCK_SIZE as u64);
        if self.base.size > MAX_DISK_SIZE
            || self.blocks.len() > MAX_OVERLAY_BLOCKS
            || (self.base.read_only && !self.blocks.is_empty())
            || self.blocks.last().is_some_and(|&last| last >= end)
            || !self.blocks.is_sorted_by(|a, b| a < b)
        {
            bail!("invalid or oversized disk overlay in RAM snapshot");
        }
        Ok(())
    }

    pub(crate) fn read_blocks(self, from: &mut impl Read) -> Result<DiskOverlay> {
        let mut blocks = DirtyBlocks::new();
        for number in self.blocks {
            let mut block = [0; COW_BLOCK_SIZE];
            from.read_exact(&mut block)
                .context("truncated RAM snapshot disk overlay")?;
            blocks.insert(number, Arc::new(block));
        }
        Ok(DiskOverlay {
            base: self.base,
            blocks,
        })
    }
}

/// Host block device backing `/dev/wda`, `/dev/wdb`, etc.
pub struct BlockDevice {
    file: Arc<File>,
    direct_writes: Mutex<()>,
    pub size: u64,
    pub read_only: bool,
    /// The guest's own disk, and not the one its system comes from.
    pub(crate) data: bool,
    /// When `Some`, writes go to an in-memory 4 KiB copy-on-write overlay and never mutate `file`.
    cow: Option<Mutex<DirtyBlocks>>,
}

impl BlockDevice {
    pub(crate) fn from_readonly_file(file: Arc<File>) -> Result<Self> {
        let size = file.metadata()?.len();
        Ok(Self {
            file,
            direct_writes: Mutex::new(()),
            size,
            read_only: true,
            data: false,
            cow: None,
        })
    }

    /// Open a persistent data disk (read-write, read-only, or in-memory snapshot COW).
    pub fn open_data_disk(path: &Path, read_only: bool, snapshot_cow: bool) -> Result<Self> {
        let direct = !read_only && !snapshot_cow;
        let file = OpenOptions::new()
            .read(true)
            .write(direct)
            .open(path)
            .with_context(|| format!("open disk {}", path.display()))?;
        let size = file.metadata()?.len();
        Ok(Self {
            file: Arc::new(file),
            direct_writes: Mutex::new(()),
            size,
            read_only: read_only && !snapshot_cow,
            data: true,
            cow: snapshot_cow.then(Mutex::default),
        })
    }

    fn identity(&self) -> Result<DiskIdentity> {
        if !self.read_only && self.cow.is_none() {
            bail!("a checkpoint needs a data disk that nothing writes to");
        }
        let mut first = vec![0; self.size.min(COW_BLOCK_SIZE as u64) as usize];
        file_read_exact_at(&self.file, &mut first, 0)?;
        Ok(DiskIdentity {
            size: self.size,
            read_only: self.read_only,
            first_block_sha256: Sha256::digest(&first).into(),
        })
    }

    /// What was written over the disk so far. Fails when writes go to the disk itself.
    pub(crate) fn overlay(&self) -> Result<DiskOverlay> {
        Ok(DiskOverlay {
            base: self.identity()?,
            blocks: self
                .cow
                .as_ref()
                .map_or_else(DirtyBlocks::new, |cow| cow.lock().unwrap().clone()),
        })
    }

    /// Put back what was written over this same disk.
    pub(crate) fn put_back(&self, overlay: &DiskOverlay) -> Result<()> {
        if self.identity()? != overlay.base {
            bail!("this is not the data disk the checkpoint was taken with");
        }
        if let Some(cow) = &self.cow {
            *cow.lock().unwrap() = overlay.blocks.clone();
        }
        Ok(())
    }

    pub fn flags(&self) -> u32 {
        if self.read_only {
            F_RO
        } else {
            F_FLUSH | F_DISCARD | F_WRITE_ZEROES
        }
    }

    pub fn read_at(&self, mut off: u64, mut dst: &mut [u8]) -> std::io::Result<()> {
        if let Some(cow_mu) = &self.cow {
            let cow = cow_mu.lock().unwrap();
            while !dst.is_empty() {
                let blk_idx = off / COW_BLOCK_SIZE as u64;
                let in_blk = (off % COW_BLOCK_SIZE as u64) as usize;
                let take = (COW_BLOCK_SIZE - in_blk).min(dst.len());
                if let Some(blk) = cow.get(&blk_idx) {
                    dst[..take].copy_from_slice(&blk[in_blk..in_blk + take]);
                } else {
                    file_read_exact_at(&self.file, &mut dst[..take], off)?;
                }
                off += take as u64;
                dst = &mut dst[take..];
            }
            Ok(())
        } else {
            file_read_exact_at(&self.file, dst, off)
        }
    }

    pub fn write_at(&self, off: u64, src: &[u8]) -> std::io::Result<()> {
        if self.read_only {
            return Err(erofs_error());
        }
        if let Some(cow_mu) = &self.cow {
            let mut cow = cow_mu.lock().unwrap();
            self.check_write_range(off, src.len() as u64, Some(&cow))?;
            self.write_cow(&mut cow, off, src)?;
            Ok(())
        } else {
            let _writes = self.direct_writes.lock().unwrap();
            self.check_write_range(off, src.len() as u64, None)?;
            file_write_all_at(&self.file, src, off)
        }
    }

    pub(crate) fn write_segments(
        &self,
        mut offset: u64,
        bytes: u64,
        segments: &[Range<usize>],
        mut read: impl FnMut(usize, &mut [u8]),
    ) -> io::Result<()> {
        if self.read_only {
            return Err(erofs_error());
        }
        let mut cow = self.cow.as_ref().map(|overlay| overlay.lock().unwrap());
        self.check_write_range(offset, bytes, cow.as_deref())?;
        let _direct = cow.is_none().then(|| self.direct_writes.lock().unwrap());
        let mut buf = vec![0; bytes.min(65536) as usize];
        for range in segments {
            for addr in range.clone().step_by(65536) {
                let count = (range.end - addr).min(buf.len());
                let chunk = &mut buf[..count];
                read(addr, chunk);
                if let Some(cow) = &mut cow {
                    self.write_cow(cow, offset, chunk)?;
                } else {
                    file_write_all_at(&self.file, chunk, offset)?;
                }
                offset += count as u64;
            }
        }
        Ok(())
    }

    fn write_cow(&self, cow: &mut DirtyBlocks, mut off: u64, mut src: &[u8]) -> io::Result<()> {
        while !src.is_empty() {
            let blk_idx = off / COW_BLOCK_SIZE as u64;
            let in_blk = (off % COW_BLOCK_SIZE as u64) as usize;
            let take = (COW_BLOCK_SIZE - in_blk).min(src.len());
            let entry = match cow.entry(blk_idx) {
                std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::hash_map::Entry::Vacant(v) => {
                    let mut buf = Box::new([0u8; COW_BLOCK_SIZE]);
                    let blk_off = blk_idx * COW_BLOCK_SIZE as u64;
                    let valid_len =
                        ((self.size.saturating_sub(blk_off)) as usize).min(COW_BLOCK_SIZE);
                    if valid_len > 0 {
                        file_read_exact_at(&self.file, &mut buf[..valid_len], blk_off)?;
                    }
                    v.insert(Arc::from(buf))
                }
            };
            Arc::make_mut(entry)[in_blk..in_blk + take].copy_from_slice(&src[..take]);
            off += take as u64;
            src = &src[take..];
        }
        Ok(())
    }

    fn check_write_range(&self, off: u64, len: u64, cow: Option<&DirtyBlocks>) -> io::Result<()> {
        let end = off
            .checked_add(len)
            .filter(|&end| end <= self.size)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "write outside disk"))?;
        if let Some(cow) = cow
            && len != 0
        {
            let first = off / COW_BLOCK_SIZE as u64;
            let last = (end - 1) / COW_BLOCK_SIZE as u64;
            let count = last - first + 1;
            let room = MAX_OVERLAY_BLOCKS - cow.len();
            if count > MAX_OVERLAY_BLOCKS as u64
                || (count > room as u64
                    && (first..=last)
                        .filter(|i| !cow.contains_key(i))
                        .take(room + 1)
                        .count()
                        > room)
            {
                return Err(io::Error::new(
                    io::ErrorKind::StorageFull,
                    "disk overlay is full",
                ));
            }
        }
        Ok(())
    }

    pub fn flush(&self) -> std::io::Result<()> {
        if self.read_only || self.cow.is_some() {
            return Ok(());
        }
        self.file.sync_data()
    }

    pub fn write_zeroes(&self, mut off: u64, mut len: u64) -> std::io::Result<()> {
        if self.read_only {
            return Err(erofs_error());
        }
        let mut cow = self.cow.as_ref().map(|cow| cow.lock().unwrap());
        self.check_write_range(off, len, cow.as_deref())?;
        let _direct = cow.is_none().then(|| self.direct_writes.lock().unwrap());
        let zeros = [0u8; 65536];
        while len > 0 {
            let n = len.min(zeros.len() as u64) as usize;
            if let Some(cow) = &mut cow {
                self.write_cow(cow, off, &zeros[..n])?;
            } else {
                file_write_all_at(&self.file, &zeros[..n], off)?;
            }
            off += n as u64;
            len -= n as u64;
        }
        Ok(())
    }

    pub fn discard(&self, off: u64, len: u64) -> std::io::Result<()> {
        if self.read_only {
            return Err(erofs_error());
        }
        self.check_write_range(off, len, None)?;
        if self.cow.is_some() {
            return self.write_zeroes(off, len);
        }
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::io::AsRawFd;
            let _writes = self.direct_writes.lock().unwrap();
            let rc = unsafe {
                libc::fallocate(
                    self.file.as_raw_fd(),
                    libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE,
                    off as libc::off_t,
                    len as libc::off_t,
                )
            };
            if rc == 0 {
                return Ok(());
            }
        }
        self.write_zeroes(off, len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_template_checks_geometry_and_preserves_existing_disk_on_error() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("disk");
        let mut raw = KWSPARSE_MAGIC.to_vec();
        raw.extend(512u64.to_le_bytes());
        raw.extend(512u32.to_le_bytes());
        raw.extend(1u32.to_le_bytes());
        raw.extend(0u64.to_le_bytes());
        raw.extend([7; 512]);
        assert_eq!(create_disk_from_kwsparse(&path, &raw)?, 512);
        raw.push(0);
        assert!(create_disk_from_kwsparse(&path, &raw).is_err());
        assert_eq!(fs::read(&path)?, [7; 512]);
        Ok(())
    }

    #[test]
    fn overlay_quota_failure_leaves_existing_blocks_intact() -> Result<()> {
        let temp = tempfile::NamedTempFile::new()?;
        let size = (MAX_OVERLAY_BLOCKS as u64 + 1) * COW_BLOCK_SIZE as u64;
        temp.as_file().set_len(size)?;
        let disk = BlockDevice::open_data_disk(temp.path(), false, true)?;
        disk.write_at(0, b"saved")?;
        for error in [disk.discard(0, size), disk.write_zeroes(0, size)] {
            assert_eq!(error.unwrap_err().kind(), io::ErrorKind::StorageFull);
        }
        let mut data = [0; 5];
        disk.read_at(0, &mut data)?;
        assert_eq!(&data, b"saved");
        assert_eq!(disk.cow.as_ref().unwrap().lock().unwrap().len(), 1);
        Ok(())
    }

    fn archived(overlay: &DiskOverlay) -> Result<DiskOverlay> {
        let index = overlay.index();
        let mut blocks = Vec::new();
        overlay.write_blocks(&index, &mut blocks)?;
        let index: DiskOverlayIndex = serde_json::from_slice(&serde_json::to_vec(&index)?)?;
        index.validate()?;
        index.read_blocks(&mut blocks.as_slice())
    }

    #[test]
    fn an_overlay_goes_back_only_over_the_disk_it_was_written_over() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("disk.ext4");
        fs::write(&path, vec![1; COW_BLOCK_SIZE * 3])?;
        let disk = BlockDevice::open_data_disk(&path, false, true)?;
        disk.write_at(COW_BLOCK_SIZE as u64, b"state")?;
        let overlay = archived(&disk.overlay()?)?;

        let again = BlockDevice::open_data_disk(&path, false, true)?;
        again.put_back(&overlay)?;
        let mut bytes = [0; 5];
        again.read_at(COW_BLOCK_SIZE as u64, &mut bytes)?;
        assert_eq!(&bytes, b"state");

        let direct = BlockDevice::open_data_disk(&path, false, false)?;
        assert!(direct.overlay().is_err());
        assert!(direct.put_back(&overlay).is_err());
        let read_only = BlockDevice::open_data_disk(&path, true, false)?;
        assert!(read_only.put_back(&overlay).is_err());
        read_only.put_back(&archived(&read_only.overlay()?)?)?;

        direct.write_at(0, b"another")?;
        let changed = BlockDevice::open_data_disk(&path, false, true)?;
        assert!(changed.put_back(&overlay).is_err());
        File::options()
            .write(true)
            .open(&path)?
            .set_len(COW_BLOCK_SIZE as u64)?;
        let shorter = BlockDevice::open_data_disk(&path, false, true)?;
        assert!(shorter.put_back(&overlay).is_err());
        Ok(())
    }

    #[test]
    fn an_overlay_names_each_block_of_its_disk_once() {
        let index = |size, read_only, blocks| DiskOverlayIndex {
            base: DiskIdentity {
                size,
                read_only,
                first_block_sha256: [0; 32],
            },
            blocks,
        };
        assert!(index(8193, false, vec![0, 2]).validate().is_ok());
        assert!(index(8192, false, vec![0, 2]).validate().is_err());
        assert!(index(8192, false, vec![1, 0]).validate().is_err());
        assert!(index(8192, false, vec![1, 1]).validate().is_err());
        assert!(index(8192, true, vec![1]).validate().is_err());
        assert!(index(MAX_DISK_SIZE + 1, false, vec![]).validate().is_err());
        let many = (0..=MAX_OVERLAY_BLOCKS as u64).collect();
        assert!(index(MAX_DISK_SIZE, false, many).validate().is_err());
        assert!(
            index(8192, false, vec![0, 1])
                .read_blocks(&mut [0; 4096].as_slice())
                .is_err()
        );
    }

    mod properties {
        use super::*;
        use hegel::{TestCase, generators as gs};

        #[hegel::test(test_cases = 128)]
        fn disk_snapshots_isolate_parent_and_sibling_edits(tc: TestCase) {
            let tail = tc.draw(gs::integers::<usize>().min_value(1).max_value(128));
            let len = 2 * COW_BLOCK_SIZE + tail;
            let seed = tc.draw(gs::integers::<u8>().min_value(1));
            let base = vec![seed; len];
            let directory = tempfile::tempdir().unwrap();
            let path = directory.path().join("base.ext4");
            fs::write(&path, &base).unwrap();
            let parent = BlockDevice::open_data_disk(&path, false, true).unwrap();
            let mut model = base.clone();

            let edits = tc.draw(gs::integers::<usize>().min_value(1).max_value(12));
            for _ in 0..edits {
                let boundary = tc.draw(gs::integers::<usize>().min_value(1).max_value(2));
                let before = tc.draw(gs::integers::<usize>().max_value(32));
                let offset = boundary * COW_BLOCK_SIZE - before;
                let bytes = tc.draw(gs::binary().min_size(1).max_size((len - offset).min(96)));
                let range = offset..offset + bytes.len();
                if tc.draw(gs::booleans()) {
                    parent.discard(offset as u64, bytes.len() as u64).unwrap();
                    model[range].fill(0);
                } else {
                    parent.write_at(offset as u64, &bytes).unwrap();
                    model[range].copy_from_slice(&bytes);
                }
            }
            let read = |disk: &BlockDevice| {
                let mut bytes = vec![0; len];
                disk.read_at(0, &mut bytes).unwrap();
                bytes
            };
            assert_eq!(read(&parent), model);

            let overlay = parent.overlay().unwrap();
            let offset = tc.draw(gs::integers::<usize>().max_value(len - 1));
            let parent_byte = model[offset].wrapping_add(1);
            parent.write_at(offset as u64, &[parent_byte]).unwrap();
            let overlay = archived(&overlay).unwrap();
            let resume = || {
                let disk = BlockDevice::open_data_disk(&path, false, true).unwrap();
                disk.put_back(&overlay).unwrap();
                disk
            };
            let branch = resume();
            let sibling = resume();
            assert_eq!(read(&branch), model);

            let branch_byte = model[offset].wrapping_add(2);
            branch.write_at(offset as u64, &[branch_byte]).unwrap();
            assert_eq!(read(&sibling), model);
            assert_eq!(read(&resume()), model);
            let mut parent_model = model.clone();
            parent_model[offset] = parent_byte;
            assert_eq!(read(&parent), parent_model);
            model[offset] = branch_byte;
            assert_eq!(read(&branch), model);
            assert_eq!(fs::read(&path).unwrap(), base);
        }
    }
}
