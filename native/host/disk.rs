//! Block device abstraction (`wda` read-only distro image, `wdb` persistent writable ext4
//! overlay disk) and native `KWSPARS1` (optional gzip) sparse disk template unpacker.

use flate2::bufread::GzDecoder;
use ring::digest::{digest, SHA256};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::ops::{Range, RangeInclusive};
use std::path::Path;
use std::sync::{Arc, Mutex, RwLock};
use wasmtime::error::Context;
use wasmtime::{bail, Result};

pub(crate) fn file_read_exact_at(file: &File, dst: &mut [u8], off: u64) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(dst, off)
}

fn file_write_all_at(file: &File, src: &[u8], off: u64) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.write_all_at(src, off)
}

fn erofs_error() -> io::Error {
    io::Error::from_raw_os_error(libc::EROFS)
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
const BLOCK: u64 = COW_BLOCK_SIZE as u64;
/// What one guest may write over its disk: it is room on the host's disk.
const MAX_WRITTEN_BLOCKS: u64 = (8 << 30) / BLOCK;
/// What a checkpoint may have of it, since that is read into memory.
const MAX_OVERLAY_BLOCKS: usize = (256 << 20) / COW_BLOCK_SIZE;

/// What was written over a disk: a sparse file as large as the disk, and which of its blocks
/// count. The others are the disk's own.
struct Overlay {
    file: File,
    written: Vec<u64>,
    count: u64,
    size: u64,
}

impl Overlay {
    fn new(directory: &Path, size: u64) -> Result<Self> {
        fs::create_dir_all(directory)?;
        let file = tempfile::tempfile_in(directory).with_context(|| {
            format!("make a file for a disk's writes in {}", directory.display())
        })?;
        file.set_len(size.next_multiple_of(BLOCK))?;
        Ok(Self {
            file,
            written: vec![0; size.div_ceil(BLOCK).div_ceil(64) as usize],
            count: 0,
            size,
        })
    }

    fn has(&self, block: u64) -> bool {
        self.written[(block / 64) as usize] & (1 << (block % 64)) != 0
    }

    fn mark(&mut self, block: u64) {
        self.count += u64::from(!self.has(block));
        self.written[(block / 64) as usize] |= 1 << (block % 64);
    }

    fn has_room(&self, mut blocks: RangeInclusive<u64>) -> io::Result<()> {
        let room = MAX_WRITTEN_BLOCKS.saturating_sub(self.count);
        let asked = blocks.end() - blocks.start() + 1;
        if asked > room && blocks.by_ref().filter(|&block| !self.has(block)).count() as u64 > room {
            return Err(io::Error::new(
                io::ErrorKind::StorageFull,
                "disk overlay is full",
            ));
        }
        Ok(())
    }

    /// Reads runs of blocks that are in the same file at once.
    fn read(&self, base: &File, mut off: u64, mut dst: &mut [u8]) -> io::Result<()> {
        while !dst.is_empty() {
            let here = self.has(off / BLOCK);
            let last = (off + dst.len() as u64 - 1) / BLOCK;
            let end = (off / BLOCK + 1..=last)
                .find(|&block| self.has(block) != here)
                .map_or(off + dst.len() as u64, |block| block * BLOCK);
            let (run, rest) = dst.split_at_mut((end - off) as usize);
            file_read_exact_at(if here { &self.file } else { base }, run, off)?;
            (off, dst) = (end, rest);
        }
        Ok(())
    }

    /// Has the disk's own bytes in a block that is about to be written in part.
    fn fill(&mut self, base: &File, block: u64) -> io::Result<()> {
        if !self.has(block) {
            let from = block * BLOCK;
            let mut bytes = vec![0; (self.size - from).min(BLOCK) as usize];
            file_read_exact_at(base, &mut bytes, from)?;
            file_write_all_at(&self.file, &bytes, from)?;
            self.mark(block);
        }
        Ok(())
    }

    fn fill_ends(&mut self, base: &File, off: u64, end: u64) -> io::Result<()> {
        if !off.is_multiple_of(BLOCK) {
            self.fill(base, off / BLOCK)?;
        }
        if !end.is_multiple_of(BLOCK) && end != self.size {
            self.fill(base, end / BLOCK)?;
        }
        Ok(())
    }

    fn write(&mut self, base: &File, off: u64, src: &[u8]) -> io::Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        let end = off + src.len() as u64;
        self.fill_ends(base, off, end)?;
        file_write_all_at(&self.file, src, off)?;
        (off / BLOCK..=(end - 1) / BLOCK).for_each(|block| self.mark(block));
        Ok(())
    }

    /// A block that was not written yet is a hole, so it has zeroes already.
    fn write_zeroes(&mut self, base: &File, off: u64, len: u64) -> io::Result<()> {
        if len == 0 {
            return Ok(());
        }
        let end = off + len;
        self.fill_ends(base, off, end)?;
        let zeros = [0; COW_BLOCK_SIZE];
        for block in off / BLOCK..=(end - 1) / BLOCK {
            if self.has(block) {
                let (from, to) = (off.max(block * BLOCK), end.min((block + 1) * BLOCK));
                file_write_all_at(&self.file, &zeros[..(to - from) as usize], from)?;
            }
            self.mark(block);
        }
        Ok(())
    }

    fn blocks(&self) -> Result<DirtyBlocks> {
        if self.count > MAX_OVERLAY_BLOCKS as u64 {
            bail!(
                "the guest wrote {} MiB over its disk, and a checkpoint has room for {}",
                (self.count * BLOCK) >> 20,
                (MAX_OVERLAY_BLOCKS as u64 * BLOCK) >> 20
            );
        }
        let mut blocks = DirtyBlocks::new();
        for number in (0..self.size.div_ceil(BLOCK)).filter(|&number| self.has(number)) {
            let mut block = [0; COW_BLOCK_SIZE];
            file_read_exact_at(&self.file, &mut block, number * BLOCK)?;
            blocks.insert(number, Arc::new(block));
        }
        Ok(blocks)
    }
}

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

    /// How much of a checkpoint's file the blocks take.
    pub(crate) fn stored_bytes(&self) -> u64 {
        (self.blocks.len() * COW_BLOCK_SIZE) as u64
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
    /// When `Some`, writes go beside `file`, which stays as it is.
    cow: Option<RwLock<Overlay>>,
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

    /// Open a data disk: read-write, read-only, or with what is written kept beside it, in a file
    /// in `writes_in` that has no name and goes with the guest.
    pub fn open_data_disk(
        path: &Path,
        read_only: bool,
        snapshot_cow: bool,
        writes_in: &Path,
    ) -> Result<Self> {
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
            cow: snapshot_cow
                .then(|| Overlay::new(writes_in, size).map(RwLock::new))
                .transpose()?,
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
            first_block_sha256: digest(&SHA256, &first).as_ref().try_into()?,
        })
    }

    /// What was written over the disk so far. Fails when writes go to the disk itself.
    pub(crate) fn overlay(&self) -> Result<DiskOverlay> {
        let base = self.identity()?;
        let blocks = match &self.cow {
            Some(cow) => cow.read().unwrap().blocks()?,
            None => DirtyBlocks::new(),
        };
        Ok(DiskOverlay { base, blocks })
    }

    /// Put back what was written over this same disk.
    pub(crate) fn put_back(&self, overlay: &DiskOverlay) -> Result<()> {
        if self.identity()? != overlay.base {
            bail!("this is not the data disk the checkpoint was taken with");
        }
        if let Some(cow) = &self.cow {
            let mut cow = cow.write().unwrap();
            for (&number, block) in &overlay.blocks {
                cow.write(&self.file, number * BLOCK, &block[..])?;
            }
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

    pub fn read_at(&self, off: u64, dst: &mut [u8]) -> std::io::Result<()> {
        match &self.cow {
            Some(cow) => cow.read().unwrap().read(&self.file, off, dst),
            None => file_read_exact_at(&self.file, dst, off),
        }
    }

    pub fn write_at(&self, off: u64, src: &[u8]) -> std::io::Result<()> {
        let whole = 0..src.len();
        self.write_segments(off, src.len() as u64, &[whole], |from, chunk| {
            chunk.copy_from_slice(&src[from..from + chunk.len()])
        })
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
        let mut cow = self.cow.as_ref().map(|overlay| overlay.write().unwrap());
        self.check_write_range(offset, bytes, cow.as_deref())?;
        let _direct = cow.is_none().then(|| self.direct_writes.lock().unwrap());
        let mut buf = vec![0; bytes.min(65536) as usize];
        for range in segments {
            for addr in range.clone().step_by(65536) {
                let count = (range.end - addr).min(buf.len());
                let chunk = &mut buf[..count];
                read(addr, chunk);
                match &mut cow {
                    Some(cow) => cow.write(&self.file, offset, chunk)?,
                    None => file_write_all_at(&self.file, chunk, offset)?,
                }
                offset += count as u64;
            }
        }
        Ok(())
    }

    fn check_write_range(&self, off: u64, len: u64, cow: Option<&Overlay>) -> io::Result<()> {
        let end = off
            .checked_add(len)
            .filter(|&end| end <= self.size)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "write outside disk"))?;
        match cow {
            Some(cow) if len != 0 => cow.has_room(off / BLOCK..=(end - 1) / BLOCK),
            _ => Ok(()),
        }
    }

    /// Whether what a guest writes is in the file after its end.
    pub(crate) fn keeps_writes(&self) -> bool {
        !self.read_only && self.cow.is_none()
    }

    pub fn flush(&self) -> std::io::Result<()> {
        if !self.keeps_writes() {
            return Ok(());
        }
        self.file.sync_data()
    }

    pub fn write_zeroes(&self, mut off: u64, mut len: u64) -> std::io::Result<()> {
        if self.read_only {
            return Err(erofs_error());
        }
        if let Some(cow) = &self.cow {
            let mut cow = cow.write().unwrap();
            self.check_write_range(off, len, Some(&cow))?;
            return cow.write_zeroes(&self.file, off, len);
        }
        self.check_write_range(off, len, None)?;
        let _direct = self.direct_writes.lock().unwrap();
        let zeros = [0u8; 65536];
        while len > 0 {
            let n = len.min(zeros.len() as u64) as usize;
            file_write_all_at(&self.file, &zeros[..n], off)?;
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

    fn open(path: &Path, read_only: bool, snapshot_cow: bool) -> Result<BlockDevice> {
        BlockDevice::open_data_disk(path, read_only, snapshot_cow, &std::env::temp_dir())
    }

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
        let size = (MAX_WRITTEN_BLOCKS + 1) * BLOCK;
        temp.as_file().set_len(size)?;
        let disk = open(temp.path(), false, true)?;
        disk.write_at(0, b"saved")?;
        for error in [disk.discard(0, size), disk.write_zeroes(0, size)] {
            assert_eq!(error.unwrap_err().kind(), io::ErrorKind::StorageFull);
        }
        let mut data = [0; 5];
        disk.read_at(0, &mut data)?;
        assert_eq!(&data, b"saved");
        assert_eq!(disk.cow.as_ref().unwrap().read().unwrap().count, 1);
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
    fn zeroes_over_the_disk_and_over_what_was_written_read_as_zeroes() -> Result<()> {
        let temp = tempfile::NamedTempFile::new()?;
        fs::write(temp.path(), vec![7; COW_BLOCK_SIZE * 8 + 100])?;
        let disk = open(temp.path(), false, true)?;
        let size = disk.size;
        disk.write_at(BLOCK * 2, &[9; COW_BLOCK_SIZE])?;
        disk.write_zeroes(BLOCK - 10, BLOCK * 3)?;
        disk.write_zeroes(BLOCK * 7 + 5, size - BLOCK * 7 - 5)?;
        let mut expected = vec![7; size as usize];
        expected[COW_BLOCK_SIZE - 10..COW_BLOCK_SIZE * 4 - 10].fill(0);
        expected[COW_BLOCK_SIZE * 7 + 5..].fill(0);
        let mut bytes = vec![1; size as usize];
        disk.read_at(0, &mut bytes)?;
        assert!(bytes == expected);
        assert_eq!(fs::read(temp.path())?, vec![7; size as usize]);
        Ok(())
    }

    #[test]
    fn a_guest_may_write_more_than_a_checkpoint_takes() -> Result<()> {
        let temp = tempfile::NamedTempFile::new()?;
        temp.as_file().set_len(1 << 30)?;
        let disk = open(temp.path(), false, true)?;
        disk.write_zeroes(0, (MAX_OVERLAY_BLOCKS as u64 + 1) * BLOCK)?;
        let error = disk.overlay().err().expect("too much for a checkpoint");
        assert!(
            error.to_string().contains("256 MiB over its disk"),
            "{error}"
        );
        Ok(())
    }

    #[test]
    fn an_overlay_goes_back_only_over_the_disk_it_was_written_over() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("disk.ext4");
        fs::write(&path, vec![1; COW_BLOCK_SIZE * 3])?;
        let disk = open(&path, false, true)?;
        disk.write_at(COW_BLOCK_SIZE as u64, b"state")?;
        let overlay = archived(&disk.overlay()?)?;

        let again = open(&path, false, true)?;
        again.put_back(&overlay)?;
        let mut bytes = [0; 5];
        again.read_at(COW_BLOCK_SIZE as u64, &mut bytes)?;
        assert_eq!(&bytes, b"state");

        let direct = open(&path, false, false)?;
        assert!(direct.overlay().is_err());
        assert!(direct.put_back(&overlay).is_err());
        let read_only = open(&path, true, false)?;
        assert!(read_only.put_back(&overlay).is_err());
        read_only.put_back(&archived(&read_only.overlay()?)?)?;

        direct.write_at(0, b"another")?;
        let changed = open(&path, false, true)?;
        assert!(changed.put_back(&overlay).is_err());
        File::options()
            .write(true)
            .open(&path)?
            .set_len(COW_BLOCK_SIZE as u64)?;
        let shorter = open(&path, false, true)?;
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
        assert!(index(8192, false, vec![0, 1])
            .read_blocks(&mut [0; 4096].as_slice())
            .is_err());
    }

    #[cfg(feature = "properties")]
    mod properties {
        use super::*;
        use hegel::{generators as gs, TestCase};

        #[hegel::test(test_cases = 128)]
        fn disk_snapshots_isolate_parent_and_sibling_edits(tc: TestCase) {
            let tail = tc.draw(gs::integers::<usize>().min_value(1).max_value(128));
            let len = 2 * COW_BLOCK_SIZE + tail;
            let seed = tc.draw(gs::integers::<u8>().min_value(1));
            let base = vec![seed; len];
            let directory = tempfile::tempdir().unwrap();
            let path = directory.path().join("base.ext4");
            fs::write(&path, &base).unwrap();
            let parent = open(&path, false, true).unwrap();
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
                let disk = open(&path, false, true).unwrap();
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
