//! What is made of a kernel once, kept for the next start: its compiled code and what it boots
//! with. It is used as it lies there, without being read through first, so it is taken only from a
//! directory and files that are this user's, and that no other user can write.
use std::fs::{DirBuilder, File, Metadata, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use wasmtime::{Engine, Module};

const MOST_TO_BOOT: u64 = 64 << 20;

pub(super) struct Kept {
    dir: PathBuf,
}

/// What a kernel is started with beside its code.
#[derive(Debug, PartialEq)]
pub(super) struct Boot {
    pub cmdline: String,
    pub datadisk: Vec<u8>,
    pub initrd: Vec<u8>,
}

fn only_ours(facts: &Metadata) -> bool {
    // SAFETY: geteuid has no preconditions.
    facts.uid() == unsafe { libc::geteuid() } && facts.mode() & 0o022 == 0
}

impl Kept {
    pub fn at(dir: PathBuf) -> Option<Self> {
        match DirBuilder::new().mode(0o700).create(&dir) {
            Err(error) if error.kind() != io::ErrorKind::AlreadyExists => return None,
            _ => {}
        }
        let facts = std::fs::symlink_metadata(&dir).ok()?;
        (facts.is_dir() && only_ours(&facts)).then_some(Self { dir })
    }

    fn open(&self, name: &str) -> Option<File> {
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(self.dir.join(name))
            .ok()?;
        let facts = file.metadata().ok()?;
        (facts.is_file() && only_ours(&facts)).then_some(file)
    }

    pub fn module(&self, engine: &Engine, name: &str) -> Option<Module> {
        let file = self.open(&format!("{name}.cwasm"))?;
        // SAFETY: this program wrote the file, and no other user could have changed it. Wasmtime
        // refuses one made by another version or for other settings.
        unsafe { Module::deserialize_open_file(engine, file) }.ok()
    }

    pub fn keep_module(&self, name: &str, module: &Module) {
        if let Ok(code) = module.serialize() {
            let _ = self.keep(&format!("{name}.cwasm"), &[&code]);
        }
    }

    pub fn boot(&self, name: &str) -> Option<Boot> {
        let mut data = Vec::new();
        self.open(&format!("{name}.boot"))?
            .take(MOST_TO_BOOT)
            .read_to_end(&mut data)
            .ok()?;
        let mut rest = data.as_slice();
        let mut part = || {
            let (length, after) = rest.split_first_chunk::<4>()?;
            let (part, after) = after.split_at_checked(u32::from_le_bytes(*length) as usize)?;
            rest = after;
            Some(part.to_vec())
        };
        let (cmdline, datadisk, initrd) = (part()?, part()?, part()?);
        Some(Boot {
            cmdline: String::from_utf8(cmdline).ok()?,
            datadisk,
            initrd,
        })
    }

    pub fn keep_boot(&self, name: &str, boot: &Boot) {
        let parts = [boot.cmdline.as_bytes(), &boot.datadisk, &boot.initrd];
        let lengths = parts.map(|part| (part.len() as u32).to_le_bytes());
        let _ = self.keep(
            &format!("{name}.boot"),
            &[
                &lengths[0],
                parts[0],
                &lengths[1],
                parts[1],
                &lengths[2],
                parts[2],
            ],
        );
    }

    fn keep(&self, name: &str, parts: &[&[u8]]) -> io::Result<()> {
        let mut file = tempfile::NamedTempFile::new_in(&self.dir)?;
        for part in parts {
            file.write_all(part)?;
        }
        file.persist(self.path(name))?;
        Ok(())
    }

    pub fn path(&self, name: &str) -> PathBuf {
        Path::new(&self.dir).join(name)
    }
}
