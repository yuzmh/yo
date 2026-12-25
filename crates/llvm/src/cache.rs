//! Machine code on disk, for the devices whose code comes from LLVM.
//!
//! A file has the name of its key, and holds a checksum of the key and the code before the
//! code. Files appear under their name only when they are complete, so processes can share
//! the folder. Should one still hold something else, the checksum tells. Any failure here
//! only means that a kernel is compiled again.

use std::{
    fs,
    hash::{Hash, Hasher},
    io::ErrorKind,
    path::PathBuf,
    process,
    sync::atomic::{AtomicU32, Ordering},
};

use llvr::blake3::{self, Blake3};
use yo_yl::{Blk, Func, Val};

/// The name of a kernel for a certain processor and compiler.
pub type Key = [u8; blake3::HASH_LEN];

/// The size of all files in bytes above which the oldest go, until half is left.
const MOST: u64 = 256 << 20;

/// A folder with machine code.
pub struct Cache {
    dir: PathBuf,
}

/// Collects what `Hash` implementations write.
struct Bytes(Vec<u8>);

impl Hasher for Bytes {
    fn write(&mut self, bytes: &[u8]) {
        self.0.extend_from_slice(bytes);
    }

    fn finish(&self) -> u64 {
        unreachable!("the bytes are hashed as a whole")
    }
}

/// Returns the key of a kernel. `tag` names everything else that the code depends on.
pub fn key(f: &Func, tag: &str) -> Key {
    let mut out = Bytes(Vec::with_capacity(f.len() * 48));

    tag.hash(&mut out);
    f.params.hash(&mut out);
    (f.threads, f.subgroup).hash(&mut out);

    for v in (0..f.len() as u32).map(Val) {
        f.inst(v).hash(&mut out);
        f.args(v).hash(&mut out);
    }

    for b in (0..f.block_count() as u32).map(Blk) {
        f.block(b).insts.hash(&mut out);
    }

    blake3::hash(&out.0)
}

/// Returns the checksum of a file. With the key, it also finds code of another kernel.
fn checksum(key: &Key, code: &[u8]) -> [u8; blake3::HASH_LEN] {
    let mut hash = Blake3::new();
    hash.update(key);
    hash.update(code);

    hash.finish()
}

impl Cache {
    /// Returns the cache of the user for a kind of device, if there is a place for it.
    pub fn of_user(device: &str) -> Option<Self> {
        Some(Self::at(yo_device::cache()?.join(device)))
    }

    /// Returns the cache in a folder, which appears with the first file.
    pub fn at(dir: PathBuf) -> Self {
        Self { dir }
    }

    fn path(&self, key: &Key) -> PathBuf {
        let name: String = key.iter().map(|b| format!("{b:02x}")).collect();

        self.dir.join(name + ".o")
    }

    /// Returns stored code, if it is there and intact.
    pub fn load(&self, key: &Key) -> Option<Vec<u8>> {
        let mut file = fs::read(self.path(key)).ok()?;
        let (sum, code) = file.split_first_chunk::<{ blake3::HASH_LEN }>()?;
        if *sum != checksum(key, code) {
            return None;
        }

        file.drain(..blake3::HASH_LEN);

        Some(file)
    }

    /// Stores code.
    pub fn store(&self, key: &Key, code: &[u8]) {
        static COUNT: AtomicU32 = AtomicU32::new(0);

        let count = COUNT.fetch_add(1, Ordering::Relaxed);
        let path = self.path(key);
        // Processes in different containers can have the same number, but they write to the
        // same file only if it is for the same kernel.
        let part = path.with_extension(format!("{}-{count}.part", process::id()));
        let file = [&checksum(key, code), code].concat();

        let done = fs::create_dir_all(&self.dir)
            .and_then(|()| fs::write(&part, file))
            .and_then(|()| fs::rename(&part, path));

        if done.is_err() {
            let _ = fs::remove_file(&part);
        }

        // One look for each process is enough, as it only adds a few files.
        if count == 0 {
            self.shrink(MOST);
        }
    }

    /// Removes the oldest files if there are more than `most` bytes.
    fn shrink(&self, most: u64) {
        let mut files: Vec<_> = (fs::read_dir(&self.dir).into_iter().flatten().flatten())
            .filter_map(|file| {
                let data = file.metadata().ok()?;
                Some((data.modified().ok()?, data.len(), file.path()))
            })
            .collect();
        let mut size: u64 = files.iter().map(|f| f.1).sum();
        if size <= most {
            return;
        }

        files.sort_unstable();

        for (_, len, path) in files {
            if size <= most / 2 {
                break;
            }

            // Another process may have been faster.
            let stays = fs::remove_file(path).is_err_and(|e| e.kind() != ErrorKind::NotFound);
            if !stays {
                size -= len;
            }
        }
    }
}
