//! Machine code on disk.
//!
//! A file has the name of its key and holds a checksum before the code. Files appear
//! under their name only when they are complete, so processes can share the folder. Any
//! failure here only means that a kernel is compiled again.

use std::{
    env, fs,
    hash::{Hash, Hasher},
    path::PathBuf,
    process,
    sync::atomic::{AtomicU32, Ordering},
};

use llvr::blake3;
use yo_yl::{Blk, Func, Val};

/// The name of a kernel for a certain processor and compiler.
pub(crate) type Key = [u8; blake3::HASH_LEN];

/// The size of all files in bytes above which the oldest go, until half is left.
const MOST: u64 = 256 << 20;

/// A folder with machine code.
pub(crate) struct Cache {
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
pub(crate) fn key(f: &Func, tag: &str) -> Key {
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

impl Cache {
    /// Returns the cache of the user, if there is a place for it.
    pub fn of_user() -> Option<Self> {
        let var = |name: &str| {
            let path = PathBuf::from(env::var_os(name)?);
            // The specification of XDG tells to ignore relative paths.
            path.is_absolute().then_some(path)
        };
        let base = var("XDG_CACHE_HOME").or_else(|| Some(var("HOME")?.join(".cache")))?;

        Some(Self::at(base.join("yo").join("cpu")))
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
        let sum = file.first_chunk::<{ blake3::HASH_LEN }>()?;
        if *sum != blake3::hash(&file[sum.len()..]) {
            return None;
        }

        file.drain(..blake3::HASH_LEN);

        Some(file)
    }

    /// Stores code.
    pub fn store(&self, key: &Key, code: &[u8]) {
        static COUNT: AtomicU32 = AtomicU32::new(0);

        let count = COUNT.fetch_add(1, Ordering::Relaxed);
        let part = self.dir.join(format!("{}-{count}.part", process::id()));
        let mut file = blake3::hash(code).to_vec();
        file.extend_from_slice(code);

        let done = fs::create_dir_all(&self.dir)
            .and_then(|()| fs::write(&part, file))
            .and_then(|()| fs::rename(&part, self.path(key)));
        if done.is_err() {
            let _ = fs::remove_file(&part);
        }

        // One look for each process is enough, as it only adds a few files.
        if count == 0 {
            self.shrink(MOST);
        }
    }

    /// Removes the oldest files if there are more than `most` bytes.
    pub fn shrink(&self, most: u64) {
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
            if fs::remove_file(path).is_ok() {
                size -= len;
            }
        }
    }
}
