//! Devices by name, and the kernels compiled for them.

use std::{
    hash::{Hash, Hasher},
    sync::{Arc, Mutex, MutexGuard, PoisonError, Weak},
};

use rustc_hash::FxHashMap;
use yo_cpu::Cpu;
use yo_device::{Caps, Error, Result};
use yo_opt::Level;
use yo_rocm::Rocm;
use yo_yl::{Func, Scalar};

use crate::{Array, Kernel, fuse::Cache, sim::Sim};

/// Connects to the backend with a name.
///
/// This is the only place that knows the backends.
fn connect(name: &str, level: Level) -> Result<Arc<dyn yo_device::Device>> {
    match name {
        "ref" => Ok(Arc::new(Sim::new())),
        "cpu" => Ok(Arc::new(Cpu::new(level)?)),

        _ => match card(name) {
            Some(index) => Ok(Arc::new(Rocm::open(index, level)?)),

            None => Err(Error::new(format!(
                "no device `{name}`: the names are `ref`, `cpu`, and `rocm` or `rocm:1` for \
                 a GPU"
            ))),
        },
    }
}

/// Reads the number of a card from a name such as `rocm:1`. `rocm` is the first card.
fn card(name: &str) -> Option<u32> {
    let rest = name.strip_prefix("rocm")?;
    if rest.is_empty() {
        return Some(0);
    }

    let digits = rest.strip_prefix(':')?;
    // Another way to write a number would open the card a second time.
    let index: u32 = digits.parse().ok()?;

    (index.to_string() == digits).then_some(index)
}

/// Devices that are open, so that a name leads to the same one everywhere.
type Opened = Mutex<Vec<(String, Level, Weak<Inner>)>>;

/// Opens a device, or returns it if it is open already.
///
/// The names are `ref`, which interprets kernels to test and debug them, `cpu`, and `rocm`
/// for a GPU of AMD. `rocm:1` is the second one, and `rocm:0` the same as `rocm`.
///
/// `level` says how much kernels are optimized for this device.
pub fn open(name: &str, level: Level) -> Result<Device> {
    static OPENED: Opened = Mutex::new(Vec::new());

    let name = if name == "rocm:0" { "rocm" } else { name };

    let mut opened = OPENED.lock().unwrap_or_else(PoisonError::into_inner);
    opened.retain(|(.., device)| device.strong_count() > 0);

    let known = (opened.iter())
        .find(|(n, l, _)| n == name && *l == level)
        .and_then(|(.., device)| device.upgrade());

    if let Some(inner) = known {
        return Ok(Device { inner });
    }

    let device = Device::new(name, level, connect(name, level)?);
    opened.push((name.into(), level, Arc::downgrade(&device.inner)));

    Ok(device)
}

struct Inner {
    name: String,
    level: Level,
    raw: Arc<dyn yo_device::Device>,

    /// Compiled kernels by their text and subgroup size, which the text lacks.
    kernels: Mutex<FxHashMap<(String, u32), Arc<Kernel>>>,

    /// Kernels of expressions. The lock also orders evaluation and writes.
    graph: Mutex<Cache>,
}

/// An open device. Clones lead to the same one.
///
/// It stays open as long as it, an array or a kernel exists.
#[derive(Clone)]
pub struct Device {
    inner: Arc<Inner>,
}

/// Devices are equal if they were opened with the same name and level.
impl PartialEq for Device {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}

impl Eq for Device {}

impl Hash for Device {
    fn hash<H: Hasher>(&self, state: &mut H) {
        Arc::as_ptr(&self.inner).hash(state);
    }
}

impl Device {
    /// Returns a device that a backend of the caller runs. [`open`] does not know it by its
    /// name.
    ///
    /// The host reads and writes the memory of a backend whose kind is a CPU at the
    /// addresses that kernels see.
    pub fn new(name: &str, level: Level, raw: Arc<dyn yo_device::Device>) -> Self {
        let inner = Arc::new(Inner {
            name: name.into(),
            level,
            raw,
            kernels: Mutex::default(),
            graph: Mutex::default(),
        });

        Self { inner }
    }

    /// Returns the name that opens the device.
    pub fn name(&self) -> &str {
        &self.inner.name
    }

    /// Returns how much kernels are optimized.
    pub fn level(&self) -> Level {
        self.inner.level
    }

    /// Returns what the device can do.
    pub fn caps(&self) -> &Caps {
        self.inner.raw.caps()
    }

    /// Reserves an array of `len` elements with undefined contents.
    pub fn array(&self, elem: Scalar, len: usize) -> Result<Array> {
        Array::new(self.inner.raw.clone(), elem, len)
    }

    /// Optimizes and compiles a kernel, or returns it if that happened before.
    pub fn compile(&self, func: &Func) -> Result<Arc<Kernel>> {
        let key = (func.to_string(), func.subgroup);

        if let Some(kernel) = self.kernels().get(&key) {
            return Ok(kernel.clone());
        }

        // Others can use the device meanwhile. If two compile the same kernel, the
        // first result stays.
        let new = Arc::new(self.make(func)?);

        Ok(self.kernels().entry(key).or_insert(new).clone())
    }

    /// Optimizes and compiles a kernel that the device does not remember.
    pub(crate) fn make(&self, func: &Func) -> Result<Kernel> {
        Kernel::new(self.inner.raw.clone(), func, self.level())
    }

    /// Forgets all compiled kernels.
    pub fn clear(&self) {
        self.kernels().clear();
        self.graph().clear();
    }

    /// Locks the expressions of the device.
    pub(crate) fn graph(&self) -> MutexGuard<'_, Cache> {
        (self.inner.graph.lock()).unwrap_or_else(PoisonError::into_inner)
    }

    /// Waits for all launches.
    pub fn sync(&self) -> Result<()> {
        self.inner.raw.sync()
    }

    fn kernels(&self) -> MutexGuard<'_, FxHashMap<(String, u32), Arc<Kernel>>> {
        (self.inner.kernels.lock()).unwrap_or_else(PoisonError::into_inner)
    }
}
