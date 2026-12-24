//! Devices by name, and the kernels compiled for them.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

use rustc_hash::FxHashMap;
use yo_cpu::Cpu;
use yo_device::{Caps, Error, Result};
use yo_opt::Level;
use yo_vulkan::Vulkan;
use yo_yl::{Func, Scalar};

use crate::{Array, Kernel, fuse::Cache, sim::Sim};

/// Connects to the backend with a name such as `cpu` or `vulkan:0`.
///
/// This is the only place that knows the backends.
fn connect(name: &str, level: Level) -> Result<Arc<dyn yo_device::Device>> {
    let index = name.strip_prefix("vulkan:").and_then(|n| n.parse().ok());

    match (name, index) {
        ("ref", _) => Ok(Arc::new(Sim::new())),
        ("cpu", _) => Ok(Arc::new(Cpu::new(level)?)),
        (_, Some(index)) => Ok(Arc::new(Vulkan::open(index)?)),

        _ => Err(Error::new(format!(
            "no device `{name}`: the names are `ref`, `cpu` and `vulkan:0`, `vulkan:1`, ..."
        ))),
    }
}

/// Devices that are open, so that a name leads to the same one everywhere.
type Opened = Mutex<Vec<(String, Level, Weak<Inner>)>>;

/// Opens a device, or returns it if it is open already.
///
/// The names are `ref`, which interprets kernels to test and debug them, `cpu`, and
/// `vulkan:0` and so on. `vulkan` is the first of these. `level` says how much
/// kernels are optimized for this device.
pub fn open(name: &str, level: Level) -> Result<Device> {
    static OPENED: Opened = Mutex::new(Vec::new());

    let name = if name == "vulkan" { "vulkan:0" } else { name };
    let mut opened = OPENED.lock().unwrap_or_else(PoisonError::into_inner);
    opened.retain(|(.., device)| device.strong_count() > 0);

    let known = (opened.iter())
        .find(|(n, l, _)| n == name && *l == level)
        .and_then(|(.., device)| device.upgrade());

    if let Some(inner) = known {
        return Ok(Device { inner });
    }

    let inner = Arc::new(Inner {
        name: name.into(),
        level,
        raw: connect(name, level)?,
        kernels: Mutex::default(),
        graph: Mutex::default(),
    });
    opened.push((name.into(), level, Arc::downgrade(&inner)));

    Ok(Device { inner })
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

impl Device {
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
        let new = Arc::new(Kernel::new(self.inner.raw.clone(), func, self.level())?);

        Ok(self.kernels().entry(key).or_insert(new).clone())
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

    /// Returns whether both are the same device, opened with the same level.
    pub fn is(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    fn kernels(&self) -> MutexGuard<'_, FxHashMap<(String, u32), Arc<Kernel>>> {
        (self.inner.kernels.lock()).unwrap_or_else(PoisonError::into_inner)
    }
}
