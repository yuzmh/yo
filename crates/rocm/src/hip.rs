//! The functions of HIP that Yo calls.
//!
//! They are declared by hand and looked up when a device is opened, so that Yo needs
//! neither headers nor libraries of ROCm to be built. The values below are the same from
//! HIP 6 on.

use std::{
    ffi::{CStr, c_char, c_int, c_uint, c_void},
    ptr,
    sync::OnceLock,
};

use yo_device::{Error, Result};

use crate::load::{Library, table};

/// A queue of launches and copies, which run in order.
pub(crate) type Stream = *mut c_void;

/// Loaded code.
pub(crate) type Module = *mut c_void;

/// A kernel of a module.
pub(crate) type Function = *mut c_void;

/// A place in a stream that can be waited for.
pub(crate) type Event = *mut c_void;

/// What a launch does to an array of these: it reads pairs of a name and a value.
pub(crate) mod param {
    use std::{ffi::c_void, ptr};

    /// The arguments as one buffer.
    pub const BUFFER: *mut c_void = ptr::without_provenance_mut(1);

    /// The size of the buffer.
    pub const SIZE: *mut c_void = ptr::without_provenance_mut(2);

    /// The end of the array.
    pub const END: *mut c_void = ptr::without_provenance_mut(3);
}

/// Properties of a device.
pub(crate) mod attr {
    use std::ffi::c_int;

    /// The most threads of a block.
    pub const THREADS: c_int = 56;

    /// The bytes of shared memory of a block.
    pub const SHARED: c_int = 74;

    /// The threads of a subgroup.
    pub const SUBGROUP: c_int = 87;
}

/// The device has not enough memory.
pub(crate) const FULL: c_int = 2;

/// There is no device.
const NONE: c_int = 100;

/// An event that takes no time, as nobody asks for it.
const PLAIN: c_uint = 2;

/// Where the name of the chip is in the structure `hipDeviceProp_tR0600`. A new layout gets
/// a new name, as this one did in ROCm 6.
const CHIP: usize = 1160;

table! {
    /// The functions of HIP.
    Table {
        hipInit(c_uint);
        hipGetDeviceCount(*mut c_int);
        hipGetDevice(*mut c_int);
        hipSetDevice(c_int);
        hipDeviceGetAttribute(*mut c_int, c_int, c_int);
        hipDeviceGetName(*mut c_char, c_int, c_int);
        hipDeviceTotalMem(*mut usize, c_int);
        hipGetDevicePropertiesR0600(*mut u64, c_int);
        hipMalloc(*mut *mut c_void, usize);
        hipFree(*mut c_void);
        hipHostMalloc(*mut *mut c_void, usize, c_uint);
        hipHostFree(*mut c_void);
        hipMemcpyHtoDAsync(*mut c_void, *const c_void, usize, Stream);
        hipMemcpyDtoHAsync(*mut c_void, *mut c_void, usize, Stream);
        hipStreamCreateWithFlags(*mut Stream, c_uint);
        hipStreamDestroy(Stream);
        hipStreamSynchronize(Stream);
        hipEventCreateWithFlags(*mut Event, c_uint);
        hipEventRecord(Event, Stream);
        hipEventSynchronize(Event);
        hipEventDestroy(Event);
        hipModuleLoadData(*mut Module, *const c_void);
        hipModuleUnload(Module);
        hipModuleGetFunction(*mut Function, Module, *const c_char);
        hipModuleLaunchKernel(
            Function, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Stream,
            *mut *mut c_void, *mut *mut c_void
        );
    }
}

/// HIP, ready to be called.
pub(crate) struct Hip {
    pub fns: Table,
    text: unsafe extern "C" fn(c_int) -> *const c_char,

    /// The number of devices.
    pub count: c_int,
}

impl Hip {
    /// Returns HIP, which is opened once for this process.
    pub fn open() -> Result<&'static Self> {
        static HIP: OnceLock<Result<Hip>> = OnceLock::new();

        HIP.get_or_init(Self::load).as_ref().map_err(Clone::clone)
    }

    fn load() -> Result<Self> {
        let wrong = |e| Error::new(format!("rocm: cannot open HIP, the runtime of ROCm: {e}"));
        let lib = Library::open(&["libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so"])
            .map_err(wrong)?;

        let mut hip = Self {
            fns: Table::load(&lib).map_err(wrong)?,
            text: lib.find("hipGetErrorString").map_err(wrong)?,
            count: 0,
        };

        // SAFETY: the flags have to be zero.
        hip.check("HIP does not start", unsafe { (hip.fns.hipInit)(0) })?;

        let mut count = 0;
        // SAFETY: the number can be written.
        hip.check("cannot count devices", unsafe {
            (hip.fns.hipGetDeviceCount)(&mut count)
        })?;
        hip.count = count;

        Ok(hip)
    }

    /// Turns a code of HIP into an error. `what` says what failed.
    pub fn check(&self, what: &str, code: c_int) -> Result<()> {
        if code == 0 {
            return Ok(());
        }

        Err(self.error(what, code))
    }

    #[cold]
    fn error(&self, what: &str, code: c_int) -> Error {
        // SAFETY: HIP returns a text that lives forever, for each number.
        let text = unsafe {
            let text = (self.text)(code);
            (!text.is_null()).then(|| CStr::from_ptr(text).to_string_lossy())
        };
        let text = text.as_deref().unwrap_or("unknown error");

        let hint = if code == NONE {
            " (is there a card, and may this user open /dev/kfd?)"
        } else {
            ""
        };

        Error::new(format!("rocm: {what}: {text}{hint}"))
    }

    /// Returns the current device of this thread, or the error of a kernel that failed.
    /// Waiting for a kernel does not tell, but every other call does.
    pub fn current(&self) -> Result<c_int> {
        let mut out = 0;
        // SAFETY: the number can be written.
        self.check("a launch failed", unsafe {
            (self.fns.hipGetDevice)(&mut out)
        })?;

        Ok(out)
    }

    /// Returns a number that describes a device.
    pub fn attribute(&self, index: c_int, attribute: c_int) -> Result<u32> {
        let mut out = 0;
        // SAFETY: the number can be written.
        self.check("cannot read a property", unsafe {
            (self.fns.hipDeviceGetAttribute)(&mut out, attribute, index)
        })?;

        u32::try_from(out).map_err(|_| Error::new("rocm: a property of the card is negative"))
    }

    /// Returns the name of a card for people.
    pub fn name(&self, index: c_int) -> Result<String> {
        let mut text = [0; 256];
        // SAFETY: HIP writes at most as many bytes as it is told.
        self.check("cannot read the name of the card", unsafe {
            (self.fns.hipDeviceGetName)(text.as_mut_ptr().cast(), text.len() as c_int, index)
        })?;

        Ok(until_zero(&text))
    }

    /// Returns the name of the chip of a card, such as `gfx1032`.
    pub fn chip(&self, index: c_int) -> Result<String> {
        // The structure has 1,472 bytes in all versions, and HIP fills nothing more.
        let mut words = [0u64; 1024];
        // SAFETY: there is more than enough room.
        self.check("cannot read the properties of the card", unsafe {
            (self.fns.hipGetDevicePropertiesR0600)(words.as_mut_ptr(), index)
        })?;

        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_ne_bytes()).collect();

        Ok(until_zero(&bytes[CHIP..CHIP + 256]))
    }

    /// Returns the bytes of memory of a card.
    pub fn memory(&self, index: c_int) -> Result<u64> {
        let mut out = 0;
        // SAFETY: the number can be written.
        self.check("cannot read the size of the memory", unsafe {
            (self.fns.hipDeviceTotalMem)(&mut out, index)
        })?;

        Ok(out as u64)
    }

    /// Creates an event.
    pub fn event(&self) -> Result<Event> {
        let mut out = ptr::null_mut();
        // SAFETY: the pointer can be written.
        self.check("cannot create an event", unsafe {
            (self.fns.hipEventCreateWithFlags)(&mut out, PLAIN)
        })?;

        Ok(out)
    }
}

/// Returns the text before the first zero.
fn until_zero(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());

    String::from_utf8_lossy(&bytes[..end]).into_owned()
}
