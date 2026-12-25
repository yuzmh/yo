//! From an object file to a file that HIP loads.
//!
//! LLVM writes relocatable objects, while the loader of ROCm takes shared ones. The
//! library `amd_comgr` links them. HIP needs it too, so it is there wherever HIP is.

use std::{
    ffi::{CStr, CString, c_char, c_int},
    ptr,
    sync::OnceLock,
};

use yo_device::{Error, Result};

use crate::load::{Library, table};

/// Objects of the library are numbers, in a structure of this size.
type Handle = u64;

/// Kinds of data.
mod kind {
    use std::ffi::c_int;

    pub const LOG: c_int = 5;
    pub const RELOCATABLE: c_int = 7;
    pub const EXECUTABLE: c_int = 8;
}

/// The action that makes a shared object. Version 2 of the library had other numbers.
const LINK: c_int = 7;

/// The version of the library that the numbers belong to.
const MAJOR: usize = 3;

table! {
    /// The functions of `amd_comgr`.
    Table {
        amd_comgr_create_data(c_int, *mut Handle);
        amd_comgr_release_data(Handle);
        amd_comgr_set_data(Handle, usize, *const c_char);
        amd_comgr_set_data_name(Handle, *const c_char);
        amd_comgr_get_data(Handle, *mut usize, *mut c_char);
        amd_comgr_create_data_set(*mut Handle);
        amd_comgr_destroy_data_set(Handle);
        amd_comgr_data_set_add(Handle, Handle);
        amd_comgr_action_data_get_data(Handle, c_int, usize, *mut Handle);
        amd_comgr_create_action_info(*mut Handle);
        amd_comgr_destroy_action_info(Handle);
        amd_comgr_action_info_set_isa_name(Handle, *const c_char);
        amd_comgr_action_info_set_logging(Handle, bool);
        amd_comgr_do_action(c_int, Handle, Handle, Handle);
        amd_comgr_status_string(c_int, *mut *const c_char);
    }
}

/// The linker.
pub(crate) struct Linker {
    fns: Table,
}

/// An object of the library that is released at the end.
struct Owned {
    raw: Handle,
    release: unsafe extern "C" fn(Handle) -> c_int,
}

impl Drop for Owned {
    fn drop(&mut self) {
        // SAFETY: the object was created with the function that belongs to this one.
        unsafe { (self.release)(self.raw) };
    }
}

impl Linker {
    /// Returns the linker of this process.
    pub fn open() -> Result<&'static Self> {
        static LINKER: OnceLock<Result<Linker>> = OnceLock::new();

        (LINKER.get_or_init(Self::load).as_ref()).map_err(Clone::clone)
    }

    fn load() -> Result<Self> {
        let wrong = |e| Error::new(format!("rocm: cannot open the library amd_comgr: {e}"));
        let lib = Library::open(&["libamd_comgr.so.3", "libamd_comgr.so"]).map_err(wrong)?;

        let version: unsafe extern "C" fn(*mut usize, *mut usize) =
            lib.find("amd_comgr_get_version").map_err(wrong)?;
        let (mut major, mut minor) = (0, 0);
        // SAFETY: both numbers can be written.
        unsafe { version(&mut major, &mut minor) };

        if major != MAJOR {
            return Err(Error::new(format!(
                "rocm: amd_comgr has the version {major}.{minor}, and Yo needs {MAJOR}, as \
                 ROCm 6.4 and newer have"
            )));
        }

        Ok(Self {
            fns: Table::load(&lib).map_err(wrong)?,
        })
    }

    /// Links an object file for a chip, such as `gfx90a:sramecc+:xnack-`.
    pub fn link(&self, object: &[u8], chip: &str) -> Result<Vec<u8>> {
        let f = &self.fns;
        let isa = CString::new(format!("amdgcn-amd-amdhsa--{chip}")).map_err(Error::new)?;

        let (input, output) = (self.set()?, self.set()?);
        let data = self.create(f.amd_comgr_release_data, |out| {
            // SAFETY: `out` can be written.
            unsafe { (f.amd_comgr_create_data)(kind::RELOCATABLE, out) }
        })?;
        let action = self.create(f.amd_comgr_destroy_action_info, |out| {
            // SAFETY: `out` can be written.
            unsafe { (f.amd_comgr_create_action_info)(out) }
        })?;

        // SAFETY: the objects live, the names end with a zero, and the library copies what
        // the pointers lead to.
        let done = unsafe {
            self.check((f.amd_comgr_set_data)(
                data.raw,
                object.len(),
                object.as_ptr().cast(),
            ))?;
            self.check((f.amd_comgr_set_data_name)(data.raw, c"kernel.o".as_ptr()))?;
            self.check((f.amd_comgr_data_set_add)(input.raw, data.raw))?;
            self.check((f.amd_comgr_action_info_set_isa_name)(
                action.raw,
                isa.as_ptr(),
            ))?;
            self.check((f.amd_comgr_action_info_set_logging)(action.raw, true))?;

            self.check((f.amd_comgr_do_action)(
                LINK, action.raw, input.raw, output.raw,
            ))
        };

        done.map_err(|e| {
            let log = self.first(&output, kind::LOG).unwrap_or_default();
            Error::new(format!("{e}: {}", String::from_utf8_lossy(&log).trim_end()))
        })?;

        self.first(&output, kind::EXECUTABLE)
    }

    fn set(&self) -> Result<Owned> {
        self.create(self.fns.amd_comgr_destroy_data_set, |out| {
            // SAFETY: `out` can be written.
            unsafe { (self.fns.amd_comgr_create_data_set)(out) }
        })
    }

    fn create(
        &self,
        release: unsafe extern "C" fn(Handle) -> c_int,
        f: impl FnOnce(*mut Handle) -> c_int,
    ) -> Result<Owned> {
        let mut raw = 0;
        self.check(f(&mut raw))?;

        Ok(Owned { raw, release })
    }

    /// Returns the bytes of the first data of a kind in a set.
    fn first(&self, set: &Owned, kind: c_int) -> Result<Vec<u8>> {
        let f = &self.fns;
        let data = self.create(f.amd_comgr_release_data, |out| {
            // SAFETY: the set lives, and `out` can be written.
            unsafe { (f.amd_comgr_action_data_get_data)(set.raw, kind, 0, out) }
        })?;

        let mut size = 0;
        // SAFETY: the data lives. Without a place for the bytes, only the size is written.
        self.check(unsafe { (f.amd_comgr_get_data)(data.raw, &mut size, ptr::null_mut()) })?;

        let mut out = vec![0; size];
        // SAFETY: there is room for `size` bytes.
        self.check(unsafe {
            (f.amd_comgr_get_data)(data.raw, &mut size, out.as_mut_ptr().cast())
        })?;

        Ok(out)
    }

    fn check(&self, code: c_int) -> Result<()> {
        if code == 0 {
            return Ok(());
        }

        let mut text = ptr::null();
        // SAFETY: the library writes a pointer to a text that lives forever, or nothing.
        let text = unsafe {
            (self.fns.amd_comgr_status_string)(code, &mut text);
            (!text.is_null()).then(|| CStr::from_ptr(text).to_string_lossy())
        };

        Err(Error::new(format!(
            "rocm: amd_comgr cannot link a kernel: {}",
            text.as_deref().unwrap_or("unknown error")
        )))
    }
}
