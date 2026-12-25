//! Libraries that are opened while the program runs.

use yo_device::{Error, Result};

/// A library, which stays open until the process ends.
#[derive(Clone, Copy)]
pub(crate) struct Library(#[cfg(target_os = "linux")] *mut libc::c_void);

// SAFETY: the handle is only used to look up symbols, which any thread may do.
unsafe impl Send for Library {}
// SAFETY: as above.
unsafe impl Sync for Library {}

#[cfg(target_os = "linux")]
impl Library {
    /// Opens the first library that exists. The names go from the best to the worst.
    ///
    /// One that this process has already is taken first, since two copies of ROCm would
    /// both want the card. Then come `$ROCM_PATH`, `/opt/rocm`, and the places of the
    /// system.
    pub fn open(names: &[&str]) -> Result<Self> {
        use std::{env, path::PathBuf};

        // Local, so that its symbols cannot take the place of others: ROCm brings an LLVM
        // of its own.
        let flags = libc::RTLD_NOW | libc::RTLD_LOCAL;

        for name in names {
            if let Ok(lib) = Self::load(name, flags | libc::RTLD_NOLOAD) {
                return Ok(lib);
            }
        }

        let root = env::var_os("ROCM_PATH").map(PathBuf::from);
        let dirs = (root.into_iter().chain([PathBuf::from("/opt/rocm")])).map(|p| p.join("lib"));

        for dir in dirs {
            for path in names.iter().map(|name| dir.join(name)) {
                // A library that is there but does not load tells more than one that is not.
                if let Some(path) = path.to_str().filter(|_| path.exists()) {
                    return Self::load(path, flags);
                }
            }
        }

        let mut last = Error::new("no name");

        for name in names {
            match Self::load(name, flags) {
                Ok(lib) => return Ok(lib),
                Err(e) => last = e,
            }
        }

        Err(last)
    }

    fn load(path: &str, flags: libc::c_int) -> Result<Self> {
        use std::ffi::{CStr, CString};

        let name = CString::new(path).map_err(Error::new)?;
        // SAFETY: the name ends with a zero. The library runs code when it is loaded, which
        // is what the user of this device asks for.
        let raw = unsafe { libc::dlopen(name.as_ptr(), flags) };

        if !raw.is_null() {
            return Ok(Self(raw));
        }

        // SAFETY: the text belongs to this thread until its next call of these functions.
        let text = unsafe {
            let text = libc::dlerror();
            (!text.is_null()).then(|| CStr::from_ptr(text).to_string_lossy().into_owned())
        };

        Err(Error::new(
            text.unwrap_or_else(|| format!("{path}: not loaded")),
        ))
    }

    /// Returns a function.
    ///
    /// # Contract
    ///
    /// `T` is the type of a function pointer, and the function has this type.
    pub fn find<T: Copy>(&self, name: &str) -> Result<T> {
        use std::ffi::CString;

        const { assert!(size_of::<T>() == size_of::<*mut libc::c_void>()) }

        let text = CString::new(name).map_err(Error::new)?;
        // SAFETY: the library is open, and the name ends with a zero.
        let raw = unsafe { libc::dlsym(self.0, text.as_ptr()) };

        if raw.is_null() {
            return Err(Error::new(format!("this version of ROCm has no `{name}`")));
        }

        // SAFETY: both have the size of a pointer, and the caller knows the type.
        Ok(unsafe { std::mem::transmute_copy(&raw) })
    }
}

#[cfg(not(target_os = "linux"))]
impl Library {
    pub fn open(_: &[&str]) -> Result<Self> {
        Err(Error::new("Yo uses ROCm only on Linux"))
    }

    pub fn find<T: Copy>(&self, _: &str) -> Result<T> {
        unreachable!("no library is open")
    }
}

/// Declares a table of functions that a library has under the same names.
macro_rules! table {
    ($(#[$doc:meta])* $table:ident { $($name:ident($($arg:ty),*);)* }) => {
        $(#[$doc])*
        #[allow(non_snake_case, reason = "the names are those of the library")]
        pub(crate) struct $table {
            $(pub $name: unsafe extern "C" fn($($arg),*) -> std::ffi::c_int,)*
        }

        impl $table {
            fn load(lib: &$crate::load::Library) -> yo_device::Result<Self> {
                Ok(Self { $($name: lib.find(stringify!($name))?,)* })
            }
        }
    };
}

pub(crate) use table;
