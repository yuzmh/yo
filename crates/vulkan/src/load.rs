//! Shaders that somebody wrote by hand.
//!
//! Text goes to a compiler of the machine, in a directory that only this user can read.
//! Whatever comes back, or was given as a module, is checked before the driver sees it:
//! drivers trust modules, and may crash or hang on a wrong one.

use std::{
    env,
    ffi::CString,
    fs,
    io::{ErrorKind, Write},
    path::{Path, PathBuf},
    process::{self, Command, Stdio},
    sync::atomic::{AtomicU32, Ordering},
};

use yo_device::{Error, Lang, Result, Source};

use crate::{
    gpu::Gpu,
    spv::{HEADER, MAGIC, VERSION, insts},
};

/// The kind of entry point that runs without a picture.
const COMPUTE: u32 = 5;

// Instructions.
const ENTRY_POINT: u16 = 15;
const EXECUTION_MODE: u16 = 16;
const CAPABILITY: u16 = 17;
const CONSTANT: u16 = 43;
const SPEC_CONSTANT: u16 = 50;
const DECORATE: u16 = 71;
const EXECUTION_MODE_ID: u16 = 331;

// Decorations and modes.
const BINDING: u32 = 33;
const DESCRIPTOR_SET: u32 = 34;
const LOCAL_SIZE: u32 = 17;
const LOCAL_SIZE_ID: u32 = 38;

/// Returns the module for a source, and the name of its entry point.
pub(crate) fn load(source: &Source<'_>, gpu: &Gpu) -> Result<(Vec<u32>, CString)> {
    let wrong = |e: Error| Error::new(format!("{}: {e}", source.name));

    let words = match source.lang {
        Lang::Spirv => words(source.code),
        Lang::Hlsl | Lang::Glsl => translate(source).and_then(|bytes| words(&bytes)),
    }
    .map_err(wrong)?;

    let entry = check(&words, source.subgroup, gpu).map_err(wrong)?;
    validate(&words).map_err(wrong)?;

    Ok((words, entry))
}

fn words(bytes: &[u8]) -> Result<Vec<u32>> {
    let (words, rest) = bytes.as_chunks();
    let words: Vec<u32> = words.iter().map(|&w| u32::from_ne_bytes(w)).collect();

    if !rest.is_empty() || words.len() < HEADER || words[0] != MAGIC {
        return Err(Error::new("not a module of SPIR-V"));
    }

    if words[1] > VERSION {
        return Err(Error::new("unsupported: SPIR-V after version 1.6"));
    }

    // Everything else can rely on whole instructions.
    let mut at = HEADER;

    while at < words.len() {
        let len = (words[at] >> 16) as usize;

        if len == 0 || len > words.len() - at {
            return Err(Error::new(format!("word {at} of the module is damaged")));
        }

        at += len;
    }

    Ok(words)
}

/// Checks what the device has to know, and returns the name of the entry point.
fn check(words: &[u32], subgroup: u32, gpu: &Gpu) -> Result<CString> {
    let mut entries = Vec::new();

    for (op, args) in insts(words) {
        match (op, args) {
            (CAPABILITY, &[c]) if !gpu.capabilities.contains(&c) => {
                return Err(Error::new(format!("unsupported: capability {c} of SPIR-V")));
            }

            (DECORATE, &[_, BINDING | DESCRIPTOR_SET, ..]) => {
                return Err(Error::new(
                    "unsupported: bindings, as buffers are addresses in push constants",
                ));
            }

            (ENTRY_POINT, &[COMPUTE, id, ref name @ ..]) => {
                let bytes = name.iter().flat_map(|w| w.to_le_bytes());
                let bytes: Vec<u8> = bytes.take_while(|&b| b != 0).collect();
                let name = CString::new(bytes).expect("it ends before a zero");

                entries.push((id, name));
            }

            _ => {}
        }
    }

    let place = if entries.len() == 1 {
        Some(0)
    } else {
        entries.iter().position(|e| e.1.as_c_str() == c"main")
    };

    let Some(place) = place else {
        return Err(Error::new("there is no compute shader `main`"));
    };

    let (id, name) = entries.swap_remove(place);
    let Some(size) = size(words, id) else {
        return Err(Error::new("the workgroup has no constant size"));
    };

    check_size(size, subgroup, gpu)?;

    Ok(name)
}

/// Returns the size of the workgroups of an entry point.
fn size(words: &[u32], entry: u32) -> Option<[u32; 3]> {
    let constant = |id: u32| {
        insts(words).find_map(|(op, args)| match (op, args) {
            (CONSTANT | SPEC_CONSTANT, &[_, to, n]) if to == id => Some(n),
            _ => None,
        })
    };

    insts(words).find_map(|(op, args)| match (op, args) {
        (EXECUTION_MODE, &[to, LOCAL_SIZE, x, y, z]) if to == entry => Some([x, y, z]),

        (EXECUTION_MODE_ID, &[to, LOCAL_SIZE_ID, x, y, z]) if to == entry => {
            Some([constant(x)?, constant(y)?, constant(z)?])
        }

        _ => None,
    })
}

/// Checks the size of workgroups, and that they consist of whole subgroups.
fn check_size(size: [u32; 3], subgroup: u32, gpu: &Gpu) -> Result<()> {
    let limits = &gpu.limits;
    let threads: u64 = size.iter().map(|&n| u64::from(n)).product();
    let fits = (size.iter().zip(limits.max_compute_work_group_size))
        .all(|(&n, most)| (1..=most).contains(&n));

    if !fits || threads > u64::from(limits.max_compute_work_group_invocations) {
        return Err(Error::new(format!("unsupported: workgroups of {size:?}")));
    }

    if subgroup == 0 {
        return Ok(());
    }

    let (least, most) = gpu.target.caps.subgroups;

    if most == 1 || !subgroup.is_power_of_two() || !(least..=most).contains(&subgroup) {
        return Err(Error::new(format!("unsupported: subgroups of {subgroup}")));
    }

    if !size[0].is_multiple_of(subgroup) {
        return Err(Error::new(format!(
            "rows of {} threads do not consist of subgroups of {subgroup}",
            size[0]
        )));
    }

    Ok(())
}

/// Lets `spirv-val` check a module, if it is installed.
fn validate(words: &[u32]) -> Result<()> {
    let child = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3", "--scalar-block-layout", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn();

    let Ok(mut child) = child else {
        return Ok(());
    };

    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_ne_bytes()).collect();
    let mut input = child.stdin.take().expect("it is a pipe");

    // If the validator stops early, its answer says why.
    let _ = input.write_all(&bytes);
    drop(input);

    let out = child
        .wait_with_output()
        .map_err(|e| Error::new(format!("spirv-val: {e}")))?;

    if out.status.success() {
        return Ok(());
    }

    Err(message("spirv-val", &out))
}

/// Compiles text to the bytes of a module.
fn translate(source: &Source<'_>) -> Result<Vec<u8>> {
    let dir = Dir::new()?;

    let ending = if source.lang == Lang::Hlsl {
        "hlsl"
    } else {
        "glsl"
    };

    let from = dir.0.join("kernel").with_extension(ending);
    let to = dir.0.join("kernel.spv");
    let failed = |e| Error::new(format!("{}: {e}", from.display()));
    fs::write(&from, source.code).map_err(failed)?;

    let hlsl: [(&str, &[&str]); 2] = [
        (
            "dxc",
            &[
                "-spirv",
                "-fspv-target-env=vulkan1.3",
                "-T",
                "cs_6_6",
                "-E",
                "main",
                "-HV",
                "2021",
                "-O3",
                "-enable-16bit-types",
                "-Fo",
            ],
        ),
        (
            "glslc",
            &[
                "-x",
                "hlsl",
                "-fshader-stage=compute",
                "-fentry-point=main",
                "--target-env=vulkan1.3",
                "-O",
                "-o",
            ],
        ),
    ];
    let glsl: [(&str, &[&str]); 1] = [(
        "glslc",
        &[
            "-x",
            "glsl",
            "-fshader-stage=compute",
            "--target-env=vulkan1.3",
            "-O",
            "-o",
        ],
    )];

    let tools = if source.lang == Lang::Hlsl {
        &hlsl[..]
    } else {
        &glsl[..]
    };

    for (tool, args) in tools {
        if run(tool, args, &to, &from)? {
            return fs::read(&to).map_err(|e| Error::new(format!("{tool}: {e}")));
        }
    }

    let names: Vec<&str> = tools.iter().map(|t| t.0).collect();

    Err(Error::new(format!(
        "{:?} needs {}, which is not installed",
        source.lang,
        names.join(" or ")
    )))
}

/// Runs a compiler, whose last options are the file to write and that to read. Returns
/// whether it is installed.
fn run(tool: &str, args: &[&str], to: &Path, from: &Path) -> Result<bool> {
    let out = Command::new(tool)
        .args(args)
        .arg(to)
        .arg(from)
        .stdin(Stdio::null())
        .output();

    match out {
        Ok(out) if out.status.success() => Ok(true),
        Ok(out) => Err(message(tool, &out)),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
        Err(e) => Err(Error::new(format!("{tool}: {e}"))),
    }
}

/// Returns what a tool had to say.
fn message(tool: &str, out: &process::Output) -> Error {
    let text = [&out.stderr[..], &out.stdout].concat();
    let text = String::from_utf8_lossy(&text);

    Error::new(format!("{tool}: {}", text.trim()))
}

/// A directory for one compilation, which disappears after it.
struct Dir(PathBuf);

impl Dir {
    fn new() -> Result<Self> {
        static NEXT: AtomicU32 = AtomicU32::new(0);

        let base = env::temp_dir();
        let mut builder = fs::DirBuilder::new();

        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);

        // Creating fails if anything has the name already, even a link of somebody else.
        loop {
            let next = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = base.join(format!("yo-{}-{next}", process::id()));

            match builder.create(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
                Err(e) => return Err(Error::new(format!("{}: {e}", path.display()))),
            }
        }
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        // What stays behind does no harm.
        let _ = fs::remove_dir_all(&self.0);
    }
}
