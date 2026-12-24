//! Compiled kernels.

use std::{
    env,
    ffi::CString,
    fs,
    path::{Path, PathBuf},
    process,
    sync::{Arc, Mutex, PoisonError},
};

use ash::vk;
use yo_device::{Code, Error, Result, Source};
use yo_yl::{Blk, Func, Op, Param, ParamKind};

use crate::{
    emit::{PART_BITS, emit, is_indirect},
    gpu::{Gpu, failed},
    load::load,
    spv,
};

/// Sizes of the workgroups that points of a grid share. A launch takes the one with
/// the fewest groups, so that a narrow grid does not leave most threads idle.
const SIZES: [[u32; 3]; 7] = [
    [64, 1, 1],
    [8, 8, 1],
    [1, 64, 1],
    [4, 4, 4],
    [8, 1, 8],
    [1, 8, 8],
    [1, 1, 64],
];

/// What a pipeline is made for.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
struct Form {
    /// The size of the workgroups, or zeros if the module states it itself.
    size: [u32; 3],

    /// The most workgroups of one dispatch, or zeros if a single one covers the grid.
    most: [u32; 3],
}

/// The largest file that is loaded as a cache.
const CACHE_BYTES: u64 = 256 << 20;

/// What the first bytes of a cache file say. A checksum of the rest follows.
const MAGIC: &[u8; 8] = b"yo-vk-01";

/// Compiled pipelines, which the driver can use again. They are read from a file, and
/// written to it at the end.
pub(crate) struct Cache {
    gpu: Arc<Gpu>,
    pub handle: vk::PipelineCache,

    /// The file, unless there is no place for one.
    path: Option<PathBuf>,

    /// The bytes that the file holds.
    known: usize,
}

impl Cache {
    pub fn new(gpu: Arc<Gpu>) -> Result<Self> {
        let path = cache_dir().map(|d| d.join(format!("vulkan-{}.bin", gpu.cache_id)));
        let data = path.as_deref().and_then(stored).unwrap_or_default();

        let create = |data: &[u8]| {
            let info = vk::PipelineCacheCreateInfo::default().initial_data(data);
            // SAFETY: The structure outlives the call. The driver checks its own header.
            unsafe { gpu.device.create_pipeline_cache(&info, None) }
        };
        let handle = create(&data)
            .or_else(|_| create(&[]))
            .map_err(failed("pipeline cache"))?;

        Ok(Self {
            handle,
            path,
            known: data.len(),
            gpu,
        })
    }

    /// Writes the file. A failure only costs time later, so nobody hears of it.
    fn save(&self) {
        let Some(path) = &self.path else {
            return;
        };
        // SAFETY: The cache belongs to the device.
        let data = unsafe { self.gpu.device.get_pipeline_cache_data(self.handle) };

        let Ok(data) = data else {
            return;
        };

        if data.len() == self.known {
            return;
        }

        // Others may read or write the file now, so it appears as a whole.
        let new = path.with_extension(format!("{}.tmp", process::id()));
        let bytes = [&MAGIC[..], &checksum(&data).to_le_bytes(), &data].concat();
        let saved = (path.parent().map_or(Ok(()), fs::create_dir_all))
            .and_then(|()| fs::write(&new, bytes))
            .and_then(|()| fs::rename(&new, path));

        if saved.is_err() {
            let _ = fs::remove_file(&new);
        }
    }
}

impl Drop for Cache {
    fn drop(&mut self) {
        self.save();
        // SAFETY: No pipeline is being compiled any more.
        unsafe { self.gpu.device.destroy_pipeline_cache(self.handle, None) };
    }
}

fn cache_dir() -> Option<PathBuf> {
    let set = |name: &str| env::var_os(name).map(PathBuf::from);
    let base = set("XDG_CACHE_HOME")
        .filter(|p| p.is_absolute())
        .or_else(|| set("HOME").map(|h| h.join(".cache")))?;

    Some(base.join("yo"))
}

/// Reads a cache file, unless it is damaged.
fn stored(path: &Path) -> Option<Vec<u8>> {
    if fs::metadata(path).ok()?.len() > CACHE_BYTES {
        return None;
    }

    let bytes = fs::read(path).ok()?;
    let rest = bytes.strip_prefix(MAGIC)?;
    let (sum, data) = rest.split_first_chunk::<8>()?;

    (u64::from_le_bytes(*sum) == checksum(data)).then(|| data.to_vec())
}

/// Returns the FNV-1a hash.
fn checksum(bytes: &[u8]) -> u64 {
    (bytes.iter()).fold(0xCBF2_9CE4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01B3)
    })
}

/// The part of a kernel that has to live until its last launch ended.
pub(crate) struct Program {
    gpu: Arc<Gpu>,
    module: vk::ShaderModule,
    entry: CString,
    pub layout: vk::PipelineLayout,

    /// The subgroup size that the code relies on, or 0.
    subgroup: u32,

    pipelines: Mutex<Vec<(Form, vk::Pipeline)>>,
}

impl Program {
    fn new(gpu: Arc<Gpu>, words: &[u32], entry: CString, subgroup: u32) -> Result<Self> {
        let info = vk::ShaderModuleCreateInfo::default().code(words);
        // SAFETY: The structure outlives the call, and the words are a module that only
        // uses features which are on. Whoever wrote one by hand promises the rest.
        let module = unsafe { gpu.device.create_shader_module(&info, None) }
            .map_err(failed("shader module"))?;

        let mut out = Self {
            gpu,
            module,
            entry,
            layout: vk::PipelineLayout::null(),
            subgroup,
            pipelines: Mutex::default(),
        };

        let ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(out.gpu.target.push_bytes)];
        let info = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges);
        // SAFETY: The structure outlives the call.
        out.layout = unsafe { out.gpu.device.create_pipeline_layout(&info, None) }
            .map_err(failed("pipeline layout"))?;

        Ok(out)
    }

    pub fn is_for(&self, gpu: &Arc<Gpu>) -> bool {
        Arc::ptr_eq(&self.gpu, gpu)
    }

    /// Returns the pipeline for a form, and compiles it if it is new.
    fn pipeline(&self, form: Form, cache: &Cache) -> Result<vk::Pipeline> {
        let mut all = (self.pipelines.lock()).unwrap_or_else(PoisonError::into_inner);
        if let Some(&(_, known)) = all.iter().find(|p| p.0 == form) {
            return Ok(known);
        }

        // Modules that somebody wrote by hand may use the same numbers for something else.
        let words = [form.size, form.most].concat();
        let entries = [0, 1, 2, 3, 4, 5].map(|k| vk::SpecializationMapEntry {
            constant_id: k,
            offset: k * 4,
            size: 4,
        });
        let data: Vec<u8> = words.iter().flat_map(|n| n.to_ne_bytes()).collect();
        let constants = vk::SpecializationInfo::default()
            .map_entries(&entries)
            .data(&data);
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(self.module)
            .name(&self.entry);

        if form != Form::default() {
            stage = stage.specialization_info(&constants);
        }

        let mut required = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(self.subgroup);

        if self.subgroup != 0 {
            stage = stage
                .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
                .push_next(&mut required);
        }

        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(self.layout);
        // SAFETY: The structures and handles outlive the call, and the driver guards the
        // cache.
        let made =
            unsafe { (self.gpu.device).create_compute_pipelines(cache.handle, &[info], None) };
        let pipeline = made.map_err(|(_, e)| failed("pipeline")(e))?[0];
        all.push((form, pipeline));

        Ok(pipeline)
    }
}

impl Drop for Program {
    fn drop(&mut self) {
        let device = &self.gpu.device;
        let all = (self.pipelines.get_mut()).unwrap_or_else(PoisonError::into_inner);

        // SAFETY: Batches hold the program until they end, so it is not in use.
        unsafe {
            for (_, pipeline) in all {
                device.destroy_pipeline(*pipeline, None);
            }

            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_shader_module(self.module, None);
        }
    }
}

/// Returns the parameters of a kernel. Each pointer is as aligned as the widest elements
/// that the kernel accesses there, which may be words that hold smaller ones, since devices
/// have no other accesses.
fn aligned(f: &Func) -> Vec<Param> {
    let mut out = f.params.clone();

    f.walk(Blk::ENTRY, &mut |v| {
        let args = f.args(v);

        let elem = match f.inst(v).op {
            Op::Load | Op::LoadMask => f.ty(v).elem(),
            Op::Store | Op::StoreMask | Op::Atomic | Op::Cas => f.ty(args[2]).elem(),
            _ => return,
        };

        if let Some(param) = out.get_mut(args[0].idx())
            && let ParamKind::Ptr { align, .. } = &mut param.kind
        {
            *align = (*align).max(elem.bits() / 8);
        }
    });

    out
}

/// A kernel for a [`Vulkan`](crate::Vulkan) device.
pub struct Kernel {
    pub(crate) program: Arc<Program>,
    pub(crate) name: String,
    pub(crate) params: Vec<Param>,

    /// Whether the arguments come from a buffer.
    pub(crate) indirect: bool,

    /// Whether points of the grid share workgroups.
    packed: bool,

    /// Whether several dispatches can cover the grid.
    splits: bool,

    words: Vec<u32>,
}

impl Kernel {
    pub(crate) fn new(gpu: Arc<Gpu>, f: &Func, cache: &Cache) -> Result<Self> {
        let shader = emit(f, &gpu.target)?;
        let entry = c"main".to_owned();
        let out = Self {
            program: Arc::new(Program::new(gpu, &shader.words, entry, f.subgroup)?),
            name: f.name.clone(),
            params: aligned(f),
            indirect: shader.indirect,
            packed: shader.packed,
            splits: true,
            words: shader.words,
        };
        let size = if out.packed { SIZES[0] } else { [0; 3] };
        let form = Form {
            size,
            ..Form::default()
        };
        out.program.pipeline(form, cache)?;

        Ok(out)
    }

    /// Makes a kernel from code that somebody wrote by hand.
    pub(crate) fn load(gpu: Arc<Gpu>, source: &Source<'_>, cache: &Cache) -> Result<Self> {
        let (words, entry) = load(source, &gpu)?;
        let indirect = is_indirect(source.params.len(), &gpu.target);
        let out = Self {
            program: Arc::new(Program::new(gpu, &words, entry, source.subgroup)?),
            name: source.name.into(),
            params: source.params.to_vec(),
            indirect,
            packed: false,
            splits: false,
            words,
        };
        out.program.pipeline(Form::default(), cache)?;

        Ok(out)
    }

    /// Returns the module of SPIR-V, for the tools that read it.
    pub fn words(&self) -> &[u32] {
        &self.words
    }

    /// Returns the pipeline for a grid, and how many workgroups cover it. A dispatch has
    /// up to `most` of them.
    pub(crate) fn fit(
        &self,
        grid: [u32; 3],
        most: [u32; 3],
        cache: &Cache,
    ) -> Result<(vk::Pipeline, [u32; 3])> {
        let groups = |size: [u32; 3]| [0, 1, 2].map(|k| grid[k].div_ceil(size[k].max(1)));
        let count = |size| -> u128 { groups(size).iter().map(|&n| u128::from(n)).product() };

        let size = if self.packed {
            (SIZES.into_iter())
                .min_by_key(|&size| count(size))
                .expect("there are sizes")
        } else {
            [0; 3]
        };

        let groups = groups(size);
        let mut form = Form { size, most: [0; 3] };

        if (0..3).any(|k| groups[k] > most[k]) {
            if !self.splits {
                return Err(self.too_large(grid));
            }

            form.most = most;
        }

        // The launch has so many bits to count dispatches.
        if (0..3).any(|k| groups[k].div_ceil(most[k]) > 1 << PART_BITS[k]) {
            return Err(self.too_large(grid));
        }

        Ok((self.program.pipeline(form, cache)?, groups))
    }

    fn too_large(&self, grid: [u32; 3]) -> Error {
        Error::new(format!(
            "{}: the grid {grid:?} is larger than the device permits",
            self.name
        ))
    }
}

impl Code for Kernel {
    /// Lists the instructions of SPIR-V. Its operands are plain numbers; other tools
    /// show more of [`words`](Kernel::words).
    fn text(&self) -> String {
        spv::list(&self.words)
    }

    fn bytes(&self) -> usize {
        size_of_val(&self.words[..])
    }
}
