//! Compiled kernels.

use std::{
    env, fs,
    path::{Path, PathBuf},
    process,
    sync::{Arc, Mutex, PoisonError},
};

use ash::vk;
use yo_device::{Code, Result};
use yo_yl::{Func, Param};

use crate::{
    emit::{Shader, emit},
    gpu::{Gpu, failed},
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
        let data = path.as_deref().and_then(load).unwrap_or_default();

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
fn load(path: &Path) -> Option<Vec<u8>> {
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
    pub layout: vk::PipelineLayout,

    /// The subgroup size that the code relies on, or 0.
    subgroup: u32,

    /// Pipelines by the size of the workgroups.
    pipelines: Mutex<Vec<([u32; 3], vk::Pipeline)>>,
}

impl Program {
    fn new(gpu: Arc<Gpu>, shader: &Shader, subgroup: u32) -> Result<Self> {
        let info = vk::ShaderModuleCreateInfo::default().code(&shader.words);
        // SAFETY: The structure outlives the call, and the words are a module that only
        // uses features which are on.
        let module = unsafe { gpu.device.create_shader_module(&info, None) }
            .map_err(failed("shader module"))?;

        let mut out = Self {
            gpu,
            module,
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

    /// Returns the pipeline for a size of workgroups, and compiles it if it is new.
    fn pipeline(&self, size: [u32; 3], cache: &Cache) -> Result<vk::Pipeline> {
        let mut all = (self.pipelines.lock()).unwrap_or_else(PoisonError::into_inner);
        if let Some(&(_, known)) = all.iter().find(|p| p.0 == size) {
            return Ok(known);
        }

        let entries = [0, 1, 2].map(|k| vk::SpecializationMapEntry {
            constant_id: k,
            offset: k * 4,
            size: 4,
        });
        let data: Vec<u8> = size.iter().flat_map(|n| n.to_ne_bytes()).collect();
        let constants = vk::SpecializationInfo::default()
            .map_entries(&entries)
            .data(&data);
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(self.module)
            .name(c"main")
            .specialization_info(&constants);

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
        all.push((size, pipeline));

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

/// A kernel for a [`Vulkan`](crate::Vulkan) device.
pub struct Kernel {
    pub(crate) program: Arc<Program>,
    pub(crate) name: String,
    pub(crate) params: Vec<Param>,

    /// Whether the arguments come from a buffer.
    pub(crate) indirect: bool,

    /// Whether points of the grid share workgroups.
    packed: bool,
    words: Vec<u32>,
}

impl Kernel {
    pub(crate) fn new(gpu: Arc<Gpu>, f: &Func, cache: &Cache) -> Result<Self> {
        let shader = emit(f, &gpu.target)?;
        let out = Self {
            program: Arc::new(Program::new(gpu, &shader, f.subgroup)?),
            name: f.name.clone(),
            params: f.params.clone(),
            indirect: shader.indirect,
            packed: shader.packed,
            words: shader.words,
        };
        out.program.pipeline(SIZES[0], cache)?;

        Ok(out)
    }

    /// Returns the module of SPIR-V, for the tools that read it.
    pub fn words(&self) -> &[u32] {
        &self.words
    }

    /// Returns the pipeline for a grid, and how many workgroups cover it.
    pub(crate) fn fit(&self, grid: [u32; 3], cache: &Cache) -> Result<(vk::Pipeline, [u32; 3])> {
        if !self.packed {
            return Ok((self.program.pipeline(SIZES[0], cache)?, grid));
        }

        let groups = |size: [u32; 3]| [0, 1, 2].map(|k| grid[k].div_ceil(size[k]));
        let count =
            |size: &[u32; 3]| -> u128 { groups(*size).iter().map(|&n| u128::from(n)).product() };
        let size = SIZES
            .into_iter()
            .min_by_key(count)
            .expect("there are sizes");

        Ok((self.program.pipeline(size, cache)?, groups(size)))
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
