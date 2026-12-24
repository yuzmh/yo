//! Devices of Vulkan: which exist, what they support, and what is turned on.
//!
//! A [`Gpu`] owns the handles. Everything that belongs to a device keeps it alive.

use std::{ffi::CStr, sync::Arc};

use ash::{Device, Entry, Instance, ext, vk};
use yo_device::{Caps, Error, Kind, Result};

use crate::emit::{FloatControls, Target};

/// The extension for products and sums that round once.
const FMA: &CStr = c"VK_KHR_shader_fma";

/// Changes whenever the same kernel gives other code, or the layout of arguments
/// changes.
const REVISION: u32 = 2;

/// The most bytes of push constants that a kernel uses.
const PUSH_BYTES: u32 = 256;

/// `VkPhysicalDeviceShaderFmaFeaturesKHR`, which `ash` does not know yet.
#[repr(C)]
struct FmaFeatures {
    s_type: vk::StructureType,
    p_next: *mut std::ffi::c_void,
    float16: vk::Bool32,
    float32: vk::Bool32,
    float64: vk::Bool32,
}

// SAFETY: The structure starts with its type and the next pointer, and Vulkan accepts
// it in both places.
unsafe impl vk::TaggedStructure for FmaFeatures {
    const STRUCTURE_TYPE: vk::StructureType = vk::StructureType::from_raw(1_000_579_000);
}

// SAFETY: As above.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for FmaFeatures {}

// SAFETY: As above.
unsafe impl vk::ExtendsDeviceCreateInfo for FmaFeatures {}

impl Default for FmaFeatures {
    fn default() -> Self {
        Self {
            s_type: <Self as vk::TaggedStructure>::STRUCTURE_TYPE,
            p_next: std::ptr::null_mut(),
            float16: 0,
            float32: 0,
            float64: 0,
        }
    }
}

/// The library, and the connection to it.
struct Host {
    instance: Instance,

    /// Unloads the library, so it goes last.
    _entry: Entry,
}

impl Drop for Host {
    fn drop(&mut self) {
        // SAFETY: Devices hold the host, so none is left.
        unsafe { self.instance.destroy_instance(None) };
    }
}

/// An open device with one queue.
pub(crate) struct Gpu {
    pub device: Device,
    pub queue: vk::Queue,
    pub family: u32,
    pub target: Target,
    pub limits: vk::PhysicalDeviceLimits,
    pub memory: vk::PhysicalDeviceMemoryProperties,
    pub max_allocation: u64,

    /// The capabilities of SPIR-V that modules may name, by number.
    pub capabilities: Vec<u32>,

    /// Nanoseconds for each tick of its clock, or 0 if the queue has none.
    pub tick: f32,

    /// The digits that name the device and driver in the name of the cache.
    pub cache_id: String,
    _host: Host,
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: Whatever belongs to the device holds it, so nothing is left.
        unsafe { self.device.destroy_device(None) };
    }
}

/// Turns an error of Vulkan into one with a name for people.
pub(crate) fn failed(what: &str) -> impl Fn(vk::Result) -> Error {
    move |e| Error::new(format!("vulkan: {what}: {e}"))
}

/// Returns the names of all usable devices, the fastest kind first.
pub(crate) fn names() -> Result<Vec<String>> {
    let host = connect()?;

    Ok(find(&host)?.iter().map(|f| f.name()).collect())
}

fn connect() -> Result<Host> {
    // SAFETY: The library is the loader of Vulkan, whose start has no conditions.
    let entry = unsafe { Entry::load() }.map_err(|e| Error::new(format!("vulkan: {e}")))?;

    let app = vk::ApplicationInfo::default()
        .engine_name(c"yo")
        .api_version(vk::API_VERSION_1_3);
    let info = vk::InstanceCreateInfo::default().application_info(&app);
    // SAFETY: The structures outlive the call.
    let instance = unsafe { entry.create_instance(&info, None) }.map_err(failed("instance"))?;

    Ok(Host {
        instance,
        _entry: entry,
    })
}

/// A device that is not open yet.
struct Found {
    physical: vk::PhysicalDevice,
    properties: vk::PhysicalDeviceProperties,
    family: u32,
}

impl Found {
    fn name(&self) -> String {
        let name = self.properties.device_name_as_c_str().unwrap_or_default();

        name.to_string_lossy().into_owned()
    }
}

/// Returns the devices that have what every kernel needs.
fn find(host: &Host) -> Result<Vec<Found>> {
    let instance = &host.instance;
    // SAFETY: The instance is valid.
    let all = unsafe { instance.enumerate_physical_devices() }.map_err(failed("devices"))?;

    let mut out: Vec<Found> = (all.into_iter())
        .filter_map(|physical| {
            // SAFETY: The device comes from the instance.
            let properties = unsafe { instance.get_physical_device_properties(physical) };

            if properties.api_version < vk::API_VERSION_1_3 {
                return None;
            }

            let family = compute_family(instance, physical)?;
            let features = Features::of(instance, physical);

            features.is_enough().then_some(Found {
                physical,
                properties,
                family,
            })
        })
        .collect();

    out.sort_by_key(|f| match f.properties.device_type {
        vk::PhysicalDeviceType::DISCRETE_GPU => 0,
        vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
        vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
        _ => 3,
    });

    Ok(out)
}

/// Returns the queue family for kernels. One without graphics leaves the desktop
/// alone.
fn compute_family(instance: &Instance, physical: vk::PhysicalDevice) -> Option<u32> {
    // SAFETY: The device comes from the instance.
    let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
    let has = |k: &usize, flag| families[*k].queue_flags.contains(flag);

    (0..families.len())
        .filter(|k| has(k, vk::QueueFlags::COMPUTE))
        .min_by_key(|k| has(k, vk::QueueFlags::GRAPHICS))
        .map(|k| k as u32)
}

/// The features that matter here.
#[derive(Default)]
struct Features {
    base: vk::PhysicalDeviceFeatures,
    v11: vk::PhysicalDeviceVulkan11Features<'static>,
    v12: vk::PhysicalDeviceVulkan12Features<'static>,
    v13: vk::PhysicalDeviceVulkan13Features<'static>,
    atomic: vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT<'static>,
    fma: FmaFeatures,
}

impl Features {
    /// Returns what a device supports, without what Yo does not use.
    fn of(instance: &Instance, physical: vk::PhysicalDevice) -> Self {
        // SAFETY: The device comes from the instance.
        let extensions = unsafe { instance.enumerate_device_extension_properties(physical) };
        let extensions = extensions.unwrap_or_default();
        let has =
            |name: &CStr| (extensions.iter()).any(|e| e.extension_name_as_c_str() == Ok(name));

        let mut got = Self::default();
        let mut query = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut got.v11)
            .push_next(&mut got.v12)
            .push_next(&mut got.v13);

        if has(ext::shader_atomic_float::NAME) {
            query = query.push_next(&mut got.atomic);
        }

        if has(FMA) {
            query = query.push_next(&mut got.fma);
        }
        // SAFETY: The chain consists of structures that live until the end of the call.
        unsafe { instance.get_physical_device_features2(physical, &mut query) };
        let base = query.features;

        Self {
            base: vk::PhysicalDeviceFeatures {
                shader_int16: base.shader_int16,
                shader_int64: base.shader_int64,
                shader_float64: base.shader_float64,
                ..Default::default()
            },
            v11: vk::PhysicalDeviceVulkan11Features {
                storage_buffer16_bit_access: got.v11.storage_buffer16_bit_access,
                ..Default::default()
            },
            v12: vk::PhysicalDeviceVulkan12Features {
                buffer_device_address: got.v12.buffer_device_address,
                timeline_semaphore: got.v12.timeline_semaphore,
                vulkan_memory_model: got.v12.vulkan_memory_model,
                storage_buffer8_bit_access: got.v12.storage_buffer8_bit_access,
                shader_int8: got.v12.shader_int8,
                shader_float16: got.v12.shader_float16,
                shader_buffer_int64_atomics: got.v12.shader_buffer_int64_atomics,
                shader_shared_int64_atomics: got.v12.shader_shared_int64_atomics,
                shader_subgroup_extended_types: got.v12.shader_subgroup_extended_types,
                vulkan_memory_model_device_scope: got.v12.vulkan_memory_model_device_scope,
                scalar_block_layout: got.v12.scalar_block_layout,
                ..Default::default()
            },
            v13: vk::PhysicalDeviceVulkan13Features {
                synchronization2: got.v13.synchronization2,
                maintenance4: got.v13.maintenance4,
                subgroup_size_control: got.v13.subgroup_size_control,
                compute_full_subgroups: got.v13.compute_full_subgroups,
                shader_integer_dot_product: got.v13.shader_integer_dot_product,
                ..Default::default()
            },
            atomic: vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT {
                shader_buffer_float32_atomics: got.atomic.shader_buffer_float32_atomics,
                shader_buffer_float32_atomic_add: got.atomic.shader_buffer_float32_atomic_add,
                shader_shared_float32_atomics: got.atomic.shader_shared_float32_atomics,
                shader_shared_float32_atomic_add: got.atomic.shader_shared_float32_atomic_add,
                ..Default::default()
            },
            fma: FmaFeatures {
                p_next: std::ptr::null_mut(),
                ..got.fma
            },
        }
    }

    /// Returns whether kernels can run at all.
    fn is_enough(&self) -> bool {
        self.v12.buffer_device_address != 0
            && self.v12.timeline_semaphore != 0
            && self.v12.vulkan_memory_model != 0
            && self.v13.synchronization2 != 0
            && self.v13.maintenance4 != 0
            && self.v13.shader_integer_dot_product != 0
    }

    fn has_atomic_f32(&self) -> bool {
        self.atomic.shader_buffer_float32_atomic_add != 0
    }

    /// Returns whether the instruction exists for every type that is supported.
    fn has_fma(&self) -> bool {
        self.fma.float32 != 0
            && self.fma.float16 >= self.v12.shader_float16
            && self.fma.float64 >= self.base.shader_float64
    }
}

impl Features {
    /// Returns the capabilities of SPIR-V that these features and the properties of
    /// subgroups permit.
    fn capabilities(&self, properties: &Properties) -> Vec<u32> {
        use vk::SubgroupFeatureFlags as Group;

        let (v11, v12) = (&properties.v11, &properties.v12);
        let groups = v11.subgroup_supported_operations;
        let has = |flag| groups.contains(flag);
        let any = |flags: [vk::Bool32; 3]| flags.iter().any(|&f| f != 0);

        let known = [
            // Matrix and Shader.
            (0, true),
            (1, true),
            (9, self.v12.shader_float16 != 0),
            (10, self.base.shader_float64 != 0),
            (11, self.base.shader_int64 != 0),
            (12, self.v12.shader_buffer_int64_atomics != 0),
            (22, self.base.shader_int16 != 0),
            (39, self.v12.shader_int8 != 0),
            // Subgroups, from basic operations to quads.
            (61, has(Group::BASIC)),
            (62, has(Group::VOTE)),
            (63, has(Group::ARITHMETIC)),
            (64, has(Group::BALLOT)),
            (65, has(Group::SHUFFLE)),
            (66, has(Group::SHUFFLE_RELATIVE)),
            (67, has(Group::CLUSTERED)),
            (68, has(Group::QUAD)),
            // Small numbers in buffers.
            (4433, self.v11.storage_buffer16_bit_access != 0),
            (4448, self.v12.storage_buffer8_bit_access != 0),
            // How floating-point numbers behave.
            (
                4464,
                any([
                    v12.shader_denorm_preserve_float16,
                    v12.shader_denorm_preserve_float32,
                    v12.shader_denorm_preserve_float64,
                ]),
            ),
            (
                4465,
                any([
                    v12.shader_denorm_flush_to_zero_float16,
                    v12.shader_denorm_flush_to_zero_float32,
                    v12.shader_denorm_flush_to_zero_float64,
                ]),
            ),
            (
                4466,
                any([
                    v12.shader_signed_zero_inf_nan_preserve_float16,
                    v12.shader_signed_zero_inf_nan_preserve_float32,
                    v12.shader_signed_zero_inf_nan_preserve_float64,
                ]),
            ),
            (
                4467,
                any([
                    v12.shader_rounding_mode_rte_float16,
                    v12.shader_rounding_mode_rte_float32,
                    v12.shader_rounding_mode_rte_float64,
                ]),
            ),
            // The memory model, and addresses.
            (5345, true),
            (5346, self.v12.vulkan_memory_model_device_scope != 0),
            (5347, true),
            // Dot products of integers: all inputs, bytes, packed bytes, and the rest.
            (6016, self.v13.shader_integer_dot_product != 0),
            (6017, self.v13.shader_integer_dot_product != 0),
            (6018, self.v13.shader_integer_dot_product != 0),
            (6019, self.v13.shader_integer_dot_product != 0),
            (6030, self.has_fma()),
            (
                6033,
                self.has_atomic_f32() || self.atomic.shader_shared_float32_atomic_add != 0,
            ),
        ];

        known.into_iter().filter(|k| k.1).map(|k| k.0).collect()
    }
}

impl Gpu {
    /// Opens the device with an index in [`names`].
    pub fn open(index: usize) -> Result<Arc<Self>> {
        let host = connect()?;
        let mut found = find(&host)?;

        if index >= found.len() {
            return Err(Error::new(format!("vulkan: no device {index}")));
        }

        let found = found.swap_remove(index);
        let mut features = Features::of(&host.instance, found.physical);

        let mut properties = Properties::default();
        let limits = found.properties.limits;
        let target = properties.target(&host.instance, &found, &features);

        let priority = [1.0];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(found.family)
            .queue_priorities(&priority)];
        let mut extensions = Vec::new();
        let atomic = features.atomic.shader_buffer_float32_atomics != 0;
        let fma = features.has_fma();
        let capabilities = features.capabilities(&properties);
        let mut info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_features(&features.base)
            .push_next(&mut features.v11)
            .push_next(&mut features.v12)
            .push_next(&mut features.v13);

        if atomic {
            extensions.push(ext::shader_atomic_float::NAME.as_ptr());
            info = info.push_next(&mut features.atomic);
        }

        if fma {
            extensions.push(FMA.as_ptr());
            info = info.push_next(&mut features.fma);
        }

        let info = info.enabled_extension_names(&extensions);

        let instance = &host.instance;
        // SAFETY: All structures outlive the call, and only what the device supports is
        // turned on.
        let device = unsafe { instance.create_device(found.physical, &info, None) }
            .map_err(failed("device"))?;
        // SAFETY: The device has one queue of this family.
        let queue = unsafe { device.get_device_queue(found.family, 0) };
        // SAFETY: The device comes from the instance.
        let memory = unsafe { instance.get_physical_device_memory_properties(found.physical) };

        // SAFETY: As above.
        let families =
            unsafe { instance.get_physical_device_queue_family_properties(found.physical) };
        let has_clock = families[found.family as usize].timestamp_valid_bits == 64;

        Ok(Arc::new(Self {
            device,
            queue,
            family: found.family,
            target,
            limits,
            memory,
            max_allocation: properties.v11.max_memory_allocation_size,
            capabilities,
            tick: if has_clock {
                limits.timestamp_period
            } else {
                0.0
            },
            cache_id: hex(&found.properties.pipeline_cache_uuid),
            _host: host,
        }))
    }
}

/// The properties that matter here.
#[derive(Default)]
struct Properties {
    v11: vk::PhysicalDeviceVulkan11Properties<'static>,
    v12: vk::PhysicalDeviceVulkan12Properties<'static>,
    v13: vk::PhysicalDeviceVulkan13Properties<'static>,
}

impl Properties {
    /// Reads the properties, and returns what kernels may use.
    fn target(&mut self, instance: &Instance, found: &Found, on: &Features) -> Target {
        let mut query = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut self.v11)
            .push_next(&mut self.v12)
            .push_next(&mut self.v13);
        // SAFETY: The chain consists of structures that live until the end of the call.
        unsafe { instance.get_physical_device_properties2(found.physical, &mut query) };

        let limits = &found.properties.limits;
        let v12 = &self.v12;
        let all = |flags: [vk::Bool32; 3]| flags.map(|f| f != 0);
        let controls = FloatControls {
            denorm: all([
                v12.shader_denorm_preserve_float16,
                v12.shader_denorm_preserve_float32,
                v12.shader_denorm_preserve_float64,
            ]),
            special: all([
                v12.shader_signed_zero_inf_nan_preserve_float16,
                v12.shader_signed_zero_inf_nan_preserve_float32,
                v12.shader_signed_zero_inf_nan_preserve_float64,
            ]),
            nearest: all([
                v12.shader_rounding_mode_rte_float16,
                v12.shader_rounding_mode_rte_float32,
                v12.shader_rounding_mode_rte_float64,
            ]),
        };

        let id = hex(&found.properties.pipeline_cache_uuid);
        let version = found.properties.driver_version;
        let caps = Caps {
            name: found.name(),
            kind: Kind::Gpu,
            vector_bits: 32,
            max_threads: (limits.max_compute_work_group_invocations)
                .min(limits.max_compute_work_group_size[0]),
            subgroups: self.subgroups(on),
            shared_bytes: limits.max_compute_shared_memory_size,
            f16: on.v12.shader_float16 != 0 && on.v11.storage_buffer16_bit_access != 0,
            f64: on.base.shader_float64 != 0,
            small_ints: on.base.shader_int16 != 0
                && on.v12.shader_int8 != 0
                && on.v11.storage_buffer16_bit_access != 0
                && on.v12.storage_buffer8_bit_access != 0,
            i64: on.base.shader_int64 != 0,
            atomic_f32: on.has_atomic_f32(),
            native_math: true,
            tag: format!("vulkan-{REVISION}-{id}-{version:x}"),
        };

        let short = caps.i64 && self.v11.max_memory_allocation_size <= 1 << 32;

        Target {
            caps,
            fma: on.has_fma(),
            atomic_i64: on.v12.shader_buffer_int64_atomics != 0
                && on.v12.shader_shared_int64_atomics != 0,
            controls,
            push_bytes: limits.max_push_constants_size.min(PUSH_BYTES),
            short,
        }
    }

    /// Returns the subgroup sizes that a kernel can ask for, and be sure that every
    /// subgroup is full.
    fn subgroups(&self, on: &Features) -> (u32, u32) {
        let compute = vk::ShaderStageFlags::COMPUTE;
        let sums = vk::SubgroupFeatureFlags::BASIC | vk::SubgroupFeatureFlags::ARITHMETIC;
        let usable = on.v13.subgroup_size_control != 0
            && on.v13.compute_full_subgroups != 0
            && on.v12.shader_subgroup_extended_types != 0
            && self.v13.required_subgroup_size_stages.contains(compute)
            && self.v11.subgroup_supported_stages.contains(compute)
            && self.v11.subgroup_supported_operations.contains(sums);

        if usable {
            (self.v13.min_subgroup_size, self.v13.max_subgroup_size)
        } else {
            (1, 1)
        }
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
