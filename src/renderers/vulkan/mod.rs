mod canvas;
mod command;
mod concurrency;
mod debug;
mod descriptor_pool;
mod device;
mod error;
mod frame;
mod pipeline;
mod queue;
mod rendering;
mod resources;
mod settings;
mod submission;
mod swapchain;
mod sync;
mod thread;
mod version;

use std::{
    any::Any,
    cell::{Cell, UnsafeCell},
    collections::{BTreeSet, HashMap, HashSet},
    ffi::CString,
    mem::DropGuard,
    sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use ash::vk::{
    ApplicationInfo, BufferCreateInfo, BufferUsageFlags, ComputePipelineCreateInfo,
    DescriptorSetLayoutBinding, DescriptorSetLayoutCreateInfo, DeviceCreateInfo,
    DeviceQueueCreateInfo, InstanceCreateInfo, MemoryHeapFlags, PhysicalDeviceFeatures2,
    PhysicalDeviceType, PipelineBindPoint, PipelineCache, PipelineLayoutCreateInfo,
    PipelineShaderStageCreateInfo, QueueFlags, ShaderModuleCreateInfo, StructureType, SubmitInfo,
    SurfaceKHR, SwapchainKHR,
};
use vk_mem::Alloc;

use crate::{
    Error, GraphicsDeviceId, GraphicsDeviceVendor, HEPHGL_VERSION, Result, Version,
    graphics_device::{GraphicsDevice, GraphicsDeviceFeature, GraphicsDeviceType},
    renderers::{
        BufferUsage, DISPLAY_TEXTURE_FORMAT, FeatureRequest, GraphicsCommandArgs,
        InitializeOptions, Renderer, RendererCanvas, RendererComputePipeline,
        RendererGraphicsPipeline, RendererPipeline, RendererResource, RendererSemaphore,
        RendererWorker, ResourceBinding, Settings,
        canvas::CanvasOptions,
        debug::Debugger,
        downcast_mut, downcast_ref,
        id::RendererId,
        pipeline::GraphicsPipelineOptions,
        resources::{
            RendererBuffer, RendererSampler, RendererTexture, SamplerOptions, TextureOptions,
        },
        settings::{HdrMode, Msaa},
        thread_context::{
            ThreadContextIndex, ThreadContextMask, is_thread_context_active,
            main_thread_context_index,
        },
        version::DriverVersion,
        vulkan::{
            canvas::{VulkanCanvas, VulkanColorCanvas, VulkanDepthCanvas, vulkan_canvas_mut},
            concurrency::VulkanWorker,
            device::{DeviceContext, VulkanGraphicsDeviceId},
            frame::{ComputeFrame, FrameState, GraphicsFrame, TransferFrame, VulkanFrame},
            pipeline::{VulkanComputePipeline, VulkanGraphicsPipeline},
            queue::QueueContext,
            rendering::VulkanRendering,
            resources::{DescriptorSetCache, VulkanBuffer, VulkanSampler, VulkanTexture},
            submission::{QueueType, Submission, create_submissions},
            swapchain::SwapchainContext,
            sync::VulkanSemaphore,
            thread::{
                CommandBatch, GraphicsThreadContext, TransferThreadContext, VulkanThreadContext,
            },
            version::VulkanApiVersion,
        },
    },
    shader::Shader,
};

/// Gets the name of the function that's currently calling this macro.
macro_rules! function {
    () => {{
        fn f() {}
        fn type_name_of<T>(_: T) -> &'static str {
            std::any::type_name::<T>()
        }
        let name = type_name_of(f);
        let full_path = &name[..name.len() - 3];
        match full_path.rsplit_once("::") {
            Some((_, short_name)) => short_name,
            None => full_path,
        }
    }};
}

const MIN_API_VERSION: Version = Version::new(1, 1, 0);

thread_local! {
    /// Index of the current thread context.
    static THREAD_CONTEXT_INDEX: ThreadContextIndex = const { ThreadContextIndex::new() };
}

/// The Vulkan implementation of the `Renderer` trait.
pub struct VulkanRenderer {
    settings: Settings,

    entry: Option<ash::Entry>,
    instance: Option<ash::Instance>,
    latest_api_version: Cell<Option<Version>>,
    api_version: Version,

    window_surface: Option<SurfaceKHR>,
    window_surface_loader: Option<ash::khr::surface::Instance>,
    swapchain_colorspace_enabled: bool,

    device_context: Option<DeviceContext>,

    debugger: Option<Box<Debugger>>,
    debug_enabled: bool,
    debug_utils_loader: Option<ash::ext::debug_utils::Instance>,
    debug_messenger: Cell<Option<ash::vk::DebugUtilsMessengerEXT>>,

    id: RendererId,
    main_thread_id: std::thread::ThreadId,
}

impl Renderer for VulkanRenderer {
    fn new() -> Result<Self> {
        Self::acquire_instance()?;
        Ok(Self {
            settings: Settings::default(),

            entry: None,
            instance: None,
            latest_api_version: Cell::new(None),
            api_version: MIN_API_VERSION,

            window_surface: None,
            window_surface_loader: None,
            swapchain_colorspace_enabled: false,

            device_context: None,

            debugger: None,
            debug_enabled: false,
            debug_utils_loader: None,
            debug_messenger: Cell::new(None),

            id: RendererId::new(),
            main_thread_id: std::thread::current().id(),
        })
    }

    fn min_api_version(&self) -> Version {
        MIN_API_VERSION
    }

    fn latest_api_version(&self) -> Result<Version> {
        if let Some(latest_api_version) = self.latest_api_version.get() {
            // Use the cached version.
            return Ok(latest_api_version);
        }

        let enumerate_instance_version = |entry: &ash::Entry| -> Result<Version> {
            Ok(match unsafe { entry.try_enumerate_instance_version()? } {
                Some(v) => Version::from(VulkanApiVersion(v)).max(MIN_API_VERSION),
                None => MIN_API_VERSION,
            })
        };

        // Cache the latest api version.
        let latest_api_version = if let Some(entry) = &self.entry {
            enumerate_instance_version(entry)?
        } else {
            unsafe { enumerate_instance_version(&ash::Entry::load()?)? }
        };
        self.latest_api_version.set(Some(latest_api_version));
        Ok(latest_api_version)
    }

    fn is_hdr_mode_supported(&self, hdr_mode: HdrMode) -> Result<bool> {
        Ok(self.select_surface_format(hdr_mode)?.is_some())
    }

    fn debugger(&self) -> Option<&Debugger> {
        self.debugger.as_deref()
    }

    fn attach_debugger(
        &mut self,
        debugger: Debugger,
    ) -> std::result::Result<(), (Error, Debugger)> {
        if let Err(error) = self.main_thread_only(function!()) {
            return Err((error, debugger));
        }
        if !self.debug_enabled {
            return Err((Error::invalid_operation("Debugging is disabled."), debugger));
        }
        if self.debugger.is_some() {
            return Err((
                Error::invalid_operation("A debugger is already attached to the renderer."),
                debugger,
            ));
        }
        // The device may not be set yet. If that's the case, we will set the writer in
        // `set_device`.
        let _ = self.set_debug_writer(&debugger);
        self.debugger = Some(Box::new(debugger));
        if let Err(error) = self.create_debug_messenger() {
            let debugger = self.debugger.take().unwrap();
            return Err((error, debugger.as_ref().clone()));
        }
        Ok(())
    }

    fn detach_debugger(&mut self) -> Result<Debugger> {
        self.main_thread_only(function!())?;
        self.destroy_debug_messenger();
        self.debugger
            .take()
            .map(|debugger| {
                let _ = debugger.set_writer(None);
                debugger.clear_all_labels();
                *debugger
            })
            .ok_or(Error::invalid_operation("No attached debugger found."))
    }

    fn get_settings(&self) -> &Settings {
        &self.settings
    }

    fn set_settings(&mut self, settings: Settings) -> Result<()> {
        self.main_thread_only(function!())?;
        if settings.max_fps == Some(0) {
            return Err(Error::invalid_argument("`max_fps` must be greater than 0."));
        }

        if self.device_context.is_some() {
            self.destroy_frame_sync()?;
            self.destroy_rendering()?;
            self.destroy_swapchain()?;
            self.uninitialize_thread()?;

            self.settings = settings;

            let device_context = self.device_context.as_mut().unwrap();

            device_context
                .graphics_queue_context
                .frames
                .resize_with(self.settings.frames_in_flight, GraphicsFrame::default);
            device_context
                .transfer_queue_context
                .frames
                .resize_with(self.settings.frames_in_flight, TransferFrame::default);
            if let Some(compute_queue_context) = &mut device_context.compute_queue_context {
                compute_queue_context
                    .frames
                    .resize_with(self.settings.frames_in_flight, ComputeFrame::default);
            }

            device_context.current_frame_index.set(0);
            device_context.next_frame_deadline.set(None);

            self.initialize_thread()?;
            self.create_swapchain()?;
            self.create_rendering()?;
            self.create_frame_sync()?;
        } else {
            self.settings = settings;
        }

        Ok(())
    }

    fn initialize(&mut self, options: &InitializeOptions) -> Result<()> {
        self.main_thread_only(function!())?;
        if self.entry.is_some() || self.instance.is_some() {
            return Err(Error::invalid_operation(
                "The renderer is already initialized.",
            ));
        }

        // Create instance.

        let entry = unsafe { ash::Entry::load()? };
        let requested_api_version = match options.api_version {
            Some(v) => v,
            None => self.latest_api_version()?,
        };
        if !self.is_api_version_supported(requested_api_version)? {
            return Err(Error::InvalidArgument(format!(
                "Requested Vulkan API version is not supported (requested: `{}`, min: `{}`, max: `{}`).",
                requested_api_version,
                MIN_API_VERSION,
                self.latest_api_version()?
            )));
        }

        let engine_name = c"HephGL";
        let c_app_name = CString::new(options.app_name)?;
        self.api_version = requested_api_version;
        let app_info = ApplicationInfo {
            s_type: StructureType::APPLICATION_INFO,
            p_engine_name: engine_name.as_ptr(),
            engine_version: VulkanApiVersion::from(HEPHGL_VERSION).0,
            p_application_name: c_app_name.as_ptr(),
            api_version: VulkanApiVersion::from(self.api_version).0,
            ..Default::default()
        };

        let extension_properties = unsafe { entry.enumerate_instance_extension_properties(None)? };
        let supports_portability_enumeration = extension_properties.iter().any(|ext| {
            let name = unsafe { std::ffi::CStr::from_ptr(ext.extension_name.as_ptr()) };
            name == ash::vk::KHR_PORTABILITY_ENUMERATION_NAME
        });
        let create_flags = match supports_portability_enumeration {
            true => ash::vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR,
            false => ash::vk::InstanceCreateFlags::empty(),
        };

        let mut required_extension_names =
            ash_window::enumerate_required_extensions(options.display_handle)?.to_vec();
        if supports_portability_enumeration {
            required_extension_names.push(ash::vk::KHR_PORTABILITY_ENUMERATION_NAME.as_ptr());
        }

        let supports_swapchain_colorspace = extension_properties.iter().any(|ext| {
            let name = unsafe { std::ffi::CStr::from_ptr(ext.extension_name.as_ptr()) };
            name == ash::ext::swapchain_colorspace::NAME
        });
        if supports_swapchain_colorspace {
            required_extension_names.push(ash::ext::swapchain_colorspace::NAME.as_ptr());
        }

        if options.debug {
            if !extension_properties.iter().any(|ext| {
                let name = unsafe { std::ffi::CStr::from_ptr(ext.extension_name.as_ptr()) };
                name == ash::ext::debug_utils::NAME
            }) {
                return Err(Error::fail("The Vulkan driver does not support debugging."));
            }
            required_extension_names.push(ash::ext::debug_utils::NAME.as_ptr());
        }

        let mut enabled_layer_names = Vec::new();
        if options.debug {
            let available_layers: Vec<_> = unsafe {
                entry
                    .enumerate_instance_layer_properties()
                    .unwrap_or_default()
                    .into_iter()
                    .map(|properties| {
                        std::ffi::CStr::from_ptr(properties.layer_name.as_ptr()).to_owned()
                    })
                    .collect()
            };
            let validation_layer_name = c"VK_LAYER_KHRONOS_validation";
            if available_layers
                .iter()
                .any(|name| name == validation_layer_name)
            {
                enabled_layer_names.push(validation_layer_name.as_ptr());
            }
        }

        let instance_create_info = InstanceCreateInfo {
            s_type: StructureType::INSTANCE_CREATE_INFO,
            p_application_info: &app_info,
            flags: create_flags,
            enabled_extension_count: required_extension_names.len() as u32,
            pp_enabled_extension_names: required_extension_names.as_ptr(),
            enabled_layer_count: enabled_layer_names.len() as u32,
            pp_enabled_layer_names: enabled_layer_names.as_ptr(),
            ..Default::default()
        };
        let instance = DropGuard::new(
            unsafe { entry.create_instance(&instance_create_info, None)? },
            |instance| unsafe {
                instance.destroy_instance(None);
            },
        );

        let window_surface_loader = ash::khr::surface::Instance::new(&entry, &instance);
        let window_surface = DropGuard::new(
            unsafe {
                ash_window::create_surface(
                    &entry,
                    &instance,
                    options.display_handle,
                    options.window_handle,
                    None,
                )?
            },
            |surface| unsafe {
                window_surface_loader.destroy_surface(surface, None);
            },
        );

        if options.debug {
            self.debug_utils_loader = Some(ash::ext::debug_utils::Instance::new(&entry, &instance));
            if self.debugger.is_some()
                && let Err(error) = self.create_debug_messenger()
            {
                self.debug_utils_loader = None;
                return Err(error);
            }
        }
        self.debug_enabled = options.debug;

        self.entry = Some(entry);
        self.instance = Some(DropGuard::dismiss(instance));
        self.window_surface = Some(DropGuard::dismiss(window_surface));
        self.window_surface_loader = Some(window_surface_loader);
        self.swapchain_colorspace_enabled = supports_swapchain_colorspace;

        Ok(())
    }

    fn uninitialize(&mut self) -> Result<()> {
        self.main_thread_only(function!())?;
        self.uninitialize_device()?;

        if let (Some(surface), Some(surface_loader)) =
            (self.window_surface, self.window_surface_loader.as_ref())
        {
            unsafe {
                surface_loader.destroy_surface(surface, None);
            }
        }

        self.destroy_debug_messenger();
        self.debug_utils_loader = None;

        if let Some(instance) = self.instance.as_ref() {
            unsafe {
                instance.destroy_instance(None);
            }
        }

        self.window_surface_loader = None;
        self.swapchain_colorspace_enabled = false;
        self.window_surface = None;
        self.instance = None;
        self.entry = None;

        Ok(())
    }

    fn enumerate_devices(&self) -> Result<Vec<GraphicsDevice>> {
        let instance = self
            .instance
            .as_ref()
            .ok_or(Error::invalid_operation("Renderer is not initialized."))?;

        let mut devices = Vec::<GraphicsDevice>::new();
        let physical_devices = unsafe { instance.enumerate_physical_devices()? };

        for physical_device in physical_devices {
            let (properties, memory_properties, physical_features, queue_family_properties_vec) = unsafe {
                (
                    instance.get_physical_device_properties(physical_device),
                    instance.get_physical_device_memory_properties(physical_device),
                    instance.get_physical_device_features(physical_device),
                    instance.get_physical_device_queue_family_properties(physical_device),
                )
            };
            let device_api_version: Version = VulkanApiVersion(properties.api_version).into();
            if device_api_version < MIN_API_VERSION {
                continue;
            }

            let device_name = unsafe {
                std::ffi::CStr::from_ptr(properties.device_name.as_ptr())
                    .to_string_lossy()
                    .into_owned()
            };

            let device_type = match properties.device_type {
                PhysicalDeviceType::DISCRETE_GPU => GraphicsDeviceType::DiscreteGpu,
                PhysicalDeviceType::INTEGRATED_GPU => GraphicsDeviceType::IntegratedGpu,
                PhysicalDeviceType::VIRTUAL_GPU => GraphicsDeviceType::VirtualGpu,
                PhysicalDeviceType::CPU => GraphicsDeviceType::Cpu,
                PhysicalDeviceType::OTHER => GraphicsDeviceType::Other,
                _ => GraphicsDeviceType::Invalid,
            };

            let device_vendor_id = properties.vendor_id;
            let device_id = Box::new(self.get_device_id(physical_device)?);

            let device_driver_version = DriverVersion::new(
                properties.driver_version,
                GraphicsDeviceVendor::from_id(properties.vendor_id),
            )
            .into();

            // VRAM is the sum of the sizes of all DEVICE_LOCAL heaps
            let mut device_vram: u64 = 0;
            let heap_count = memory_properties.memory_heap_count as usize;
            for heap in memory_properties.memory_heaps[..heap_count].iter() {
                if heap.flags.contains(MemoryHeapFlags::DEVICE_LOCAL) {
                    device_vram += heap.size;
                }
            }

            let sample_counts = properties.limits.framebuffer_color_sample_counts
                & properties.limits.framebuffer_depth_sample_counts;
            const MSAA_ALL: [Msaa; 7] = [
                Msaa::X1,
                Msaa::X2,
                Msaa::X4,
                Msaa::X8,
                Msaa::X16,
                Msaa::X32,
                Msaa::X64,
            ];
            let supported_msaa_levels = MSAA_ALL
                .into_iter()
                .filter(|msaa| sample_counts.contains((*msaa).into()))
                .collect::<BTreeSet<Msaa>>();

            let mut supported_features = BTreeSet::<GraphicsDeviceFeature>::default();
            let extension_properties =
                unsafe { instance.enumerate_device_extension_properties(physical_device)? };
            if physical_features.sampler_anisotropy == ash::vk::TRUE {
                let _ = supported_features.insert(GraphicsDeviceFeature::AnisotropicFiltering);
            }
            if physical_features.texture_compression_bc == ash::vk::TRUE {
                let _ = supported_features.insert(GraphicsDeviceFeature::BcTextures);
            }
            if physical_features.depth_bias_clamp == ash::vk::TRUE {
                let _ = supported_features.insert(GraphicsDeviceFeature::DepthBiasClamp);
            }
            if physical_features.depth_clamp == ash::vk::TRUE {
                let _ = supported_features.insert(GraphicsDeviceFeature::DepthClamp);
            }
            if physical_features.geometry_shader == ash::vk::TRUE {
                let _ = supported_features.insert(GraphicsDeviceFeature::GeometryShaders);
            }
            if physical_features.sample_rate_shading == ash::vk::TRUE {
                let _ = supported_features.insert(GraphicsDeviceFeature::SampleRateShading);
            }
            if physical_features.tessellation_shader == ash::vk::TRUE {
                let _ = supported_features.insert(GraphicsDeviceFeature::TessellationShaders);
            }
            if physical_features.fill_mode_non_solid == ash::vk::TRUE {
                let _ = supported_features.insert(GraphicsDeviceFeature::WireframeMode);
            }
            const V12: Version = Version::new(1, 2, 0);
            for ext in extension_properties {
                let name = unsafe { std::ffi::CStr::from_ptr(ext.extension_name.as_ptr()) };
                if name == ash::vk::KHR_RAY_TRACING_PIPELINE_NAME {
                    let _ = supported_features.insert(GraphicsDeviceFeature::RayTracing);
                }
                // Mesh shaders require SPIR-V 1.4, which is core in Vulkan 1.2.
                if name == ash::vk::EXT_MESH_SHADER_NAME
                    && self.api_version >= V12
                    && device_api_version >= V12
                {
                    let mut mesh_shader_features =
                        ash::vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
                    let mut features = ash::vk::PhysicalDeviceFeatures2::default()
                        .push_next(&mut mesh_shader_features);
                    unsafe {
                        instance.get_physical_device_features2(physical_device, &mut features);
                    }
                    if mesh_shader_features.mesh_shader == ash::vk::TRUE
                        && mesh_shader_features.task_shader == ash::vk::TRUE
                    {
                        let _ = supported_features.insert(GraphicsDeviceFeature::MeshShaders);
                    }
                }
            }
            for queue_family_properties in &queue_family_properties_vec {
                let queue_flags = queue_family_properties.queue_flags;
                if queue_flags.contains(QueueFlags::COMPUTE) {
                    let _ = supported_features.insert(GraphicsDeviceFeature::ComputeShaders);
                }
                if queue_flags.contains(QueueFlags::VIDEO_DECODE_KHR) {
                    let _ = supported_features.insert(GraphicsDeviceFeature::VideoDecoding);
                }
                if queue_flags.contains(QueueFlags::VIDEO_ENCODE_KHR) {
                    let _ = supported_features.insert(GraphicsDeviceFeature::VideoEncoding);
                }
                // Vulkan guarantees that the main graphics family will also support
                // TRANSFER. Thus, we only consider families that support TRANSFER
                // but do not support GRAPHICS and COMPUTE to be dedicated async (DMA) transfer
                // queues.
                if queue_flags.contains(QueueFlags::TRANSFER)
                    && !queue_flags.contains(QueueFlags::GRAPHICS)
                    && !queue_flags.contains(QueueFlags::COMPUTE)
                {
                    let _ = supported_features.insert(GraphicsDeviceFeature::AsyncTransfer);
                }
            }

            devices.push(GraphicsDevice {
                name: device_name,
                device_type,
                vendor_id: device_vendor_id,
                device_id,
                api_version: device_api_version,
                driver_version: device_driver_version,
                vram: device_vram,
                max_sampler_anisotropy: properties.limits.max_sampler_anisotropy,
                supported_msaa_levels,
                supported_features,
            });
        }

        devices.sort_by_key(|d| (d.device_type, std::cmp::Reverse(d.vram)));
        Ok(devices)
    }

    fn get_device(&self) -> Option<&GraphicsDevice> {
        self.device_context
            .as_ref()
            .map(|device_context| &device_context.graphics_device)
    }

    fn set_device(
        &mut self,
        device: Option<&GraphicsDevice>,
        requested_features: &[FeatureRequest],
    ) -> Result<()> {
        self.main_thread_only(function!())?;
        if let Some(device) = device {
            // Check whether the `device` is a Vulkan device.
            let _ = downcast_ref::<VulkanGraphicsDeviceId>(device.device_id.as_ref())?;
        }
        if self.device_context.is_some() {
            self.uninitialize_device()?;
        }

        let devices;
        let device = match device {
            Some(device) => device,
            None => {
                devices = self.enumerate_devices()?;
                devices
                    .first()
                    .ok_or(Error::fail("No active graphics device found."))?
            }
        };

        let instance = self
            .instance
            .as_ref()
            .ok_or(Error::invalid_operation("Renderer is not initialized."))?;

        // Create logical device and queues.

        let mut enabled_features = HashSet::with_capacity(requested_features.len());
        for requested_feature in requested_features {
            if device
                .supported_features
                .contains(&requested_feature.feature)
            {
                let _ = enabled_features.insert(requested_feature.feature);
            } else if requested_feature.required {
                return Err(Error::UnsupportedRequiredFeature(requested_feature.feature));
            }
        }

        let queue_families = self.get_device_queue_families(device)?;
        let mut queue_family_queue_counts: HashMap<u32, u32> = HashMap::new();
        let mut request_queue = |family_index: u32, max_queues: u32| {
            let count = queue_family_queue_counts.entry(family_index).or_insert(0);
            if *count < max_queues {
                *count += 1;
            }
        };

        let graphics_family = queue_families
            .iter()
            .find(|f| f.queue_flags.contains(QueueFlags::GRAPHICS) && f.present_supported)
            .ok_or_else(|| {
                Error::invalid_operation("No queue family supports both graphics and presentation.")
            })?;
        request_queue(graphics_family.index, graphics_family.queue_count);

        // Use DMA Transfer family if available. Otherwise, use the main graphics
        // family.
        let transfer_family = if enabled_features.contains(&GraphicsDeviceFeature::AsyncTransfer) {
            queue_families
                .iter()
                .find(|f| {
                    f.queue_flags.contains(QueueFlags::TRANSFER)
                        && !f.queue_flags.contains(QueueFlags::GRAPHICS)
                        && !f.queue_flags.contains(QueueFlags::COMPUTE)
                })
                .ok_or(Error::fail(
                    "Asynchronous transfer is not supported by this device.",
                ))?
        } else {
            graphics_family
        };
        request_queue(transfer_family.index, transfer_family.queue_count);

        // Use the pure compute family if available. Otherwise, use the main graphics
        // family.
        let mut compute_family = None;
        if enabled_features.contains(&GraphicsDeviceFeature::ComputeShaders) {
            let compute_family = compute_family.insert(
                queue_families
                    .iter()
                    .find(|f| {
                        f.queue_flags.contains(QueueFlags::COMPUTE)
                            && !f.queue_flags.contains(QueueFlags::GRAPHICS)
                    })
                    .unwrap_or(graphics_family),
            );
            request_queue(compute_family.index, compute_family.queue_count);
        }

        let queue_setup_data: Vec<(u32, Vec<f32>)> = queue_family_queue_counts
            .into_iter()
            .map(|(index, count)| (index, vec![1.0; count as usize]))
            .collect();
        let mut queue_create_infos = Vec::new();
        for (family_index, priorities) in &queue_setup_data {
            let create_info = DeviceQueueCreateInfo::default()
                .queue_family_index(*family_index)
                .queue_priorities(priorities);
            queue_create_infos.push(create_info);
        }

        let physical_devices = unsafe { instance.enumerate_physical_devices()? };
        let mut physical_device = None;
        let mut physical_device_api_version = MIN_API_VERSION;
        let mut max_tessellation_patch_size = 0;
        for pd in physical_devices {
            let properties = unsafe { instance.get_physical_device_properties(pd) };
            if Version::from(VulkanApiVersion(properties.api_version)) < MIN_API_VERSION {
                continue;
            }
            if device.device_id.as_ref() == &self.get_device_id(pd)? as &dyn GraphicsDeviceId {
                physical_device = Some(pd);
                physical_device_api_version = VulkanApiVersion(properties.api_version).into();
                max_tessellation_patch_size = properties.limits.max_tessellation_patch_size;
                break;
            }
        }
        let physical_device = physical_device.ok_or_else(|| {
            Error::InvalidArgument(format!(
                "Graphics device with the id {} not found.",
                device.device_id
            ))
        })?;

        let extension_properties =
            unsafe { instance.enumerate_device_extension_properties(physical_device)? };
        let mut device_extension_names = vec![ash::vk::KHR_SWAPCHAIN_NAME.as_ptr()];
        if extension_properties.iter().any(|ext| {
            let name = unsafe { std::ffi::CStr::from_ptr(ext.extension_name.as_ptr()) };
            name == ash::vk::KHR_PORTABILITY_SUBSET_NAME
        }) {
            // This must be enabled whenever the physical device supports it per specification.
            device_extension_names.push(ash::vk::KHR_PORTABILITY_SUBSET_NAME.as_ptr());
        }
        let mut mesh_shader_features = ash::vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
        let mut mesh_shader_properties = ash::vk::PhysicalDeviceMeshShaderPropertiesEXT::default();
        if enabled_features.contains(&GraphicsDeviceFeature::MeshShaders) {
            device_extension_names.push(ash::vk::EXT_MESH_SHADER_NAME.as_ptr());
            mesh_shader_features = mesh_shader_features.mesh_shader(true).task_shader(true);

            let mut properties2 = ash::vk::PhysicalDeviceProperties2::default()
                .push_next(&mut mesh_shader_properties);
            unsafe { instance.get_physical_device_properties2(physical_device, &mut properties2) };
        }
        let mut physical_features2 = PhysicalDeviceFeatures2::default();
        if enabled_features.contains(&GraphicsDeviceFeature::AnisotropicFiltering) {
            physical_features2.features.sampler_anisotropy = ash::vk::TRUE;
        }
        if enabled_features.contains(&GraphicsDeviceFeature::BcTextures) {
            physical_features2.features.texture_compression_bc = ash::vk::TRUE;
        }
        if enabled_features.contains(&GraphicsDeviceFeature::DepthBiasClamp) {
            physical_features2.features.depth_bias_clamp = ash::vk::TRUE;
        }
        if enabled_features.contains(&GraphicsDeviceFeature::DepthClamp) {
            physical_features2.features.depth_clamp = ash::vk::TRUE;
        }
        if enabled_features.contains(&GraphicsDeviceFeature::GeometryShaders) {
            physical_features2.features.geometry_shader = ash::vk::TRUE;
        }
        if enabled_features.contains(&GraphicsDeviceFeature::SampleRateShading) {
            physical_features2.features.sample_rate_shading = ash::vk::TRUE;
        }
        if enabled_features.contains(&GraphicsDeviceFeature::TessellationShaders) {
            physical_features2.features.tessellation_shader = ash::vk::TRUE;
        }
        if enabled_features.contains(&GraphicsDeviceFeature::WireframeMode) {
            physical_features2.features.fill_mode_non_solid = ash::vk::TRUE;
        }

        let mut supports_timeline_semaphore = false;
        let mut supports_dynamic_rendering = false;

        let mut vulkan_12_features = ash::vk::PhysicalDeviceVulkan12Features::default();
        let mut vulkan_13_features = ash::vk::PhysicalDeviceVulkan13Features::default();
        let mut device_create_info = DeviceCreateInfo::default()
            .queue_create_infos(&queue_create_infos)
            .enabled_extension_names(&device_extension_names);
        const V12: Version = Version::new(1, 2, 0);
        if self.api_version >= V12 && physical_device_api_version >= V12 {
            let mut features =
                ash::vk::PhysicalDeviceFeatures2::default().push_next(&mut vulkan_12_features);
            unsafe {
                instance.get_physical_device_features2(physical_device, &mut features);
            }
            supports_timeline_semaphore = vulkan_12_features.timeline_semaphore == ash::vk::TRUE;

            vulkan_12_features = ash::vk::PhysicalDeviceVulkan12Features::default();
            vulkan_12_features = vulkan_12_features.timeline_semaphore(supports_timeline_semaphore);
            device_create_info = device_create_info.push_next(&mut vulkan_12_features);
        }
        const V13: Version = Version::new(1, 3, 0);
        if self.api_version >= V13 && physical_device_api_version >= V13 {
            let mut features =
                ash::vk::PhysicalDeviceFeatures2::default().push_next(&mut vulkan_13_features);
            unsafe {
                instance.get_physical_device_features2(physical_device, &mut features);
            }
            supports_dynamic_rendering = vulkan_13_features.dynamic_rendering == ash::vk::TRUE;

            vulkan_13_features = ash::vk::PhysicalDeviceVulkan13Features::default();
            vulkan_13_features = vulkan_13_features.dynamic_rendering(supports_dynamic_rendering);
            device_create_info = device_create_info.push_next(&mut vulkan_13_features);
        }
        if enabled_features.contains(&GraphicsDeviceFeature::MeshShaders) {
            device_create_info = device_create_info.push_next(&mut mesh_shader_features);
        }
        device_create_info = device_create_info.push_next(&mut physical_features2);
        let logical_device = DropGuard::new(
            unsafe { instance.create_device(physical_device, &device_create_info, None)? },
            |logical_device| unsafe {
                logical_device.destroy_device(None);
            },
        );

        let mut extracted_queue_counts: HashMap<u32, u32> = HashMap::new();
        let mut get_next_queue = |family_index: u32, max_queues: u32| {
            let queue_index = extracted_queue_counts.entry(family_index).or_insert(0);
            let queue = unsafe { logical_device.get_device_queue(family_index, *queue_index) };
            *queue_index = (*queue_index + 1) % max_queues;
            queue
        };
        let graphics_queue = get_next_queue(graphics_family.index, graphics_family.queue_count);
        let transfer_queue = get_next_queue(transfer_family.index, transfer_family.queue_count);
        let compute_queue = compute_family.map(|f| get_next_queue(f.index, f.queue_count));

        // Initialize VMA.

        let mut allocator_create_info =
            vk_mem::AllocatorCreateInfo::new(instance, &logical_device, physical_device);
        allocator_create_info.vulkan_api_version = VulkanApiVersion::from(self.api_version).0;
        let vma_allocator = unsafe { vk_mem::Allocator::new(allocator_create_info)? };

        let mut sampling_stages = ash::vk::PipelineStageFlags::VERTEX_SHADER
            | ash::vk::PipelineStageFlags::FRAGMENT_SHADER;
        if enabled_features.contains(&GraphicsDeviceFeature::GeometryShaders) {
            sampling_stages |= ash::vk::PipelineStageFlags::GEOMETRY_SHADER;
        }
        if enabled_features.contains(&GraphicsDeviceFeature::TessellationShaders) {
            sampling_stages |= ash::vk::PipelineStageFlags::TESSELLATION_CONTROL_SHADER
                | ash::vk::PipelineStageFlags::TESSELLATION_EVALUATION_SHADER;
        }
        let mut mesh_shader_loader = None;
        if enabled_features.contains(&GraphicsDeviceFeature::MeshShaders) {
            sampling_stages |= ash::vk::PipelineStageFlags::TASK_SHADER_EXT
                | ash::vk::PipelineStageFlags::MESH_SHADER_EXT;
            mesh_shader_loader = Some(ash::ext::mesh_shader::Device::new(
                instance,
                &logical_device,
            ));
        }

        self.id.advance_device_generation();
        self.device_context = Some(DeviceContext {
            graphics_device: device.clone(),
            enabled_features,

            vma_allocator,

            graphics_queue_context: QueueContext {
                queue: graphics_queue,
                queue_family_index: graphics_family.index,
                frames: (0..self.settings.frames_in_flight)
                    .map(|_| GraphicsFrame::default())
                    .collect(),
                frame_sync: UnsafeCell::new(None),
            },
            transfer_queue_context: QueueContext {
                queue: transfer_queue,
                queue_family_index: transfer_family.index,
                frames: (0..self.settings.frames_in_flight)
                    .map(|_| TransferFrame::default())
                    .collect(),
                frame_sync: UnsafeCell::new(None),
            },
            compute_queue_context: compute_queue.map(|queue| QueueContext {
                queue,
                queue_family_index: compute_family.unwrap().index,
                frames: (0..self.settings.frames_in_flight)
                    .map(|_| ComputeFrame::default())
                    .collect(),
                frame_sync: UnsafeCell::new(None),
            }),

            swapchain_context: UnsafeCell::new(SwapchainContext {
                loader: ash::khr::swapchain::Device::new(instance, &logical_device),
                swapchain: SwapchainKHR::null(),
                invalidated: false,
                format: ash::vk::Format::default(),
                extent: ash::vk::Extent2D::default(),
                images: Vec::default(),
                semaphores: Vec::default(),
                current_image_index: 0,
                image_avaliable_semaphore_index: SwapchainContext::INVALID_INDEX,
            }),
            rendering: UnsafeCell::new(None),
            display_canvas: UnsafeCell::new(None),

            physical_device,
            logical_device: DropGuard::dismiss(logical_device),
            mesh_shader_loader,
            supports_timeline_semaphore,
            supports_dynamic_rendering,
            sampling_stages,
            max_tessellation_patch_size,
            max_task_work_group_count: mesh_shader_properties.max_task_work_group_count,
            max_task_work_group_total_count: mesh_shader_properties.max_task_work_group_total_count,
            max_mesh_work_group_count: mesh_shader_properties.max_mesh_work_group_count,
            max_mesh_work_group_total_count: mesh_shader_properties.max_mesh_work_group_total_count,

            current_frame_index: Cell::new(0),
            current_frame_index_sync: Mutex::new(()),
            next_frame_deadline: Cell::new(None),

            thread_context_masks: Mutex::new(std::array::from_fn(|_| ThreadContextMask::default())),
        });

        self.initialize_thread()?;
        self.create_swapchain()?;
        self.create_rendering()?;
        self.create_frame_sync()?;

        if self.debug_enabled
            && let Some(debugger) = self.debugger.as_deref()
        {
            self.set_debug_writer(debugger)?;
        }

        Ok(())
    }

    fn spawn_worker(&self) -> Box<dyn RendererWorker + '_> {
        Box::new(VulkanWorker::new(self))
    }

    fn create_semaphore(&self) -> Result<Box<dyn RendererSemaphore>> {
        let device_context = self
            .device_context
            .as_ref()
            .ok_or(Error::invalid_operation("Device is not set."))?;
        let create_info = ash::vk::SemaphoreCreateInfo::default();
        Ok(Box::new(VulkanSemaphore::new(self.id, unsafe {
            device_context
                .logical_device
                .create_semaphore(&create_info, None)?
        })))
    }

    fn destroy_semaphore(&self, semaphore: &mut dyn RendererSemaphore) -> Result<()> {
        let semaphore = downcast_mut::<VulkanSemaphore>(semaphore)?;
        if semaphore.renderer_id != self.id {
            return Err(Error::invalid_argument(
                "Cannot destroy a semaphore created by another renderer or old device.",
            ));
        }
        if !semaphore.is_allocated() {
            return Err(Error::invalid_argument(
                "Semaphore has already been destroyed.",
            ));
        }
        let device_context = self
            .device_context
            .as_ref()
            .ok_or(Error::invalid_operation("Device is not set."))?;
        unsafe {
            device_context
                .logical_device
                .destroy_semaphore(semaphore.semaphore, None)
        };
        semaphore.semaphore = ash::vk::Semaphore::null();
        Ok(())
    }

    fn create_buffer(&self, size: usize, usage: BufferUsage) -> Result<Box<dyn RendererBuffer>> {
        let device_context = self
            .device_context
            .as_ref()
            .ok_or(Error::invalid_operation("Device is not set."))?;

        let vk_usage = match usage {
            BufferUsage::Storage => BufferUsageFlags::STORAGE_BUFFER,
            BufferUsage::Uniform => BufferUsageFlags::UNIFORM_BUFFER,
            BufferUsage::Vertex => BufferUsageFlags::VERTEX_BUFFER,
            BufferUsage::Index => BufferUsageFlags::INDEX_BUFFER,
        };

        let buffer_info = BufferCreateInfo::default()
            .size(size as u64)
            .usage(vk_usage);
        let alloc_info = vk_mem::AllocationCreateInfo {
            usage: vk_mem::MemoryUsage::Auto,
            flags: vk_mem::AllocationCreateFlags::MAPPED
                | vk_mem::AllocationCreateFlags::HOST_ACCESS_RANDOM,
            ..Default::default()
        };
        let (buffer, vma_allocation) = unsafe {
            device_context
                .vma_allocator
                .create_buffer(&buffer_info, &alloc_info)?
        };

        Ok(Box::new(VulkanBuffer {
            renderer_id: self.id,
            buffer,
            vma_allocation,
            size,
            usage,
        }))
    }

    fn write_buffer(
        &self,
        buffer: &mut dyn RendererBuffer,
        offset: usize,
        src: &[u8],
    ) -> Result<()> {
        let buffer = downcast_ref::<VulkanBuffer>(buffer)?;
        if buffer.renderer_id != self.id {
            return Err(Error::invalid_argument(
                "Cannot write to a buffer created by another renderer or old device.",
            ));
        }
        if !buffer.is_allocated() {
            return Err(Error::invalid_argument(
                "Cannot write to a destroyed buffer.",
            ));
        }
        if offset >= buffer.size {
            return Err(Error::invalid_argument(
                "Offset is greater than the source buffer size.",
            ));
        }
        if src.is_empty() {
            return Err(Error::invalid_argument("Source buffer cannot be empty."));
        }
        if offset + src.len() > buffer.size {
            return Err(Error::fail("Buffer overflow."));
        }

        let device_context = self
            .device_context
            .as_ref()
            .ok_or(Error::invalid_operation("Device is not set."))?;

        unsafe {
            let alloc_info = device_context
                .vma_allocator
                .get_allocation_info(&buffer.vma_allocation);
            std::ptr::copy_nonoverlapping(
                src.as_ptr(),
                (alloc_info.mapped_data as *mut u8).wrapping_byte_add(offset),
                src.len(),
            );
        }

        Ok(())
    }

    fn read_buffer(
        &self,
        buffer: &dyn RendererBuffer,
        offset: usize,
        dest: &mut [u8],
    ) -> Result<()> {
        let buffer = downcast_ref::<VulkanBuffer>(buffer)?;
        if buffer.renderer_id != self.id {
            return Err(Error::invalid_argument(
                "Cannot read from a buffer created by another renderer or old device.",
            ));
        }
        if !buffer.is_allocated() {
            return Err(Error::invalid_argument(
                "Cannot read from a destroyed buffer.",
            ));
        }
        if offset >= buffer.size {
            return Err(Error::invalid_argument(
                "Offset is greater than the source buffer size.",
            ));
        }
        if dest.is_empty() {
            return Err(Error::invalid_argument(
                "Destination buffer cannot be empty.",
            ));
        }
        if offset + dest.len() > buffer.size {
            return Err(Error::fail("Buffer overflow."));
        }

        let device_context = self
            .device_context
            .as_ref()
            .ok_or(Error::invalid_operation("Device is not set."))?;

        unsafe {
            let alloc_info = device_context
                .vma_allocator
                .get_allocation_info(&buffer.vma_allocation);
            std::ptr::copy_nonoverlapping(
                (alloc_info.mapped_data as *const u8).wrapping_byte_add(offset),
                dest.as_mut_ptr(),
                dest.len(),
            );
        }

        Ok(())
    }

    fn destroy_buffer(&self, buffer: &mut dyn RendererBuffer) -> Result<()> {
        let buffer = downcast_mut::<VulkanBuffer>(buffer)?;
        if buffer.renderer_id != self.id {
            return Err(Error::invalid_argument(
                "Cannot destroy a buffer created by another renderer or old device.",
            ));
        }
        if !buffer.is_allocated() {
            return Err(Error::invalid_argument(
                "Buffer has already been destroyed.",
            ));
        }
        let device_context = self
            .device_context
            .as_ref()
            .ok_or(Error::invalid_operation("Device is not set."))?;
        unsafe {
            device_context
                .vma_allocator
                .destroy_buffer(buffer.buffer, &mut buffer.vma_allocation);
        }
        buffer.buffer = ash::vk::Buffer::null();
        buffer.size = 0;
        Ok(())
    }

    fn create_texture(
        &self,
        options: &TextureOptions,
        data: &[u8],
        wait_semaphores: &[&dyn RendererSemaphore],
        signal_semaphores: &[&dyn RendererSemaphore],
    ) -> Result<Box<dyn RendererTexture>> {
        self.frame_only(function!())?;

        let instance = self
            .instance
            .as_ref()
            .ok_or(Error::invalid_operation("Renderer is not initialized."))?;
        let device_context = self
            .device_context
            .as_ref()
            .ok_or(Error::invalid_operation("Device is not set."))?;
        let thread_context_index = Self::thread_context_index()?;

        if options.width == 0 || options.height == 0 {
            return Err(Error::invalid_argument(
                "Texture dimensions must be greater than zero.",
            ));
        }
        if options.format.is_bc_compressed()
            && !device_context
                .enabled_features
                .contains(&GraphicsDeviceFeature::BcTextures)
        {
            return Err(Error::invalid_operation(
                "BC textures require the `BcTextures` feature to be enabled.",
            ));
        }
        if options.mip_level_count == 0 {
            return Err(Error::invalid_argument("Mip level count cannot be zero."));
        }

        let max_mip_level_count =
            TextureOptions::max_mip_level_count(options.width, options.height);
        if options.mip_level_count > max_mip_level_count {
            return Err(Error::InvalidArgument(format!(
                "Requested mip level count `{}` is greater than the maximum possible count this texture can have `{}`.",
                options.mip_level_count, max_mip_level_count
            )));
        }

        let vk_format: ash::vk::Format = options.format.into();
        let format_properties = unsafe {
            instance
                .get_physical_device_format_properties(device_context.physical_device, vk_format)
        };
        if !format_properties
            .optimal_tiling_features
            .contains(ash::vk::FormatFeatureFlags::SAMPLED_IMAGE)
        {
            return Err(Error::InvalidOperation(format!(
                "The device does not support `{:?}` textures.",
                options.format
            )));
        }

        let block_extent = options.format.block_extent();
        let mut mip_level_sizes = Vec::with_capacity(options.mip_level_count as usize);
        let mut all_mip_levels_size = 0usize;
        for mip_level in 0..options.mip_level_count {
            let width = (options.width >> mip_level).max(1).div_ceil(block_extent);
            let height = (options.height >> mip_level).max(1).div_ceil(block_extent);
            let size = (width as usize)
                .checked_mul(height as usize)
                .and_then(|size| size.checked_mul(options.format.bytes_per_block()))
                .ok_or(Error::invalid_argument("Texture dimensions are too large."))?;
            all_mip_levels_size = all_mip_levels_size
                .checked_add(size)
                .ok_or(Error::invalid_argument("Texture dimensions are too large."))?;
            mip_level_sizes.push(size);
        }
        let generate_mip_levels = if data.len() == all_mip_levels_size {
            false
        } else if block_extent > 1 {
            return Err(Error::invalid_operation(
                "Cannot generate mip levels of block-compressed textures.",
            ));
        } else if data.len() == mip_level_sizes[0] {
            mip_level_sizes.truncate(1);
            true
        } else {
            return Err(Error::invalid_argument(
                "Texture data size does not match texture dimensions.",
            ));
        };

        let current_frame = unsafe {
            &mut *device_context.transfer_queue_context.frames
                [device_context.current_frame_index.get()]
            .base
            .thread_contexts[thread_context_index]
                .get()
        };

        if generate_mip_levels
            && !format_properties.optimal_tiling_features.contains(
                ash::vk::FormatFeatureFlags::BLIT_SRC
                    | ash::vk::FormatFeatureFlags::BLIT_DST
                    | ash::vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR,
            )
        {
            return Err(Error::invalid_argument(
                "The texture does not support multiple mip levels.",
            ));
        }

        let async_transfer = device_context
            .enabled_features
            .contains(&GraphicsDeviceFeature::AsyncTransfer);
        if async_transfer {
            // The texture is ready when the graphics queue finishes generating the mip levels.
            let graphics_frame = unsafe {
                &mut *device_context.graphics_queue_context.frames
                    [device_context.current_frame_index.get()]
                .base
                .thread_contexts[thread_context_index]
                    .get()
            };
            self.use_semaphores(current_frame, wait_semaphores, &[])?;
            self.use_semaphores(graphics_frame, &[], signal_semaphores)?;
        } else {
            self.use_semaphores(current_frame, wait_semaphores, signal_semaphores)?;
        }
        current_frame.base.debug_label |= Self::begin_labels(
            self.debugger.as_deref(),
            current_frame.base.command_buffer(),
        )?;

        let mut copy_regions = Vec::with_capacity(mip_level_sizes.len());
        let mut staging_size = 0;
        for (mip_level, size) in mip_level_sizes.iter().enumerate() {
            copy_regions.push(
                ash::vk::BufferImageCopy::default()
                    .buffer_offset(staging_size as u64)
                    .buffer_row_length(0)
                    .buffer_image_height(0)
                    .image_subresource(
                        ash::vk::ImageSubresourceLayers::default()
                            .aspect_mask(ash::vk::ImageAspectFlags::COLOR)
                            .mip_level(mip_level as u32)
                            .base_array_layer(0)
                            .layer_count(1),
                    )
                    .image_offset(ash::vk::Offset3D::default())
                    .image_extent(ash::vk::Extent3D {
                        width: (options.width >> mip_level).max(1),
                        height: (options.height >> mip_level).max(1),
                        depth: 1,
                    }),
            );
            // Transfer-only queues require the buffer offsets to be multiples of four.
            staging_size += size.next_multiple_of(4);
        }

        let staging_buffer_info = ash::vk::BufferCreateInfo::default()
            .size(staging_size as u64)
            .usage(ash::vk::BufferUsageFlags::TRANSFER_SRC)
            .sharing_mode(ash::vk::SharingMode::EXCLUSIVE);
        let staging_allocation_info = vk_mem::AllocationCreateInfo {
            usage: vk_mem::MemoryUsage::AutoPreferHost,
            flags: vk_mem::AllocationCreateFlags::MAPPED
                | vk_mem::AllocationCreateFlags::HOST_ACCESS_SEQUENTIAL_WRITE,
            ..Default::default()
        };
        let staging = DropGuard::new(
            unsafe {
                device_context
                    .vma_allocator
                    .create_buffer(&staging_buffer_info, &staging_allocation_info)?
            },
            |(buffer, mut allocation)| unsafe {
                device_context
                    .vma_allocator
                    .destroy_buffer(buffer, &mut allocation);
            },
        );
        unsafe {
            let allocation_info = device_context.vma_allocator.get_allocation_info(&staging.1);
            let mut data_offset = 0;
            for (copy_region, &size) in copy_regions.iter().zip(&mip_level_sizes) {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr().add(data_offset),
                    (allocation_info.mapped_data as *mut u8)
                        .add(copy_region.buffer_offset as usize),
                    size,
                );
                data_offset += size;
            }
        }
        device_context
            .vma_allocator
            .flush_allocation(&staging.1, 0, staging_size as u64)?;

        let image_info = ash::vk::ImageCreateInfo::default()
            .image_type(ash::vk::ImageType::TYPE_2D)
            .format(vk_format)
            .extent(ash::vk::Extent3D {
                width: options.width,
                height: options.height,
                depth: 1,
            })
            .mip_levels(options.mip_level_count)
            .array_layers(1)
            .samples(ash::vk::SampleCountFlags::TYPE_1)
            .tiling(ash::vk::ImageTiling::OPTIMAL)
            .usage(
                ash::vk::ImageUsageFlags::TRANSFER_SRC
                    | ash::vk::ImageUsageFlags::TRANSFER_DST
                    | ash::vk::ImageUsageFlags::SAMPLED,
            )
            .sharing_mode(ash::vk::SharingMode::EXCLUSIVE)
            .initial_layout(ash::vk::ImageLayout::UNDEFINED);
        let image_allocation_info = vk_mem::AllocationCreateInfo {
            usage: vk_mem::MemoryUsage::AutoPreferDevice,
            ..Default::default()
        };
        let image = DropGuard::new(
            unsafe {
                device_context
                    .vma_allocator
                    .create_image(&image_info, &image_allocation_info)?
            },
            |(image, mut allocation)| unsafe {
                device_context
                    .vma_allocator
                    .destroy_image(image, &mut allocation);
            },
        );
        let image_view_info = ash::vk::ImageViewCreateInfo::default()
            .image(image.0)
            .view_type(ash::vk::ImageViewType::TYPE_2D)
            .format(vk_format)
            .subresource_range(
                ash::vk::ImageSubresourceRange::default()
                    .aspect_mask(ash::vk::ImageAspectFlags::COLOR)
                    .base_mip_level(0)
                    .level_count(options.mip_level_count)
                    .base_array_layer(0)
                    .layer_count(1),
            );
        let image_view = DropGuard::new(
            unsafe {
                device_context
                    .logical_device
                    .create_image_view(&image_view_info, None)?
            },
            |image_view| unsafe {
                device_context
                    .logical_device
                    .destroy_image_view(image_view, None);
            },
        );

        Self::transition_image_layout(
            &device_context.logical_device,
            current_frame.base.command_buffer(),
            image.0,
            ash::vk::ImageLayout::UNDEFINED,
            ash::vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            ash::vk::AccessFlags::empty(),
            ash::vk::AccessFlags::TRANSFER_WRITE,
            ash::vk::PipelineStageFlags::TOP_OF_PIPE,
            ash::vk::PipelineStageFlags::TRANSFER,
            ash::vk::ImageAspectFlags::COLOR,
            0,
            options.mip_level_count,
            1,
        );

        unsafe {
            device_context.logical_device.cmd_copy_buffer_to_image(
                current_frame.base.command_buffer(),
                staging.0,
                image.0,
                ash::vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &copy_regions,
            );
        }

        let mut command_buffer = current_frame.base.command_buffer();
        if async_transfer {
            // Async transfer queues do not support graphics operations such as blits, thus execute
            // them in graphics queue.
            let ownership_barrier = ash::vk::ImageMemoryBarrier::default()
                .old_layout(ash::vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(ash::vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .src_queue_family_index(device_context.transfer_queue_context.queue_family_index)
                .dst_queue_family_index(device_context.graphics_queue_context.queue_family_index)
                .image(image.0)
                .subresource_range(
                    ash::vk::ImageSubresourceRange::default()
                        .aspect_mask(ash::vk::ImageAspectFlags::COLOR)
                        .base_mip_level(0)
                        .level_count(options.mip_level_count)
                        .base_array_layer(0)
                        .layer_count(1),
                );
            unsafe {
                device_context.logical_device.cmd_pipeline_barrier(
                    command_buffer,
                    ash::vk::PipelineStageFlags::TRANSFER,
                    ash::vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    ash::vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    std::slice::from_ref(
                        &ownership_barrier.src_access_mask(ash::vk::AccessFlags::TRANSFER_WRITE),
                    ),
                );
            }

            let current_frame = unsafe {
                &mut *device_context.graphics_queue_context.frames
                    [device_context.current_frame_index.get()]
                .base
                .thread_contexts[thread_context_index]
                    .get()
            };
            let rendering = unsafe { &*device_context.rendering.get() }
                .as_ref()
                .ok_or(Error::invalid_operation("Device is not set."))?;
            Self::end_rendering(
                &device_context.logical_device,
                rendering.as_ref(),
                current_frame,
                self.settings.array_layer_count(),
                device_context.sampling_stages,
            )?;
            command_buffer = current_frame.base.command_buffer();
            unsafe {
                device_context.logical_device.cmd_pipeline_barrier(
                    command_buffer,
                    ash::vk::PipelineStageFlags::TOP_OF_PIPE,
                    ash::vk::PipelineStageFlags::TRANSFER,
                    ash::vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    std::slice::from_ref(&ownership_barrier.dst_access_mask(
                        ash::vk::AccessFlags::TRANSFER_READ | ash::vk::AccessFlags::TRANSFER_WRITE,
                    )),
                );
            }
            current_frame.base.command_batch_mut().recorded = true;
        }

        if generate_mip_levels {
            for mip_level in 1..options.mip_level_count {
                let previous_mip_level = mip_level - 1;

                Self::transition_image_layout(
                    &device_context.logical_device,
                    command_buffer,
                    image.0,
                    ash::vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    ash::vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    ash::vk::AccessFlags::TRANSFER_WRITE,
                    ash::vk::AccessFlags::TRANSFER_READ,
                    ash::vk::PipelineStageFlags::TRANSFER,
                    ash::vk::PipelineStageFlags::TRANSFER,
                    ash::vk::ImageAspectFlags::COLOR,
                    previous_mip_level,
                    1,
                    1,
                );

                let source_width = (options.width >> previous_mip_level).max(1) as i32;
                let source_height = (options.height >> previous_mip_level).max(1) as i32;
                let destination_width = (options.width >> mip_level).max(1) as i32;
                let destination_height = (options.height >> mip_level).max(1) as i32;

                let blit = ash::vk::ImageBlit::default()
                    .src_subresource(
                        ash::vk::ImageSubresourceLayers::default()
                            .aspect_mask(ash::vk::ImageAspectFlags::COLOR)
                            .mip_level(previous_mip_level)
                            .base_array_layer(0)
                            .layer_count(1),
                    )
                    .src_offsets([
                        ash::vk::Offset3D { x: 0, y: 0, z: 0 },
                        ash::vk::Offset3D {
                            x: source_width,
                            y: source_height,
                            z: 1,
                        },
                    ])
                    .dst_subresource(
                        ash::vk::ImageSubresourceLayers::default()
                            .aspect_mask(ash::vk::ImageAspectFlags::COLOR)
                            .mip_level(mip_level)
                            .base_array_layer(0)
                            .layer_count(1),
                    )
                    .dst_offsets([
                        ash::vk::Offset3D { x: 0, y: 0, z: 0 },
                        ash::vk::Offset3D {
                            x: destination_width,
                            y: destination_height,
                            z: 1,
                        },
                    ]);
                unsafe {
                    device_context.logical_device.cmd_blit_image(
                        command_buffer,
                        image.0,
                        ash::vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        image.0,
                        ash::vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        std::slice::from_ref(&blit),
                        ash::vk::Filter::LINEAR,
                    );
                }

                Self::transition_image_layout(
                    &device_context.logical_device,
                    command_buffer,
                    image.0,
                    ash::vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    ash::vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    ash::vk::AccessFlags::TRANSFER_READ,
                    ash::vk::AccessFlags::SHADER_READ,
                    ash::vk::PipelineStageFlags::TRANSFER,
                    ash::vk::PipelineStageFlags::FRAGMENT_SHADER
                        | ash::vk::PipelineStageFlags::COMPUTE_SHADER,
                    ash::vk::ImageAspectFlags::COLOR,
                    previous_mip_level,
                    1,
                    1,
                );
            }
        }
        let base_mip_level = match generate_mip_levels {
            true => options.mip_level_count - 1,
            false => 0,
        };
        Self::transition_image_layout(
            &device_context.logical_device,
            command_buffer,
            image.0,
            ash::vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            ash::vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            ash::vk::AccessFlags::TRANSFER_WRITE,
            ash::vk::AccessFlags::SHADER_READ,
            ash::vk::PipelineStageFlags::TRANSFER,
            ash::vk::PipelineStageFlags::FRAGMENT_SHADER
                | ash::vk::PipelineStageFlags::COMPUTE_SHADER,
            ash::vk::ImageAspectFlags::COLOR,
            base_mip_level,
            options.mip_level_count - base_mip_level,
            1,
        );

        let (staging_buffer, staging_allocation) = DropGuard::dismiss(staging);
        current_frame.transfer_buffers.push(VulkanBuffer {
            renderer_id: self.id,
            buffer: staging_buffer,
            vma_allocation: staging_allocation,
            size: staging_size,
            usage: BufferUsage::Uniform,
        });
        current_frame.base.command_batch_mut().recorded = true;
        if !signal_semaphores.is_empty() {
            if async_transfer {
                let graphics_frame = unsafe {
                    &mut *device_context.graphics_queue_context.frames
                        [device_context.current_frame_index.get()]
                    .base
                    .thread_contexts[thread_context_index]
                        .get()
                };
                self.next_command_batch(graphics_frame)?;
            } else {
                self.next_command_batch(current_frame)?;
            }
        }

        let (image, image_allocation) = DropGuard::dismiss(image);
        let image_view = DropGuard::dismiss(image_view);
        Ok(Box::new(VulkanTexture {
            renderer_id: self.id,
            image,
            image_view,
            vma_allocation: image_allocation,
            texture_options: *options,
        }))
    }

    fn destroy_texture(&self, texture: &mut dyn RendererTexture) -> Result<()> {
        let texture = downcast_mut::<VulkanTexture>(texture)?;
        if texture.renderer_id != self.id {
            return Err(Error::invalid_argument(
                "Cannot destroy a texture created by another renderer or old device.",
            ));
        }
        if !texture.is_allocated() {
            return Err(Error::invalid_argument(
                "Texture has already been destroyed.",
            ));
        }
        let device_context = self
            .device_context
            .as_ref()
            .ok_or(Error::invalid_operation("Device is not set."))?;
        unsafe {
            device_context
                .logical_device
                .destroy_image_view(texture.image_view, None);
            device_context
                .vma_allocator
                .destroy_image(texture.image, &mut texture.vma_allocation);
        }
        texture.image = ash::vk::Image::null();
        texture.image_view = ash::vk::ImageView::null();
        texture.texture_options = TextureOptions::default();
        Ok(())
    }

    fn create_sampler(&self, options: &SamplerOptions) -> Result<Box<dyn RendererSampler>> {
        let device_context = self
            .device_context
            .as_ref()
            .ok_or(Error::invalid_operation("Device is not set."))?;
        let (anisotropy_enable, max_anisotropy) = match options.max_anisotropy {
            Some(max_anisotropy) => {
                if max_anisotropy < 1.0 {
                    return Err(Error::invalid_argument(
                        "Maximum anisotropy must be at least 1.0.",
                    ));
                }
                if !device_context
                    .enabled_features
                    .contains(&GraphicsDeviceFeature::AnisotropicFiltering)
                {
                    return Err(Error::invalid_operation(
                        "Anisotropic filtering requires the `AnisotropicFiltering` feature to be enabled.",
                    ));
                }
                (
                    true,
                    max_anisotropy.min(device_context.graphics_device.max_sampler_anisotropy),
                )
            }
            None => (false, 1.0),
        };
        let create_info = ash::vk::SamplerCreateInfo::default()
            .mag_filter(options.mag_filter.into())
            .min_filter(options.min_filter.into())
            .mipmap_mode(options.mipmap_filter.into())
            .address_mode_u(options.address_mode_u.into())
            .address_mode_v(options.address_mode_v.into())
            .address_mode_w(options.address_mode_w.into())
            .min_lod(0.0)
            .max_lod(ash::vk::LOD_CLAMP_NONE)
            .anisotropy_enable(anisotropy_enable)
            .max_anisotropy(max_anisotropy)
            .compare_enable(options.compare_op.is_some())
            .compare_op(
                options
                    .compare_op
                    .map(|op| op.into())
                    .unwrap_or(ash::vk::CompareOp::LESS),
            );
        let sampler = unsafe {
            device_context
                .logical_device
                .create_sampler(&create_info, None)?
        };
        Ok(Box::new(VulkanSampler {
            renderer_id: self.id,
            sampler,
        }))
    }

    fn destroy_sampler(&self, sampler: &mut dyn RendererSampler) -> Result<()> {
        let sampler = downcast_mut::<VulkanSampler>(sampler)?;
        if sampler.renderer_id != self.id {
            return Err(Error::invalid_argument(
                "Cannot destroy a sampler created by another renderer or old device.",
            ));
        }
        if !sampler.is_allocated() {
            return Err(Error::invalid_argument(
                "Sampler has already been destroyed.",
            ));
        }
        let device_context = self
            .device_context
            .as_ref()
            .ok_or(Error::invalid_operation("Device is not set."))?;
        unsafe {
            device_context
                .logical_device
                .destroy_sampler(sampler.sampler, None);
        }
        sampler.sampler = ash::vk::Sampler::null();
        Ok(())
    }

    fn create_compute_pipeline(&self, shader: &Shader) -> Result<Box<dyn RendererComputePipeline>> {
        let device_context = self
            .device_context
            .as_ref()
            .ok_or(Error::invalid_operation("Device is not set."))?;

        let (prefix, code_u32, suffix) = unsafe { shader.data.align_to::<u32>() };
        if !prefix.is_empty() || !suffix.is_empty() {
            return Err(Error::Fail(format!(
                "Shader data from '{}' is not valid SPIR-V (not 4-byte aligned).",
                shader.file_path
            )));
        }
        let shader_module = DropGuard::new(
            unsafe {
                device_context
                    .logical_device
                    .create_shader_module(&ShaderModuleCreateInfo::default().code(code_u32), None)?
            },
            |shader_module| unsafe {
                device_context
                    .logical_device
                    .destroy_shader_module(shader_module, None);
            },
        );
        let shader_stage = shader.metadata.stage.into();

        let mut binding_sets = vec![
            Vec::with_capacity(shader.metadata.descriptor_bindings.len());
            shader.descriptor_group_count()
        ];
        for binding in &shader.metadata.descriptor_bindings {
            binding_sets[binding.group as usize].push(
                DescriptorSetLayoutBinding::default()
                    .binding(binding.binding)
                    .descriptor_type(binding.binding_type.into())
                    .descriptor_count(1)
                    .stage_flags(shader_stage),
            );
        }

        let mut descriptor_set_layouts = DropGuard::new(
            Vec::with_capacity(binding_sets.len()),
            |descriptor_set_layouts| unsafe {
                for descriptor_set_layout in descriptor_set_layouts {
                    device_context
                        .logical_device
                        .destroy_descriptor_set_layout(descriptor_set_layout, None);
                }
            },
        );
        for binding_set in &binding_sets {
            let layout_info = DescriptorSetLayoutCreateInfo::default().bindings(binding_set);
            descriptor_set_layouts.push(unsafe {
                device_context
                    .logical_device
                    .create_descriptor_set_layout(&layout_info, None)?
            });
        }

        let pipeline_layout_info =
            PipelineLayoutCreateInfo::default().set_layouts(&descriptor_set_layouts);
        let layout = DropGuard::new(
            unsafe {
                device_context
                    .logical_device
                    .create_pipeline_layout(&pipeline_layout_info, None)?
            },
            |layout| unsafe {
                device_context
                    .logical_device
                    .destroy_pipeline_layout(layout, None);
            },
        );

        let shader_entry_name = CString::new(shader.metadata.entry_name.clone())?;
        let stage_info = PipelineShaderStageCreateInfo::default()
            .stage(shader_stage)
            .module(*shader_module)
            .name(&shader_entry_name);
        let compute_info = ComputePipelineCreateInfo::default()
            .layout(*layout)
            .stage(stage_info);
        let pipeline = unsafe {
            device_context.logical_device.create_compute_pipelines(
                PipelineCache::null(),
                &[compute_info],
                None,
            )?[0]
        };

        Ok(Box::new(VulkanComputePipeline {
            renderer_id: self.id,
            pipeline,
            layout: DropGuard::dismiss(layout),
            descriptor_layouts: DropGuard::dismiss(descriptor_set_layouts),
            descriptor_binding_counts: binding_sets.iter().map(Vec::len).collect(),
            descriptor_set_cache: DescriptorSetCache::new(),
        }))
    }

    fn destroy_compute_pipeline(&self, pipeline: &mut dyn RendererComputePipeline) -> Result<()> {
        let pipeline = downcast_mut::<VulkanComputePipeline>(pipeline)?;
        if pipeline.renderer_id != self.id {
            return Err(Error::invalid_argument(
                "Cannot destroy a compute pipeline created by another renderer or old device.",
            ));
        }
        if !pipeline.is_allocated() {
            return Err(Error::invalid_argument(
                "Compute pipeline has already been destroyed.",
            ));
        }
        let device_context = self
            .device_context
            .as_ref()
            .ok_or(Error::invalid_operation("Device is not set."))?;
        unsafe {
            device_context
                .logical_device
                .destroy_pipeline(pipeline.pipeline, None);
            device_context
                .logical_device
                .destroy_pipeline_layout(pipeline.layout, None);
            for descriptor_layout in &pipeline.descriptor_layouts {
                device_context
                    .logical_device
                    .destroy_descriptor_set_layout(*descriptor_layout, None);
            }
        }
        pipeline.pipeline = ash::vk::Pipeline::null();
        pipeline.layout = ash::vk::PipelineLayout::null();
        pipeline.descriptor_layouts.clear();
        Ok(())
    }

    fn record_compute_command(
        &self,
        pipeline: &mut dyn RendererComputePipeline,
        binding_sets: &[&[ResourceBinding<'_>]],
        group_count: (u32, u32, u32),
        wait_semaphores: &[&dyn RendererSemaphore],
        signal_semaphores: &[&dyn RendererSemaphore],
    ) -> Result<()> {
        self.frame_only(function!())?;

        let pipeline = downcast_mut::<VulkanComputePipeline>(pipeline)?;
        if pipeline.renderer_id != self.id {
            return Err(Error::invalid_argument(
                "Cannot record a compute command with a pipeline created by another renderer or old device.",
            ));
        }
        if !pipeline.is_allocated() {
            return Err(Error::invalid_argument(
                "Cannot record a compute command with a destroyed pipeline.",
            ));
        }

        let device_context = self
            .device_context
            .as_ref()
            .ok_or(Error::invalid_operation("Device is not set."))?;
        let compute_queue_context =
            device_context
                .compute_queue_context
                .as_ref()
                .ok_or(Error::invalid_operation(
                    "Device is not initialized with the `ComputeShaders` feature.",
                ))?;
        let thread_context_index = Self::thread_context_index()?;
        let mut current_frame = unsafe {
            &mut *compute_queue_context.frames[device_context.current_frame_index.get()]
                .base
                .thread_contexts[thread_context_index]
                .get()
        };

        self.use_semaphores(current_frame, wait_semaphores, signal_semaphores)?;
        current_frame.base.debug_label |= Self::begin_labels(
            self.debugger.as_deref(),
            current_frame.base.command_buffer(),
        )?;

        unsafe {
            if current_frame.bound_pipeline != Some(pipeline.pipeline) {
                device_context.logical_device.cmd_bind_pipeline(
                    current_frame.base.command_buffer(),
                    PipelineBindPoint::COMPUTE,
                    pipeline.pipeline,
                );
                current_frame.bound_pipeline = Some(pipeline.pipeline);
            }
            let mapped_range = Self::create_compute_resource_sets(
                &device_context.logical_device,
                compute_queue_context,
                device_context.current_frame_index.get(),
                pipeline,
                binding_sets,
            )?;
            current_frame = &mut *compute_queue_context.frames
                [device_context.current_frame_index.get()]
            .base
            .thread_contexts[thread_context_index]
                .get();
            if !mapped_range.is_empty() {
                device_context.logical_device.cmd_bind_descriptor_sets(
                    current_frame.base.command_buffer(),
                    PipelineBindPoint::COMPUTE,
                    pipeline.layout,
                    0,
                    &pipeline.descriptor_set_cache.descriptor_sets[mapped_range],
                    &[],
                );
            }
            device_context.logical_device.cmd_dispatch(
                current_frame.base.command_buffer(),
                group_count.0,
                group_count.1,
                group_count.2,
            );
        }

        current_frame.base.command_batch_mut().recorded = true;
        if !signal_semaphores.is_empty() {
            self.next_command_batch(current_frame)?;
        }
        Ok(())
    }

    fn create_graphics_pipeline(
        &self,
        shaders: &[&Shader],
        options: &GraphicsPipelineOptions,
    ) -> Result<Box<dyn RendererGraphicsPipeline>> {
        let instance = self
            .instance
            .as_ref()
            .ok_or(Error::invalid_operation("Renderer is not initialized."))?;
        let device_context = self
            .device_context
            .as_ref()
            .ok_or(Error::invalid_operation("Device is not set."))?;
        let rendering = unsafe { &*device_context.rendering.get() }
            .as_ref()
            .ok_or(Error::invalid_operation("Device is not set."))?;
        Ok(Box::new(rendering.create_graphics_pipeline(
            instance,
            device_context,
            shaders,
            options,
            self.id,
        )?))
    }

    fn destroy_graphics_pipeline(&self, pipeline: &mut dyn RendererGraphicsPipeline) -> Result<()> {
        let pipeline = downcast_mut::<VulkanGraphicsPipeline>(pipeline)?;
        if pipeline.renderer_id != self.id {
            return Err(Error::invalid_argument(
                "Cannot destroy a graphics pipeline created by another renderer or old device.",
            ));
        }
        if !pipeline.is_allocated() {
            return Err(Error::invalid_argument(
                "Graphics pipeline has already been destroyed.",
            ));
        }
        let device_context = self
            .device_context
            .as_ref()
            .ok_or(Error::invalid_operation("Device is not set."))?;
        let rendering = unsafe { &*device_context.rendering.get() }
            .as_ref()
            .ok_or(Error::invalid_operation("Device is not set."))?;
        rendering.destroy_graphics_pipeline(&device_context.logical_device, pipeline)
    }

    fn record_graphics_command(
        &self,
        target_canvas: Option<&mut dyn RendererCanvas>,
        pipeline: &mut dyn RendererGraphicsPipeline,
        binding_sets: &[&[ResourceBinding<'_>]],
        args: &GraphicsCommandArgs<'_>,
        wait_semaphores: &[&dyn RendererSemaphore],
        signal_semaphores: &[&dyn RendererSemaphore],
    ) -> Result<()> {
        self.frame_only(function!())?;

        let pipeline = downcast_mut::<VulkanGraphicsPipeline>(pipeline)?;
        if pipeline.renderer_id != self.id {
            return Err(Error::invalid_argument(
                "Cannot record a graphics command with a pipeline created by another renderer or old device.",
            ));
        }
        if !pipeline.is_allocated() {
            return Err(Error::invalid_argument(
                "Cannot record a graphics command with a destroyed pipeline.",
            ));
        }

        let device_context = self
            .device_context
            .as_ref()
            .ok_or(Error::invalid_operation("Device is not set."))?;
        let rendering = unsafe { &*device_context.rendering.get() }
            .as_ref()
            .ok_or(Error::invalid_operation("Device is not set."))?;
        let graphics_queue_context = &device_context.graphics_queue_context;
        let thread_context_index = Self::thread_context_index()?;
        let mut current_frame = unsafe {
            &mut *graphics_queue_context.frames[device_context.current_frame_index.get()]
                .base
                .thread_contexts[thread_context_index]
                .get()
        };
        let canvas: &dyn VulkanCanvas = match target_canvas {
            Some(canvas) => vulkan_canvas_mut(canvas)?,
            None => unsafe { &*device_context.display_canvas.get() }
                .as_ref()
                .ok_or(Error::invalid_operation("Device is not set."))?,
        };
        if canvas.renderer_id() != self.id {
            return Err(Error::invalid_argument(
                "Cannot record a graphics command into a canvas created by another renderer or old device.",
            ));
        }
        if pipeline.depth_only != canvas.depth_only()
            || (!pipeline.depth_only
                && !pipeline.color_formats.iter().eq(canvas
                    .render_target()
                    .0
                    .iter()
                    .map(|texture| &texture.texture_options.format)))
        {
            return Err(Error::invalid_argument(
                "The pipeline is incompatible with the target canvas.",
            ));
        }

        self.use_semaphores(current_frame, wait_semaphores, signal_semaphores)?;
        current_frame.base.debug_label |= Self::begin_labels(
            self.debugger.as_deref(),
            current_frame.base.command_buffer(),
        )?;

        Self::begin_canvas_rendering(
            &device_context.logical_device,
            rendering.as_ref(),
            unsafe { &*device_context.swapchain_context.get() }.format,
            &self.settings,
            current_frame,
            canvas,
            device_context.sampling_stages,
        )?;
        unsafe {
            if current_frame.bound_pipeline != Some(pipeline.pipeline) {
                device_context.logical_device.cmd_bind_pipeline(
                    current_frame.base.command_buffer(),
                    PipelineBindPoint::GRAPHICS,
                    pipeline.pipeline,
                );
                current_frame.bound_pipeline = Some(pipeline.pipeline);
            }
            let mapped_range = Self::create_graphics_resource_sets(
                &device_context.logical_device,
                graphics_queue_context,
                device_context.current_frame_index.get(),
                pipeline,
                binding_sets,
            )?;
            current_frame = &mut *graphics_queue_context.frames
                [device_context.current_frame_index.get()]
            .base
            .thread_contexts[thread_context_index]
                .get();
            if !mapped_range.is_empty() {
                device_context.logical_device.cmd_bind_descriptor_sets(
                    current_frame.base.command_buffer(),
                    PipelineBindPoint::GRAPHICS,
                    pipeline.layout,
                    0,
                    &pipeline.descriptor_set_cache.descriptor_sets[mapped_range],
                    &[],
                );
            }
        }
        match (args, pipeline.mesh_stage) {
            (
                &GraphicsCommandArgs::VertexArgs {
                    index_buffer,
                    vertex_bindings,
                    draw_count,
                    instance_count,
                },
                None,
            ) => self.record_vertex_draw(
                &device_context.logical_device,
                current_frame.base.command_buffer(),
                index_buffer,
                vertex_bindings,
                draw_count,
                instance_count,
            )?,
            (&GraphicsCommandArgs::MeshArgs { group_count }, Some(mesh_stage)) => {
                Self::record_mesh_draw(
                    device_context,
                    current_frame.base.command_buffer(),
                    mesh_stage,
                    group_count,
                )?
            }
            (GraphicsCommandArgs::VertexArgs { .. }, Some(_)) => {
                return Err(Error::invalid_argument(
                    "Cannot record a graphics command with vertex arguments using a mesh pipeline.",
                ));
            }
            (GraphicsCommandArgs::MeshArgs { .. }, None) => {
                return Err(Error::invalid_argument(
                    "Cannot record a graphics command with mesh arguments using a vertex pipeline.",
                ));
            }
        }

        current_frame.base.command_batch_mut().recorded = true;
        if !signal_semaphores.is_empty() {
            self.next_command_batch(current_frame)?;
        }
        Ok(())
    }

    fn create_canvas(&self, options: &CanvasOptions) -> Result<Box<dyn RendererCanvas>> {
        self.frame_only(function!())?;
        Ok(self.create_vulkan_canvas(options)?)
    }

    fn destroy_canvas(&self, canvas: &mut dyn RendererCanvas) -> Result<()> {
        let canvas = vulkan_canvas_mut(canvas)?;
        if canvas.renderer_id() != self.id {
            return Err(Error::invalid_argument(
                "Cannot destroy a canvas created by another renderer or old device.",
            ));
        }
        if !canvas.is_allocated() {
            return Err(Error::invalid_argument(
                "Canvas has already been destroyed.",
            ));
        }
        let device_context = self
            .device_context
            .as_ref()
            .ok_or(Error::invalid_operation("Device is not set."))?;
        canvas.destroy(device_context);
        Ok(())
    }

    fn begin_frame(&self) -> Result<()> {
        let is_in_main_thread = self.is_in_main_thread();
        let device_context = self
            .device_context
            .as_ref()
            .ok_or(Error::invalid_operation("Device is not set."))?;
        let thread_context_index = Self::thread_context_index()?;

        if is_in_main_thread {
            if let Some(max_fps) = self.settings.max_fps {
                const SPIN_DURATION: Duration = Duration::from_millis(1);
                let frame_duration = Duration::from_secs(1) / max_fps;
                let now = Instant::now();
                device_context.next_frame_deadline.set(
                    match device_context.next_frame_deadline.get() {
                        Some(deadline) if deadline > now => {
                            if let Some(sleep_duration) =
                                (deadline - now).checked_sub(SPIN_DURATION)
                            {
                                std::thread::sleep(sleep_duration);
                            }
                            while Instant::now() < deadline {
                                std::hint::spin_loop();
                            }
                            Some(deadline + frame_duration)
                        }
                        _ => Some(now + frame_duration),
                    },
                );
            }

            // Wait for current frame to finish.
            fn wait_frame_sync<Frame: VulkanFrame>(
                logical_device: &ash::Device,
                queue_context: &QueueContext<Frame>,
                frame_index: usize,
            ) -> Result<()> {
                let frame_sync = unsafe { &mut *queue_context.frame_sync.get() }
                    .as_mut()
                    .ok_or(Error::invalid_operation("Device is not set."))?;
                frame_sync.wait(logical_device, frame_index)
            }
            wait_frame_sync(
                &device_context.logical_device,
                &device_context.graphics_queue_context,
                device_context.current_frame_index.get(),
            )?;
            wait_frame_sync(
                &device_context.logical_device,
                &device_context.transfer_queue_context,
                device_context.current_frame_index.get(),
            )?;
            if let Some(compute_queue_context) = &device_context.compute_queue_context {
                wait_frame_sync(
                    &device_context.logical_device,
                    compute_queue_context,
                    device_context.current_frame_index.get(),
                )?;
            }

            self.acquire_swapchain_image()?;
        } else {
            // The worker thread might be one frame ahead of the main thread. Wait for main to
            // consume the previous frame, releasing the index lock while waiting so main can
            // finish. Reacquiring the lock ensures `current_frame_index` has also been updated
            // before we wait for main to begin the next frame.
            let mut _mutex_guard = device_context.current_frame_index_sync.lock()?;
            let (state_mutex, cv) = &device_context.graphics_queue_context.frames
                [device_context.current_frame_index.get()]
            .base
            .sync_states[thread_context_index];
            let mut state = state_mutex.lock()?;
            if *state == FrameState::Finished {
                drop(_mutex_guard);
                while *state == FrameState::Finished {
                    state = cv.wait(state)?;
                }
                drop(state);
                _mutex_guard = device_context.current_frame_index_sync.lock()?;
            }

            // Wait for the main thread to begin the current frame before we can start recording
            // commands.
            fn wait_main_thread_begin_current_frame<Frame: VulkanFrame>(
                queue_context: &QueueContext<Frame>,
                frame_index: usize,
            ) -> Result<()> {
                let (state_mutex, cv) = &queue_context.frames[frame_index].base().sync_states
                    [main_thread_context_index()];
                let mut state = state_mutex.lock()?;
                while *state != FrameState::Started {
                    state = cv.wait(state)?;
                }
                Ok(())
            }
            wait_main_thread_begin_current_frame(
                &device_context.graphics_queue_context,
                device_context.current_frame_index.get(),
            )?;
            wait_main_thread_begin_current_frame(
                &device_context.transfer_queue_context,
                device_context.current_frame_index.get(),
            )?;
            if let Some(compute_queue_context) = &device_context.compute_queue_context {
                wait_main_thread_begin_current_frame(
                    compute_queue_context,
                    device_context.current_frame_index.get(),
                )?;
            }
        }

        // Begin commands and rendering.
        fn begin_queue<Frame: VulkanFrame>(
            logical_device: &ash::Device,
            vma_allocator: &vk_mem::Allocator,
            queue_context: &QueueContext<Frame>,
            frame_index: usize,
            thread_context_index: usize,
        ) -> Result<()> {
            let (state_mutex, _) =
                &queue_context.frames[frame_index].base().sync_states[thread_context_index];
            if *state_mutex.lock()? != FrameState::Idle {
                return Err(Error::invalid_operation(
                    "Invalid frame state, did you forget to call `end_frame`?",
                ));
            }
            let current_frame = unsafe {
                &mut *queue_context.frames[frame_index].base().thread_contexts[thread_context_index]
                    .get()
            };
            unsafe {
                logical_device.reset_command_pool(
                    current_frame.base().command_pool,
                    ash::vk::CommandPoolResetFlags::empty(),
                )?;
                if let Some(current_frame) =
                    <dyn Any>::downcast_mut::<TransferThreadContext>(current_frame)
                {
                    for transfer_buffer in &mut current_frame.transfer_buffers {
                        vma_allocator.destroy_buffer(
                            transfer_buffer.buffer,
                            &mut transfer_buffer.vma_allocation,
                        )
                    }
                    current_frame.transfer_buffers.clear();
                }
            }
            let base = current_frame.base_mut();
            for command_batch in &mut base.command_batches[..=base.command_batch_index] {
                command_batch.reset_semaphores();
            }
            base.command_batch_index = 0;
            VulkanRenderer::begin_command_batch(logical_device, current_frame)
        }
        begin_queue(
            &device_context.logical_device,
            &device_context.vma_allocator,
            &device_context.graphics_queue_context,
            device_context.current_frame_index.get(),
            thread_context_index,
        )?;
        begin_queue(
            &device_context.logical_device,
            &device_context.vma_allocator,
            &device_context.transfer_queue_context,
            device_context.current_frame_index.get(),
            thread_context_index,
        )?;
        if let Some(compute_queue_context) = &device_context.compute_queue_context {
            begin_queue(
                &device_context.logical_device,
                &device_context.vma_allocator,
                compute_queue_context,
                device_context.current_frame_index.get(),
                thread_context_index,
            )?;
        }

        // Create the display canvas before signaling the workers to avoid race conditions.
        if is_in_main_thread && unsafe { &*device_context.display_canvas.get() }.is_none() {
            let extent = unsafe { &*device_context.swapchain_context.get() }.extent;
            let display_canvas: Box<dyn Any> = self.create_vulkan_canvas(&CanvasOptions {
                width: extent.width,
                height: extent.height,
                depth_only: false,
                texture_formats: vec![DISPLAY_TEXTURE_FORMAT],
            })?;
            let Ok(display_canvas) = display_canvas.downcast::<VulkanColorCanvas>() else {
                unreachable!();
            };
            unsafe { *device_context.display_canvas.get() = Some(*display_canvas) };
        }

        // Signal workers to start.
        fn start_queue<Frame: VulkanFrame>(
            queue_context: &QueueContext<Frame>,
            frame_index: usize,
            thread_context_index: usize,
        ) -> Result<()> {
            let (state_mutex, cv) =
                &queue_context.frames[frame_index].base().sync_states[thread_context_index];
            *state_mutex.lock()? = FrameState::Started;
            cv.notify_all();
            Ok(())
        }
        start_queue(
            &device_context.graphics_queue_context,
            device_context.current_frame_index.get(),
            thread_context_index,
        )?;
        start_queue(
            &device_context.transfer_queue_context,
            device_context.current_frame_index.get(),
            thread_context_index,
        )?;
        if let Some(compute_queue_context) = &device_context.compute_queue_context {
            start_queue(
                compute_queue_context,
                device_context.current_frame_index.get(),
                thread_context_index,
            )?;
        }

        Ok(())
    }

    fn end_frame(&self) -> Result<()> {
        let is_in_main_thread = self.is_in_main_thread();
        let debugger = self.debugger.as_deref();
        let device_context = self
            .device_context
            .as_ref()
            .ok_or(Error::invalid_operation("Device is not set."))?;
        let thread_context_index = Self::thread_context_index()?;
        let swapchain_context = unsafe { &*device_context.swapchain_context.get() };
        let image_index = swapchain_context.current_image_index;
        let rendering = unsafe { &*device_context.rendering.get() }
            .as_ref()
            .ok_or(Error::invalid_operation("Device is not set."))?;

        let _mutex_guard = match is_in_main_thread {
            true => Some(device_context.current_frame_index_sync.lock()?),
            false => None,
        };

        let mut present = false;
        fn end_queue<Frame: VulkanFrame>(
            logical_device: &ash::Device,
            rendering: &dyn VulkanRendering,
            display_canvas: Option<&VulkanColorCanvas>,
            swapchain_images: &[ash::vk::Image],
            image_index: usize,
            layer_count: u32,
            sampling_stages: ash::vk::PipelineStageFlags,
            is_in_main_thread: bool,
            queue_context: &QueueContext<Frame>,
            frame_index: usize,
            thread_context_index: usize,
            present: &mut bool,
            debugger: Option<&Debugger>,
        ) -> Result<()> {
            let (state_mutex, cv) =
                &queue_context.frames[frame_index].base().sync_states[thread_context_index];
            if *state_mutex.lock()? != FrameState::Started {
                return Err(Error::invalid_operation(
                    "Cannot end a frame that hasn't started yet.",
                ));
            }
            let current_frame = unsafe {
                &mut *queue_context.frames[frame_index].base().thread_contexts[thread_context_index]
                    .get()
            };
            unsafe {
                let base = current_frame.base_mut();
                if base.debug_label {
                    let _ = VulkanRenderer::end_labels(debugger, base.command_buffer())?;
                    base.debug_label = false;
                }
                if let Some(current_frame) =
                    <dyn Any>::downcast_mut::<GraphicsThreadContext>(current_frame)
                {
                    VulkanRenderer::end_rendering(
                        logical_device,
                        rendering,
                        current_frame,
                        layer_count,
                        sampling_stages,
                    )?;
                    if is_in_main_thread {
                        let display_canvas =
                            display_canvas.ok_or(Error::invalid_operation("Device is not set."))?;
                        VulkanRenderer::copy_display_canvas(
                            logical_device,
                            current_frame.base.command_buffer(),
                            display_canvas,
                            swapchain_images[image_index],
                            layer_count,
                            sampling_stages,
                        );
                        current_frame.base.command_batch_mut().recorded = true;
                        *present = true;
                    }
                }
                logical_device.end_command_buffer(current_frame.base().command_buffer())?;
            }
            *state_mutex.lock()? = FrameState::Finished;
            cv.notify_one();
            Ok(())
        }
        end_queue(
            &device_context.logical_device,
            rendering.as_ref(),
            unsafe { &*device_context.display_canvas.get() }.as_ref(),
            &swapchain_context.images,
            image_index,
            self.settings.array_layer_count(),
            device_context.sampling_stages,
            is_in_main_thread,
            &device_context.graphics_queue_context,
            device_context.current_frame_index.get(),
            thread_context_index,
            &mut present,
            debugger,
        )?;
        end_queue(
            &device_context.logical_device,
            rendering.as_ref(),
            unsafe { &*device_context.display_canvas.get() }.as_ref(),
            &swapchain_context.images,
            image_index,
            self.settings.array_layer_count(),
            device_context.sampling_stages,
            is_in_main_thread,
            &device_context.transfer_queue_context,
            device_context.current_frame_index.get(),
            thread_context_index,
            &mut present,
            debugger,
        )?;
        if let Some(compute_queue_context) = &device_context.compute_queue_context {
            end_queue(
                &device_context.logical_device,
                rendering.as_ref(),
                unsafe { &*device_context.display_canvas.get() }.as_ref(),
                &swapchain_context.images,
                image_index,
                self.settings.array_layer_count(),
                device_context.sampling_stages,
                is_in_main_thread,
                compute_queue_context,
                device_context.current_frame_index.get(),
                thread_context_index,
                &mut present,
                debugger,
            )?;
        }
        Self::validate_labels(debugger)?;

        if is_in_main_thread {
            let swapchain_context = unsafe { &mut *device_context.swapchain_context.get() };
            let image_available_semaphore =
                swapchain_context.semaphores[swapchain_context.image_avaliable_semaphore_index].0;
            let render_finished_semaphore =
                swapchain_context.semaphores[swapchain_context.current_image_index].1;

            let mut graphics_batches = Vec::new();
            let mut transfer_batches = Vec::new();
            let mut compute_batches = Vec::new();
            let mut present_batch = None;
            let masks = device_context.thread_context_masks.lock()?;
            for thread_context_index in 0..super::thread_context::thread_context_count() {
                if !is_thread_context_active(thread_context_index, &masks) {
                    continue;
                }

                fn finish_thread<Frame: VulkanFrame>(
                    queue_context: &QueueContext<Frame>,
                    frame_index: usize,
                    thread_context_index: usize,
                ) -> Result<&[CommandBatch]> {
                    // Wait for the worker thread to signal the frame is finished.
                    let (state_mutex, cv) =
                        &queue_context.frames[frame_index].base().sync_states[thread_context_index];
                    let mut state = state_mutex.lock()?;
                    if *state == FrameState::Idle {
                        return Err(Error::invalid_operation(
                            "Invalid frame state, did you forget to call `begin_frame`?",
                        ));
                    }
                    while *state != FrameState::Finished {
                        state = cv.wait(state)?;
                    }
                    *state = FrameState::Idle;
                    cv.notify_one();

                    let current_frame = unsafe {
                        &*queue_context.frames[frame_index].base().thread_contexts
                            [thread_context_index]
                            .get()
                    }
                    .base();
                    Ok(&current_frame.command_batches[..=current_frame.command_batch_index])
                }
                let mut batches = finish_thread(
                    &device_context.graphics_queue_context,
                    device_context.current_frame_index.get(),
                    thread_context_index,
                )?;
                if thread_context_index == main_thread_context_index() {
                    // The last batch of the main thread copies the display canvas to the swapchain.
                    present_batch = batches.split_off_last();
                }
                graphics_batches.push((QueueType::Graphics, batches));
                transfer_batches.push((
                    QueueType::Transfer,
                    finish_thread(
                        &device_context.transfer_queue_context,
                        device_context.current_frame_index.get(),
                        thread_context_index,
                    )?,
                ));
                if let Some(compute_queue_context) = &device_context.compute_queue_context {
                    compute_batches.push((
                        QueueType::Compute,
                        finish_thread(
                            compute_queue_context,
                            device_context.current_frame_index.get(),
                            thread_context_index,
                        )?,
                    ));
                }
            }

            let transfer_semaphore = device_context.transfer_queue_context.frames
                [device_context.current_frame_index.get()]
            .semaphore;
            let present_batch =
                present_batch.ok_or(Error::invalid_operation("Device is not set."))?;
            let mut thread_batches = transfer_batches;
            thread_batches.append(&mut graphics_batches);
            thread_batches.append(&mut compute_batches);
            let mut submissions = create_submissions(
                &thread_batches,
                present_batch,
                transfer_semaphore.is_some(),
                debugger,
            );

            if let Some(transfer_semaphore) = transfer_semaphore
                && let Some(submission) = submissions
                    .iter_mut()
                    .rfind(|submission| submission.queue_type() == QueueType::Transfer)
            {
                submission.add_signal_semaphore(transfer_semaphore);
                if let Some(submission) = submissions
                    .iter_mut()
                    .find(|submission| submission.queue_type() == QueueType::Graphics)
                {
                    submission.add_wait_semaphore(
                        transfer_semaphore,
                        ash::vk::PipelineStageFlags::ALL_COMMANDS,
                    );
                }
            }
            if present
                && let Some(submission) = submissions
                    .iter_mut()
                    .rfind(|submission| submission.queue_type() == QueueType::Graphics)
            {
                submission.add_wait_semaphore(
                    image_available_semaphore,
                    ash::vk::PipelineStageFlags::TRANSFER,
                );
                submission.add_signal_semaphore(render_finished_semaphore);
            }

            fn submit<Frame: VulkanFrame>(
                logical_device: &ash::Device,
                queue_context: &QueueContext<Frame>,
                frame_index: usize,
                submissions: &[Submission],
                is_last: bool,
            ) -> Result<()> {
                let submit_infos = submissions
                    .iter()
                    .map(|submission| {
                        SubmitInfo::default()
                            .command_buffers(submission.command_buffers())
                            .wait_semaphores(submission.wait_semaphores())
                            .wait_dst_stage_mask(submission.wait_stages())
                            .signal_semaphores(submission.signal_semaphores())
                    })
                    .collect::<Vec<_>>();
                if !is_last {
                    unsafe {
                        logical_device.queue_submit(
                            queue_context.queue,
                            &submit_infos,
                            ash::vk::Fence::null(),
                        )?;
                    }
                    return Ok(());
                }
                // The frame is finished when the last submission of each queue is finished.
                let frame_sync = unsafe { &mut *queue_context.frame_sync.get() }
                    .as_mut()
                    .ok_or(Error::invalid_operation("Device is not set."))?;
                frame_sync.submit(
                    logical_device,
                    frame_index,
                    queue_context.queue,
                    &submit_infos,
                )
            }
            let mut remaining = submissions.as_slice();
            for submissions in submissions.chunk_by(|a, b| a.queue_type() == b.queue_type()) {
                let queue_type = submissions[0].queue_type();
                remaining = &remaining[submissions.len()..];
                let is_last = !remaining
                    .iter()
                    .any(|submission| submission.queue_type() == queue_type);
                match queue_type {
                    QueueType::Transfer => submit(
                        &device_context.logical_device,
                        &device_context.transfer_queue_context,
                        device_context.current_frame_index.get(),
                        submissions,
                        is_last,
                    )?,
                    QueueType::Graphics => submit(
                        &device_context.logical_device,
                        &device_context.graphics_queue_context,
                        device_context.current_frame_index.get(),
                        submissions,
                        is_last,
                    )?,
                    QueueType::Compute => submit(
                        &device_context.logical_device,
                        device_context
                            .compute_queue_context
                            .as_ref()
                            .ok_or(Error::invalid_operation("Device is not set."))?,
                        device_context.current_frame_index.get(),
                        submissions,
                        is_last,
                    )?,
                }
            }

            if present {
                let wait_semaphores = [swapchain_context.semaphores[image_index].1];
                let swapchains = [swapchain_context.swapchain];
                let image_indices = [image_index as u32];
                let present_info = ash::vk::PresentInfoKHR::default()
                    .wait_semaphores(&wait_semaphores)
                    .swapchains(&swapchains)
                    .image_indices(&image_indices);
                let result = unsafe {
                    swapchain_context
                        .loader
                        .queue_present(device_context.graphics_queue_context.queue, &present_info)
                };
                match result {
                    Ok(suboptimal) => swapchain_context.invalidated |= suboptimal,
                    Err(ash::vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                        swapchain_context.invalidated = true
                    }
                    Err(error) => return Err(error.into()),
                }
                swapchain_context.image_avaliable_semaphore_index = SwapchainContext::INVALID_INDEX;
            }

            device_context.current_frame_index.set(
                (device_context.current_frame_index.get() + 1) % self.settings.frames_in_flight,
            );
        }

        Ok(())
    }

    fn wait_idle(&self) -> Result<()> {
        self.main_thread_only(function!())?;
        let device_context = self
            .device_context
            .as_ref()
            .ok_or(Error::invalid_operation("Device is not set."))?;

        unsafe {
            device_context.logical_device.device_wait_idle()?;
        }
        Ok(())
    }

    fn clear(&self, target_canvas: Option<&mut dyn RendererCanvas>, color: [f32; 3]) -> Result<()> {
        self.frame_only(function!())?;

        let device_context = self
            .device_context
            .as_ref()
            .ok_or(Error::invalid_operation("Device is not set."))?;
        let rendering = unsafe { &*device_context.rendering.get() }
            .as_ref()
            .ok_or(Error::invalid_operation("Device is not set."))?;
        let thread_context_index = Self::thread_context_index()?;
        let current_frame = unsafe {
            &mut *device_context.graphics_queue_context.frames
                [device_context.current_frame_index.get()]
            .base
            .thread_contexts[thread_context_index]
                .get()
        };

        current_frame.base.debug_label |= Self::begin_labels(
            self.debugger.as_deref(),
            current_frame.base.command_buffer(),
        )?;

        let canvas: &dyn VulkanCanvas = match target_canvas {
            Some(canvas) => vulkan_canvas_mut(canvas)?,
            None => unsafe { &*device_context.display_canvas.get() }
                .as_ref()
                .ok_or(Error::invalid_operation("Device is not set."))?,
        };
        if canvas.renderer_id() != self.id {
            return Err(Error::invalid_argument(
                "Cannot clear a canvas created by another renderer or old device.",
            ));
        }
        Self::begin_canvas_rendering(
            &device_context.logical_device,
            rendering.as_ref(),
            unsafe { &*device_context.swapchain_context.get() }.format,
            &self.settings,
            current_frame,
            canvas,
            device_context.sampling_stages,
        )?;

        let depth_clear_attachment = ash::vk::ClearAttachment::default()
            .aspect_mask(ash::vk::ImageAspectFlags::DEPTH)
            .clear_value(ash::vk::ClearValue {
                depth_stencil: ash::vk::ClearDepthStencilValue {
                    depth: 1.0,
                    stencil: 0,
                },
            });
        let clear_rect = ash::vk::ClearRect::default()
            .rect(ash::vk::Rect2D {
                offset: ash::vk::Offset2D { x: 0, y: 0 },
                extent: ash::vk::Extent2D {
                    width: canvas.width(),
                    height: canvas.height(),
                },
            })
            .base_array_layer(0)
            .layer_count(canvas.layer_count());
        unsafe {
            if !canvas.depth_only() {
                for index in 0..canvas.render_target().0.len() as u32 {
                    device_context.logical_device.cmd_clear_attachments(
                        current_frame.base.command_buffer(),
                        std::slice::from_ref(
                            &ash::vk::ClearAttachment::default()
                                .aspect_mask(ash::vk::ImageAspectFlags::COLOR)
                                .color_attachment(index)
                                .clear_value(ash::vk::ClearValue {
                                    color: ash::vk::ClearColorValue {
                                        float32: [color[0], color[1], color[2], 1.0],
                                    },
                                }),
                        ),
                        std::slice::from_ref(&clear_rect),
                    );
                }
            }
            device_context.logical_device.cmd_clear_attachments(
                current_frame.base.command_buffer(),
                std::slice::from_ref(&depth_clear_attachment),
                std::slice::from_ref(&clear_rect),
            );
        }

        current_frame.base.command_batch_mut().recorded = true;
        Ok(())
    }
}

impl VulkanRenderer {
    fn acquire_instance() -> Result<()> {
        Self::instance_exists()
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .map(|_| ())
            .map_err(|_| Error::invalid_operation("Only one renderer can exist at a time."))
    }

    fn release_instance() {
        Self::instance_exists().store(false, Ordering::Release);
    }

    fn instance_exists() -> &'static AtomicBool {
        static INSTANCE_EXISTS: AtomicBool = AtomicBool::new(false);
        &INSTANCE_EXISTS
    }
}

impl Drop for VulkanRenderer {
    fn drop(&mut self) {
        if let Err(e) = self.uninitialize() {
            eprintln!("Failed to uninitialize renderer on drop: {e}");
            std::process::abort();
        }
        Self::release_instance();
    }
}
