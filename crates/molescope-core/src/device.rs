use crate::types::{vk_nv_lss, DeviceInfo};
use ash::khr;
use ash::vk;
use std::collections::HashSet;
use std::ffi::{CStr, CString};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum GpuError {
    #[error("Failed to load Vulkan library: {0}")]
    Load(#[from] ash::LoadingError),
    #[error("Vulkan API error: {0}")]
    Vk(#[from] vk::Result),
    #[error("No suitable Vulkan GPU with ray-query support found")]
    NoDevice,
    #[error("No suitable memory type found for allocation")]
    NoMemoryType,
    #[error("Engine error: {0}")]
    Other(String),
}

pub struct GpuContext {
    pub _entry: ash::Entry,
    pub instance: ash::Instance,
    pub physical_device: vk::PhysicalDevice,
    pub device: ash::Device,
    pub compute_queue: vk::Queue,
    pub compute_queue_family: u32,
    pub command_pool: vk::CommandPool,
    pub accel_fn: khr::acceleration_structure::Device,
    pub memory_properties: vk::PhysicalDeviceMemoryProperties,
    pub accel_props: vk::PhysicalDeviceAccelerationStructurePropertiesKHR<'static>,
    pub info: DeviceInfo,
}

impl GpuContext {
    pub fn new() -> Result<Self, GpuError> {
        let entry = unsafe { ash::Entry::load()? };

        let app_name = CString::new("molescope").unwrap();
        let engine_name = CString::new("molescope-core").unwrap();
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .application_version(vk::make_api_version(0, 0, 1, 0))
            .engine_name(&engine_name)
            .engine_version(vk::make_api_version(0, 0, 1, 0))
            .api_version(vk::make_api_version(0, 1, 4, 0));

        let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        let instance = unsafe { entry.create_instance(&create_info, None)? };

        let physical_devices = unsafe { instance.enumerate_physical_devices()? };

        // Pick best discrete GPU with compute + acceleration_structure + ray_query.
        let mut chosen: Option<(vk::PhysicalDevice, u32, HashSet<String>, DeviceInfo, vk::PhysicalDeviceAccelerationStructurePropertiesKHR<'static>)> = None;

        for pd in physical_devices {
            let props = unsafe { instance.get_physical_device_properties(pd) };
            let ext_props = unsafe { instance.enumerate_device_extension_properties(pd)? };
            let exts: HashSet<String> = ext_props
                .iter()
                .map(|e| unsafe { CStr::from_ptr(e.extension_name.as_ptr()) }.to_string_lossy().into_owned())
                .collect();

            let has_ray_query = exts.contains("VK_KHR_ray_query");
            let has_accel = exts.contains("VK_KHR_acceleration_structure");
            if !has_ray_query || !has_accel {
                continue;
            }

            let queue_families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
            let compute_family = queue_families
                .iter()
                .enumerate()
                .find(|(_, q)| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
                .map(|(i, _)| i as u32);
            let Some(qf) = compute_family else { continue };

            // Query Blackwell LSS feature support
            let mut lss_feats = vk_nv_lss::PhysicalDeviceRayTracingLinearSweptSpheresFeaturesNV::default();
            let mut features2 = vk::PhysicalDeviceFeatures2::default();
            if exts.contains("VK_NV_ray_tracing_linear_swept_spheres") {
                features2.p_next = (&mut lss_feats as *mut _) as *mut std::ffi::c_void;
            }
            unsafe { instance.get_physical_device_features2(pd, &mut features2) };

            let mut accel_props = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
            let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut accel_props);
            unsafe { instance.get_physical_device_properties2(pd, &mut props2) };
            // Clear p_next before moving out so it's safely 'static
            accel_props.p_next = std::ptr::null_mut();

            let mem_props = unsafe { instance.get_physical_device_memory_properties(pd) };
            let vram_bytes: u64 = mem_props.memory_heaps[..mem_props.memory_heap_count as usize]
                .iter()
                .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
                .map(|h| h.size)
                .sum();

            let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            let api_v = props.api_version;
            let api_version = format!(
                "{}.{}.{}",
                vk::api_version_major(api_v),
                vk::api_version_minor(api_v),
                vk::api_version_patch(api_v)
            );

            let info = DeviceInfo {
                name,
                api_version,
                vram_mb: vram_bytes / (1024 * 1024),
                has_ray_query,
                has_accel_struct: has_accel,
                has_blackwell_spheres: lss_feats.spheres == vk::TRUE,
                has_invocation_reorder: exts.contains("VK_NV_ray_tracing_invocation_reorder"),
                has_cooperative_matrix: exts.contains("VK_KHR_cooperative_matrix"),
                timestamp_period_ns: props.limits.timestamp_period,
            };

            let is_discrete = props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
            if chosen.is_none() || is_discrete {
                chosen = Some((pd, qf, exts, info, accel_props));
                if is_discrete {
                    break;
                }
            }
        }

        let (physical_device, compute_queue_family, exts, info, accel_props) =
            chosen.ok_or(GpuError::NoDevice)?;

        let mut ext_names: Vec<*const i8> = vec![
            khr::acceleration_structure::NAME.as_ptr(),
            khr::deferred_host_operations::NAME.as_ptr(),
            khr::ray_query::NAME.as_ptr(),
        ];
        if info.has_blackwell_spheres {
            ext_names.push(vk_nv_lss::extension_name_ptr());
        }
        if exts.contains("VK_KHR_spirv_1_4") {
            ext_names.push(khr::spirv_1_4::NAME.as_ptr());
        }

        let queue_priorities = [1.0f32];
        let queue_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(compute_queue_family)
            .queue_priorities(&queue_priorities)];

        let mut features12 = vk::PhysicalDeviceVulkan12Features::default()
            .buffer_device_address(true)
            .scalar_block_layout(true)
            .shader_int8(true)
            .storage_buffer8_bit_access(true);
        let mut features13 = vk::PhysicalDeviceVulkan13Features::default()
            .synchronization2(true)
            .maintenance4(true);
        let mut accel_features =
            vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default()
                .acceleration_structure(true);
        let mut rq_features = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);
        let mut lss_features = vk_nv_lss::PhysicalDeviceRayTracingLinearSweptSpheresFeaturesNV {
            spheres: if info.has_blackwell_spheres { vk::TRUE } else { vk::FALSE },
            linear_swept_spheres: if info.has_blackwell_spheres { vk::TRUE } else { vk::FALSE },
            ..Default::default()
        };

        let features_base = vk::PhysicalDeviceFeatures::default().shader_int64(true);
        if info.has_blackwell_spheres {
            rq_features.p_next = (&mut lss_features as *mut _) as *mut std::ffi::c_void;
        }
        accel_features.p_next = (&mut rq_features as *mut _) as *mut std::ffi::c_void;
        features13.p_next = (&mut accel_features as *mut _) as *mut std::ffi::c_void;
        features12.p_next = (&mut features13 as *mut _) as *mut std::ffi::c_void;
        let mut features2 = vk::PhysicalDeviceFeatures2::default().features(features_base);
        features2.p_next = (&mut features12 as *mut _) as *mut std::ffi::c_void;

        let device_create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_info)
            .enabled_extension_names(&ext_names)
            .push_next(&mut features2);

        let device = unsafe { instance.create_device(physical_device, &device_create_info, None)? };
        let compute_queue = unsafe { device.get_device_queue(compute_queue_family, 0) };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(compute_queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let command_pool = unsafe { device.create_command_pool(&pool_info, None)? };

        let accel_fn = khr::acceleration_structure::Device::new(&instance, &device);
        let memory_properties = unsafe { instance.get_physical_device_memory_properties(physical_device) };

        Ok(Self {
            _entry: entry,
            instance,
            physical_device,
            device,
            compute_queue,
            compute_queue_family,
            command_pool,
            accel_fn,
            memory_properties,
            accel_props,
            info,
        })
    }

    pub fn find_memory_type(
        &self,
        type_filter: u32,
        properties: vk::MemoryPropertyFlags,
    ) -> Result<u32, GpuError> {
        for i in 0..self.memory_properties.memory_type_count {
            let mem_type = self.memory_properties.memory_types[i as usize];
            if (type_filter & (1 << i)) != 0 && mem_type.property_flags.contains(properties) {
                return Ok(i);
            }
        }
        Err(GpuError::NoMemoryType)
    }

    /// Execute a one-shot command buffer synchronously and return optional GPU elapsed time in ms.
    pub fn submit_and_wait<F>(&self, record: F) -> Result<(), GpuError>
    where
        F: FnOnce(vk::CommandBuffer),
    {
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = unsafe { self.device.allocate_command_buffers(&alloc_info)?[0] };

        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe {
            self.device.begin_command_buffer(cmd, &begin)?;
            record(cmd);
            self.device.end_command_buffer(cmd)?;
        }

        let fence = unsafe { self.device.create_fence(&vk::FenceCreateInfo::default(), None)? };
        let cmds = [cmd];
        let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
        unsafe {
            self.device.queue_submit(self.compute_queue, &submit, fence)?;
            self.device.wait_for_fences(&[fence], true, u64::MAX)?;
            self.device.destroy_fence(fence, None);
            self.device.free_command_buffers(self.command_pool, &cmds);
        }
        Ok(())
    }

    /// Execute a timed command buffer using Vulkan GPU timestamp queries; returns elapsed milliseconds.
    pub fn submit_timed<F>(&self, record: F) -> Result<f64, GpuError>
    where
        F: FnOnce(vk::CommandBuffer),
    {
        let qpool_info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(2);
        let qpool = unsafe { self.device.create_query_pool(&qpool_info, None)? };

        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = unsafe { self.device.allocate_command_buffers(&alloc_info)?[0] };

        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe {
            self.device.begin_command_buffer(cmd, &begin)?;
            self.device.cmd_reset_query_pool(cmd, qpool, 0, 2);
            self.device.cmd_write_timestamp(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                qpool,
                0,
            );
            record(cmd);
            self.device.cmd_write_timestamp(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                qpool,
                1,
            );
            self.device.end_command_buffer(cmd)?;
        }

        let fence = unsafe { self.device.create_fence(&vk::FenceCreateInfo::default(), None)? };
        let cmds = [cmd];
        let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
        let mut timestamps = [0u64; 2];
        unsafe {
            self.device.queue_submit(self.compute_queue, &submit, fence)?;
            self.device.wait_for_fences(&[fence], true, u64::MAX)?;
            self.device.get_query_pool_results(
                qpool,
                0,
                &mut timestamps,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )?;
            self.device.destroy_fence(fence, None);
            self.device.destroy_query_pool(qpool, None);
            self.device.free_command_buffers(self.command_pool, &cmds);
        }

        let ticks = timestamps[1].saturating_sub(timestamps[0]) as f64;
        let ms = (ticks * self.info.timestamp_period_ns as f64) * 1e-6;
        Ok(ms)
    }
}

impl Drop for GpuContext {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
