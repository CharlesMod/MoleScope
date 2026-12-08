use crate::device::{GpuContext, GpuError};
use ash::vk;
use bytemuck::Pod;

pub struct GpuBuffer {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub size: vk::DeviceSize,
    pub device_address: vk::DeviceAddress,
}

impl GpuBuffer {
    pub fn new(
        ctx: &GpuContext,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
        mem_props: vk::MemoryPropertyFlags,
        needs_device_address: bool,
    ) -> Result<Self, GpuError> {
        let size = size.max(16);
        let usage = if needs_device_address {
            usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
        } else {
            usage
        };

        let buf_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { ctx.device.create_buffer(&buf_info, None)? };
        let req = unsafe { ctx.device.get_buffer_memory_requirements(buffer) };
        let mem_type = ctx.find_memory_type(req.memory_type_bits, mem_props)?;

        let mut flags_info =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        if needs_device_address {
            alloc_info = alloc_info.push_next(&mut flags_info);
        }

        let memory = unsafe { ctx.device.allocate_memory(&alloc_info, None)? };
        unsafe { ctx.device.bind_buffer_memory(buffer, memory, 0)? };

        let device_address = if needs_device_address {
            let addr_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
            unsafe { ctx.device.get_buffer_device_address(&addr_info) }
        } else {
            0
        };

        Ok(Self {
            buffer,
            memory,
            size,
            device_address,
        })
    }

    pub fn new_host_visible<T: Pod>(
        ctx: &GpuContext,
        data: &[T],
        usage: vk::BufferUsageFlags,
        needs_device_address: bool,
    ) -> Result<Self, GpuError> {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let buf = Self::new(
            ctx,
            bytes.len() as vk::DeviceSize,
            usage,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            needs_device_address,
        )?;
        buf.write_bytes(ctx, bytes)?;
        Ok(buf)
    }

    pub fn new_device_local<T: Pod>(
        ctx: &GpuContext,
        data: &[T],
        usage: vk::BufferUsageFlags,
        needs_device_address: bool,
    ) -> Result<Self, GpuError> {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let staging = Self::new_host_visible(ctx, data, vk::BufferUsageFlags::TRANSFER_SRC, false)?;
        let dst = Self::new(
            ctx,
            bytes.len() as vk::DeviceSize,
            usage | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            needs_device_address,
        )?;
        ctx.submit_and_wait(|cmd| {
            let region = [vk::BufferCopy::default().size(bytes.len().max(1) as u64)];
            unsafe {
                ctx.device
                    .cmd_copy_buffer(cmd, staging.buffer, dst.buffer, &region);
            }
        })?;
        staging.destroy(ctx);
        Ok(dst)
    }

    pub fn write_bytes(&self, ctx: &GpuContext, bytes: &[u8]) -> Result<(), GpuError> {
        if bytes.is_empty() {
            return Ok(());
        }
        unsafe {
            let ptr = ctx
                .device
                .map_memory(self.memory, 0, bytes.len() as u64, vk::MemoryMapFlags::empty())?;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr as *mut u8, bytes.len());
            ctx.device.unmap_memory(self.memory);
        }
        Ok(())
    }

    pub fn read_vec<T: Pod>(&self, ctx: &GpuContext, count: usize) -> Result<Vec<T>, GpuError> {
        let byte_len = count * std::mem::size_of::<T>();
        if byte_len == 0 {
            return Ok(Vec::new());
        }
        let staging = Self::new(
            ctx,
            byte_len as u64,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            false,
        )?;
        ctx.submit_and_wait(|cmd| {
            let region = [vk::BufferCopy::default().size(byte_len as u64)];
            unsafe {
                ctx.device
                    .cmd_copy_buffer(cmd, self.buffer, staging.buffer, &region);
            }
        })?;
        let mut out = vec![T::zeroed(); count];
        unsafe {
            let ptr = ctx
                .device
                .map_memory(staging.memory, 0, byte_len as u64, vk::MemoryMapFlags::empty())?;
            std::ptr::copy_nonoverlapping(
                ptr as *const u8,
                bytemuck::cast_slice_mut(&mut out).as_mut_ptr(),
                byte_len,
            );
            ctx.device.unmap_memory(staging.memory);
        }
        staging.destroy(ctx);
        Ok(out)
    }

    pub fn destroy(self, ctx: &GpuContext) {
        unsafe {
            ctx.device.destroy_buffer(self.buffer, None);
            ctx.device.free_memory(self.memory, None);
        }
    }
}
