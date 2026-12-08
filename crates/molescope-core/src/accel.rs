use crate::device::{GpuContext, GpuError};
use crate::memory::GpuBuffer;
use crate::types::{vk_nv_lss, AtomSphere, DomainInstance};
use ash::vk;
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct AabbF32 {
    pub min_x: f32,
    pub min_y: f32,
    pub min_z: f32,
    pub max_x: f32,
    pub max_y: f32,
    pub max_z: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SphereBlasMode {
    /// Portable `VK_KHR_ray_query` with AABB-wrapped spheres (NVIDIA, AMD, Intel).
    PortableAabb,
    /// Blackwell native hardware spheres (`VK_NV_ray_tracing_linear_swept_spheres`).
    BlackwellSpheres,
}

pub struct Blas {
    pub handle: vk::AccelerationStructureKHR,
    pub buffer: GpuBuffer,
    pub device_address: vk::DeviceAddress,
    pub primitive_count: u32,
    pub mode: BlasKind,
    pub atom_offset: u32,
    pub vram_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlasKind {
    SpheresAabb,
    SpheresBlackwell,
    TriangleMesh,
}

impl Blas {
    /// Build a hardware BLAS over sphere primitives (atoms, CG beads, cells, etc.).
    /// `inflated_pad` adds extra radius to each primitive (e.g., ligand radius + interaction cutoff)
    /// so a zero-radius ray hits the exact Minkowski sum!
    pub fn build_spheres(
        ctx: &GpuContext,
        atoms: &[AtomSphere],
        atom_offset: u32,
        inflated_pad: f32,
        mode: SphereBlasMode,
        opaque: bool,
    ) -> Result<Self, GpuError> {
        let count = atoms.len() as u32;
        if count == 0 {
            return Err(GpuError::Other("Cannot build empty BLAS".into()));
        }

        let geom_flags = if opaque {
            vk::GeometryFlagsKHR::OPAQUE
        } else {
            vk::GeometryFlagsKHR::NO_DUPLICATE_ANY_HIT_INVOCATION
        };

        match mode {
            SphereBlasMode::PortableAabb => {
                let aabbs: Vec<AabbF32> = atoms
                    .iter()
                    .map(|a| {
                        let [x, y, z, r] = a.pos_radius;
                        let r_eff = (r + inflated_pad).max(1e-4);
                        AabbF32 {
                            min_x: x - r_eff,
                            min_y: y - r_eff,
                            min_z: z - r_eff,
                            max_x: x + r_eff,
                            max_y: y + r_eff,
                            max_z: z + r_eff,
                        }
                    })
                    .collect();

                let aabb_buf = GpuBuffer::new_device_local(
                    ctx,
                    &aabbs,
                    vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
                    true,
                )?;

                let aabbs_data = vk::AccelerationStructureGeometryAabbsDataKHR::default()
                    .data(vk::DeviceOrHostAddressConstKHR {
                        device_address: aabb_buf.device_address,
                    })
                    .stride(std::mem::size_of::<AabbF32>() as u64);

                let geometry = vk::AccelerationStructureGeometryKHR::default()
                    .geometry_type(vk::GeometryTypeKHR::AABBS)
                    .flags(geom_flags)
                    .geometry(vk::AccelerationStructureGeometryDataKHR { aabbs: aabbs_data });

                let res = build_blas_from_geometry(
                    ctx,
                    &geometry,
                    count,
                    BlasKind::SpheresAabb,
                    atom_offset,
                );
                aabb_buf.destroy(ctx);
                res
            }
            SphereBlasMode::BlackwellSpheres => {
                if !ctx.info.has_blackwell_spheres {
                    return Err(GpuError::Other(
                        "Blackwell hardware spheres (VK_NV_ray_tracing_linear_swept_spheres) not supported on this GPU".into(),
                    ));
                }

                // Upload inflated (x, y, z, r_eff) packed as [f32; 4] (16-byte stride).
                let packed: Vec<[f32; 4]> = atoms
                    .iter()
                    .map(|a| {
                        let [x, y, z, r] = a.pos_radius;
                        [x, y, z, (r + inflated_pad).max(1e-4)]
                    })
                    .collect();

                let sphere_buf = GpuBuffer::new_device_local(
                    ctx,
                    &packed,
                    vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
                    true,
                )?;

                let spheres_data = vk_nv_lss::AccelerationStructureGeometrySpheresDataNV {
                    vertex_format: vk::Format::R32G32B32_SFLOAT,
                    vertex_data: vk::DeviceOrHostAddressConstKHR {
                        device_address: sphere_buf.device_address,
                    },
                    vertex_stride: 16,
                    radius_format: vk::Format::R32_SFLOAT,
                    radius_data: vk::DeviceOrHostAddressConstKHR {
                        device_address: sphere_buf.device_address + 12,
                    },
                    radius_stride: 16,
                    index_type: vk::IndexType::NONE_KHR,
                    index_data: vk::DeviceOrHostAddressConstKHR { device_address: 0 },
                    index_stride: 0,
                    ..Default::default()
                };

                let mut geometry = vk::AccelerationStructureGeometryKHR::default()
                    .geometry_type(vk_nv_lss::GEOMETRY_TYPE_SPHERES_NV)
                    .flags(geom_flags);
                geometry.p_next = (&spheres_data as *const _) as *const std::ffi::c_void;

                let res = build_blas_from_geometry(
                    ctx,
                    &geometry,
                    count,
                    BlasKind::SpheresBlackwell,
                    atom_offset,
                );
                sphere_buf.destroy(ctx);
                res
            }
        }
    }

    /// Build a hardware Triangle Mesh BLAS for larger-scale biological objects
    /// (cryo-ET cristae membranes, cell envelopes, tissue/organ surfaces).
    pub fn build_triangles(
        ctx: &GpuContext,
        vertices: &[[f32; 3]],
        indices: &[u32],
    ) -> Result<Self, GpuError> {
        let tri_count = (indices.len() / 3) as u32;
        if tri_count == 0 || vertices.is_empty() {
            return Err(GpuError::Other("Cannot build empty triangle BLAS".into()));
        }

        let vbuf = GpuBuffer::new_device_local(
            ctx,
            vertices,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
            true,
        )?;
        let ibuf = GpuBuffer::new_device_local(
            ctx,
            indices,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
            true,
        )?;

        let tri_data = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
            .vertex_format(vk::Format::R32G32B32_SFLOAT)
            .vertex_data(vk::DeviceOrHostAddressConstKHR {
                device_address: vbuf.device_address,
            })
            .vertex_stride(12)
            .max_vertex((vertices.len() - 1) as u32)
            .index_type(vk::IndexType::UINT32)
            .index_data(vk::DeviceOrHostAddressConstKHR {
                device_address: ibuf.device_address,
            });

        let geometry = vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
            .flags(vk::GeometryFlagsKHR::OPAQUE)
            .geometry(vk::AccelerationStructureGeometryDataKHR {
                triangles: tri_data,
            });

        let res = build_blas_from_geometry(ctx, &geometry, tri_count, BlasKind::TriangleMesh, 0);
        vbuf.destroy(ctx);
        ibuf.destroy(ctx);
        res
    }

    pub fn destroy(self, ctx: &GpuContext) {
        unsafe {
            ctx.accel_fn.destroy_acceleration_structure(self.handle, None);
        }
        self.buffer.destroy(ctx);
    }
}

fn align_up(value: u64, align: u64) -> u64 {
    let a = align.max(1);
    (value + a - 1) & !(a - 1)
}

fn build_blas_from_geometry(
    ctx: &GpuContext,
    geometry: &vk::AccelerationStructureGeometryKHR,
    primitive_count: u32,
    mode: BlasKind,
    atom_offset: u32,
) -> Result<Blas, GpuError> {
    let geometries = [*geometry];
    let build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
        .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
        .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
        .geometries(&geometries);

    let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
    unsafe {
        ctx.accel_fn.get_acceleration_structure_build_sizes(
            vk::AccelerationStructureBuildTypeKHR::DEVICE,
            &build_info,
            &[primitive_count],
            &mut sizes,
        );
    }

    let as_buf = GpuBuffer::new(
        ctx,
        sizes.acceleration_structure_size,
        vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
        true,
    )?;

    let create_info = vk::AccelerationStructureCreateInfoKHR::default()
        .buffer(as_buf.buffer)
        .size(sizes.acceleration_structure_size)
        .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL);
    let handle = unsafe { ctx.accel_fn.create_acceleration_structure(&create_info, None)? };

    let scratch_align = ctx
        .accel_props
        .min_acceleration_structure_scratch_offset_alignment as u64;
    let scratch_buf = GpuBuffer::new(
        ctx,
        sizes.build_scratch_size + scratch_align,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
        true,
    )?;
    let scratch_addr = align_up(scratch_buf.device_address, scratch_align);

    let build_info_exec = build_info
        .dst_acceleration_structure(handle)
        .scratch_data(vk::DeviceOrHostAddressKHR {
            device_address: scratch_addr,
        });
    let range = vk::AccelerationStructureBuildRangeInfoKHR::default()
        .primitive_count(primitive_count);
    let range_slice: &[vk::AccelerationStructureBuildRangeInfoKHR] = &[range];

    ctx.submit_and_wait(|cmd| unsafe {
        ctx.accel_fn
            .cmd_build_acceleration_structures(cmd, &[build_info_exec], &[range_slice]);
    })?;

    scratch_buf.destroy(ctx);

    let addr_info =
        vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(handle);
    let device_address = unsafe { ctx.accel_fn.get_acceleration_structure_device_address(&addr_info) };

    Ok(Blas {
        handle,
        buffer: as_buf,
        device_address,
        primitive_count,
        mode,
        atom_offset,
        vram_bytes: sizes.acceleration_structure_size,
    })
}

/// Top-Level Acceleration Structure (TLAS) holding 1..100,000+ instanced articulated domains.
pub struct Tlas {
    pub handle: vk::AccelerationStructureKHR,
    pub buffer: GpuBuffer,
    pub instance_buffer: GpuBuffer,
    pub scratch_buffer: GpuBuffer,
    pub scratch_address: vk::DeviceAddress,
    pub instance_count: u32,
    pub vram_bytes: u64,
}

impl Tlas {
    /// Build a TLAS from `DomainInstance` transforms pointing into shared `blases`.
    /// `instance_masks` allows 8-bit hardware culling masks (e.g. Shell vs Pocket vs LoD tier).
    pub fn build(
        ctx: &GpuContext,
        blases: &[Blas],
        instances: &[DomainInstance],
        instance_masks: &[u8],
    ) -> Result<Self, GpuError> {
        let count = instances.len() as u32;
        if count == 0 {
            return Err(GpuError::Other("Cannot build empty TLAS".into()));
        }

        let vk_instances = make_vk_instances(blases, instances, instance_masks)?;
        let instance_buffer = GpuBuffer::new_host_visible(
            ctx,
            unsafe {
                std::slice::from_raw_parts(
                    vk_instances.as_ptr() as *const u8,
                    std::mem::size_of_val(vk_instances.as_slice()),
                )
            },
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
            true,
        )?;

        let inst_data = vk::AccelerationStructureGeometryInstancesDataKHR::default()
            .array_of_pointers(false)
            .data(vk::DeviceOrHostAddressConstKHR {
                device_address: instance_buffer.device_address,
            });
        let geometry = vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::INSTANCES)
            .geometry(vk::AccelerationStructureGeometryDataKHR {
                instances: inst_data,
            });
        let geometries = [geometry];

        let build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(
                vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE
                    | vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE,
            )
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&geometries);

        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe {
            ctx.accel_fn.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &build_info,
                &[count],
                &mut sizes,
            );
        }

        let as_buf = GpuBuffer::new(
            ctx,
            sizes.acceleration_structure_size,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            true,
        )?;

        let create_info = vk::AccelerationStructureCreateInfoKHR::default()
            .buffer(as_buf.buffer)
            .size(sizes.acceleration_structure_size)
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL);
        let handle = unsafe { ctx.accel_fn.create_acceleration_structure(&create_info, None)? };

        let scratch_align = ctx
            .accel_props
            .min_acceleration_structure_scratch_offset_alignment as u64;
        let scratch_size = sizes.build_scratch_size.max(sizes.update_scratch_size) + scratch_align;
        let scratch_buffer = GpuBuffer::new(
            ctx,
            scratch_size,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            true,
        )?;
        let scratch_address = align_up(scratch_buffer.device_address, scratch_align);

        let build_exec = build_info
            .dst_acceleration_structure(handle)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: scratch_address,
            });
        let range = vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(count);
        let range_slice: &[vk::AccelerationStructureBuildRangeInfoKHR] = &[range];

        ctx.submit_and_wait(|cmd| unsafe {
            ctx.accel_fn
                .cmd_build_acceleration_structures(cmd, &[build_exec], &[range_slice]);
        })?;

        Ok(Self {
            handle,
            buffer: as_buf,
            instance_buffer,
            scratch_buffer,
            scratch_address,
            instance_count: count,
            vram_bytes: sizes.acceleration_structure_size,
        })
    }

    /// Fast in-place hardware TLAS refit (e.g., 30S head rotation or ATP synthase c-ring turn).
    /// Returns GPU refit time in milliseconds.
    pub fn refit(
        &self,
        ctx: &GpuContext,
        blases: &[Blas],
        instances: &[DomainInstance],
        instance_masks: &[u8],
    ) -> Result<f64, GpuError> {
        if instances.len() as u32 != self.instance_count {
            return Err(GpuError::Other(
                "TLAS refit requires unchanged instance_count".into(),
            ));
        }
        let vk_instances = make_vk_instances(blases, instances, instance_masks)?;
        self.instance_buffer.write_bytes(ctx, unsafe {
            std::slice::from_raw_parts(
                vk_instances.as_ptr() as *const u8,
                std::mem::size_of_val(vk_instances.as_slice()),
            )
        })?;

        let inst_data = vk::AccelerationStructureGeometryInstancesDataKHR::default()
            .array_of_pointers(false)
            .data(vk::DeviceOrHostAddressConstKHR {
                device_address: self.instance_buffer.device_address,
            });
        let geometry = vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::INSTANCES)
            .geometry(vk::AccelerationStructureGeometryDataKHR {
                instances: inst_data,
            });
        let geometries = [geometry];

        let update_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(
                vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE
                    | vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE,
            )
            .mode(vk::BuildAccelerationStructureModeKHR::UPDATE)
            .src_acceleration_structure(self.handle)
            .dst_acceleration_structure(self.handle)
            .geometries(&geometries)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: self.scratch_address,
            });
        let range = vk::AccelerationStructureBuildRangeInfoKHR::default()
            .primitive_count(self.instance_count);
        let range_slice: &[vk::AccelerationStructureBuildRangeInfoKHR] = &[range];

        ctx.submit_timed(|cmd| unsafe {
            ctx.accel_fn
                .cmd_build_acceleration_structures(cmd, &[update_info], &[range_slice]);
        })
    }

    pub fn destroy(self, ctx: &GpuContext) {
        unsafe {
            ctx.accel_fn.destroy_acceleration_structure(self.handle, None);
        }
        self.buffer.destroy(ctx);
        self.instance_buffer.destroy(ctx);
        self.scratch_buffer.destroy(ctx);
    }
}

fn make_vk_instances(
    blases: &[Blas],
    instances: &[DomainInstance],
    instance_masks: &[u8],
) -> Result<Vec<vk::AccelerationStructureInstanceKHR>, GpuError> {
    let mut out = Vec::with_capacity(instances.len());
    for (idx, inst) in instances.iter().enumerate() {
        let blas = blases
            .get(inst.species_id as usize)
            .ok_or_else(|| GpuError::Other(format!("Invalid species_id {}", inst.species_id)))?;
        let mask = instance_masks.get(idx).copied().unwrap_or(0xFF);
        let matrix = [
            inst.transform[0][0],
            inst.transform[0][1],
            inst.transform[0][2],
            inst.transform[0][3],
            inst.transform[1][0],
            inst.transform[1][1],
            inst.transform[1][2],
            inst.transform[1][3],
            inst.transform[2][0],
            inst.transform[2][1],
            inst.transform[2][2],
            inst.transform[2][3],
        ];
        out.push(vk::AccelerationStructureInstanceKHR {
            transform: vk::TransformMatrixKHR { matrix },
            instance_custom_index_and_mask: vk::Packed24_8::new(inst.custom_id & 0x00FF_FFFF, mask),
            instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(
                0,
                vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE.as_raw() as u8,
            ),
            acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
                device_handle: blas.device_address,
            },
        });
    }
    Ok(out)
}
