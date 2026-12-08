use bytemuck::{Pod, Zeroable};

/// One atom/bead primitive inside a species BLAS (32 bytes, std430-aligned).
///
/// Layout is intentionally shared between:
/// - Portable AABB sphere intersection (`rt_aabb.comp`)
/// - Blackwell native hardware sphere BLAS (`VK_GEOMETRY_TYPE_SPHERES_NV`: vertex @ +0, radius @ +12)
/// - Uniform spatial hash baseline (`cell_list.comp`)
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct AtomSphere {
    /// Local-frame center (Å) and radius (Å): [x, y, z, radius].
    pub pos_radius: [f32; 4],
    /// Physical properties: [partial_charge_e, epsilon_kcal, flags_as_f32, atom_type_as_f32].
    /// flags bit 0 = is_active_site_pocket, bit 1 = is_reactive_capture
    pub props: [f32; 4],
}

/// Diffusing ligand particle in `int32` fixed-point box coordinates (32 bytes, std430-aligned).
///
/// Fixed-point coordinates map `[0, box_size)` to `u32` / `int32` so:
/// - In a 500 Å (50 nm) box: resolution is `500 / 2^32 ≈ 1.16e-7 Å` (~0.01 pm uniform).
/// - Even in a 20,000 Å (2 µm) mitochondrion: resolution is `4.6e-6 Å` (~0.46 pm uniform).
/// - Periodic minimum-image delta is a single branchless wrapping `i32` subtraction!
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct LigandParticle {
    /// Fixed-point position `[ix, iy, iz]` in `[0, 2^32)` + `radius_nm_or_angstrom_bits`.
    pub ipos: [u32; 3],
    /// Ligand interaction radius in Å.
    pub radius: f32,
    /// Pending displacement / velocity vector `(dx, dy, dz)` in Å + `charge_e`.
    pub disp_charge: [f32; 4],
}

/// Output per-ligand query result from CCD + short-range active-site force evaluation (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct QueryResult {
    /// Accumulated short-range force `[fx, fy, fz]` (kcal/(mol·Å)) + `energy` (kcal/mol).
    pub force_energy: [f32; 4],
    /// Closest CCD hit fraction `t_hit` in `[0, 1]` (or `2.0` if no hit),
    /// `hit_instance_id` (u32::MAX if none), `hit_atom_id`, `neighbor_count` (or active-site flags).
    pub t_hit: f32,
    pub hit_instance_id: u32,
    pub hit_atom_id: u32,
    pub neighbor_count: u32,
}

/// Per-instance metadata uploaded alongside TLAS instances (64 bytes, std430-aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct InstanceMeta {
    /// Inverse affine transform (world -> local) rows 0..3 as `vec4` (3x4 row-major).
    pub world_to_local: [[f32; 4]; 3],
    /// Offset into global atom buffer for this species BLAS.
    pub atom_offset: u32,
    /// Number of atoms in this species BLAS.
    pub atom_count: u32,
    /// Species / domain ID.
    pub species_id: u32,
    /// Bit 0 = pocket BLAS, bit 1 = shell BLAS.
    pub flags: u32,
}

/// One articulated complex/domain instance specified by caller.
#[derive(Clone, Debug)]
pub struct DomainInstance {
    /// Index into registered species BLASes.
    pub species_id: u32,
    /// Row-major 3x4 affine transform (local -> world) in Å.
    pub transform: [[f32; 4]; 3],
    /// Optional custom instance ID (defaults to index).
    pub custom_id: u32,
}

/// GPU device capability summary.
#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub name: String,
    pub api_version: String,
    pub vram_mb: u64,
    pub has_ray_query: bool,
    pub has_accel_struct: bool,
    pub has_blackwell_spheres: bool,
    pub has_invocation_reorder: bool,
    pub has_cooperative_matrix: bool,
    pub timestamp_period_ns: f32,
}

/// Raw Vulkan C-ABI structs for `VK_NV_ray_tracing_linear_swept_spheres` (spec rev 1).
pub mod vk_nv_lss {
    use ash::vk;
    use std::ffi::{c_char, c_void};

    pub const EXTENSION_NAME: &[u8] = b"VK_NV_ray_tracing_linear_swept_spheres\0";

    pub const STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_LINEAR_SWEPT_SPHERES_FEATURES_NV:
        vk::StructureType = vk::StructureType::from_raw(1000429008);
    pub const STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_SPHERES_DATA_NV: vk::StructureType =
        vk::StructureType::from_raw(1000429010);
    pub const GEOMETRY_TYPE_SPHERES_NV: vk::GeometryTypeKHR =
        vk::GeometryTypeKHR::from_raw(1000429004);

    #[inline]
    pub fn extension_name_ptr() -> *const c_char {
        EXTENSION_NAME.as_ptr() as *const c_char
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct PhysicalDeviceRayTracingLinearSweptSpheresFeaturesNV {
        pub s_type: vk::StructureType,
        pub p_next: *mut c_void,
        pub spheres: vk::Bool32,
        pub linear_swept_spheres: vk::Bool32,
    }

    impl Default for PhysicalDeviceRayTracingLinearSweptSpheresFeaturesNV {
        fn default() -> Self {
            Self {
                s_type: STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_LINEAR_SWEPT_SPHERES_FEATURES_NV,
                p_next: std::ptr::null_mut(),
                spheres: vk::FALSE,
                linear_swept_spheres: vk::FALSE,
            }
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct AccelerationStructureGeometrySpheresDataNV {
        pub s_type: vk::StructureType,
        pub p_next: *const c_void,
        pub vertex_format: vk::Format,
        pub vertex_data: vk::DeviceOrHostAddressConstKHR,
        pub vertex_stride: vk::DeviceSize,
        pub radius_format: vk::Format,
        pub radius_data: vk::DeviceOrHostAddressConstKHR,
        pub radius_stride: vk::DeviceSize,
        pub index_type: vk::IndexType,
        pub index_data: vk::DeviceOrHostAddressConstKHR,
        pub index_stride: vk::DeviceSize,
    }

    impl Default for AccelerationStructureGeometrySpheresDataNV {
        fn default() -> Self {
            Self {
                s_type: STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_SPHERES_DATA_NV,
                p_next: std::ptr::null(),
                vertex_format: vk::Format::R32G32B32_SFLOAT,
                vertex_data: vk::DeviceOrHostAddressConstKHR { device_address: 0 },
                vertex_stride: 0,
                radius_format: vk::Format::R32_SFLOAT,
                radius_data: vk::DeviceOrHostAddressConstKHR { device_address: 0 },
                radius_stride: 0,
                index_type: vk::IndexType::NONE_KHR,
                index_data: vk::DeviceOrHostAddressConstKHR { device_address: 0 },
                index_stride: 0,
            }
        }
    }
}
