use crate::accel::{Blas, SphereBlasMode, Tlas};
use crate::device::{GpuContext, GpuError};
use crate::memory::GpuBuffer;
use crate::types::{AtomSphere, DomainInstance, InstanceMeta, LigandParticle, QueryResult};
use ash::vk;
use bytemuck::{Pod, Zeroable};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueryBackend {
    /// Two-level instanced spatial-hash cell list baseline.
    CellList,
    /// Portable `VK_KHR_ray_query` TLAS/BLAS (AABB-wrapped spheres).
    RtAabb,
    /// Blackwell native hardware spheres (`VK_NV_ray_tracing_linear_swept_spheres`).
    RtBlackwell,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct SimPush {
    num_ligands: u32,
    num_instances: u32,
    box_size: f32,
    r_cut: f32,
    kappa: f32,
    inv_eps_r: f32,
    ligand_pad: f32,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct SortPush {
    num_items: u32,
    num_groups: u32,
    bit_shift: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct InstanceBound {
    center_radius: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct GridUniform {
    grid_dim: u32,
    inv_cell_size: f32,
    max_inst_radius: f32,
    _pad: u32,
}

#[derive(Clone, Debug, Default)]
pub struct QueryTiming {
    pub sort_ms: f64,
    pub query_ms: f64,
    pub total_ms: f64,
}

#[derive(Clone, Debug, Default)]
pub struct SceneStats {
    pub species_count: usize,
    pub total_unique_atoms: usize,
    pub instance_count: usize,
    pub effective_atom_count: u64,
    pub blas_aabb_bytes: u64,
    pub blas_lss_bytes: u64,
    pub blas_interact_bytes: u64,
    pub tlas_aabb_bytes: u64,
    pub tlas_lss_bytes: u64,
    pub tlas_interact_bytes: u64,
    pub cell_grid_bytes: u64,
}

struct ComputePipeline {
    set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl ComputePipeline {
    fn new(
        ctx: &GpuContext,
        spv_bytes: &[u8],
        bindings: &[(u32, vk::DescriptorType)],
        push_size: u32,
    ) -> Result<Self, GpuError> {
        let code: Vec<u32> = spv_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let mod_info = vk::ShaderModuleCreateInfo::default().code(&code);
        let module = unsafe { ctx.device.create_shader_module(&mod_info, None)? };

        let vk_bindings: Vec<vk::DescriptorSetLayoutBinding> = bindings
            .iter()
            .map(|&(binding, ty)| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(ty)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&vk_bindings);
        let set_layout = unsafe { ctx.device.create_descriptor_set_layout(&dsl_info, None)? };

        let push_ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(push_size)];
        let layouts = [set_layout];
        let pl_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&layouts)
            .push_constant_ranges(&push_ranges);
        let pipeline_layout = unsafe { ctx.device.create_pipeline_layout(&pl_info, None)? };

        let entry_name = c"main";
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(entry_name);
        let cp_info = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(pipeline_layout)];
        let pipeline = unsafe {
            ctx.device
                .create_compute_pipelines(vk::PipelineCache::null(), &cp_info, None)
                .map_err(|(_, e)| GpuError::Vk(e))?[0]
        };

        unsafe { ctx.device.destroy_shader_module(module, None) };
        Ok(Self {
            set_layout,
            pipeline_layout,
            pipeline,
        })
    }

    fn destroy(self, ctx: &GpuContext) {
        unsafe {
            ctx.device.destroy_pipeline(self.pipeline, None);
            ctx.device.destroy_pipeline_layout(self.pipeline_layout, None);
            ctx.device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

struct SpeciesRecord {
    atom_offset: u32,
    atom_count: u32,
    bounding_radius: f32,
    is_mesh: bool,
}

struct BuiltScene {
    box_size: f32,
    ligand_radius: f32,
    r_cut: f32,
    kappa: f32,
    inv_eps_r: f32,
    instances: Vec<DomainInstance>,
    masks: Vec<u8>,
    atom_buf: GpuBuffer,
    meta_buf: GpuBuffer,
    bound_buf: GpuBuffer,
    cell_start_buf: GpuBuffer,
    cell_inst_buf: GpuBuffer,
    grid_uniform_buf: GpuBuffer,
    shell_blases_aabb: Vec<Blas>,
    shell_blases_lss: Vec<Blas>,
    interact_blases_aabb: Vec<Blas>,
    shell_tlas_aabb: Tlas,
    shell_tlas_lss: Option<Tlas>,
    interact_tlas_aabb: Tlas,
    _stats: SceneStats,
}

impl BuiltScene {
    fn destroy(self, ctx: &GpuContext) {
        self.shell_tlas_aabb.destroy(ctx);
        if let Some(t) = self.shell_tlas_lss {
            t.destroy(ctx);
        }
        self.interact_tlas_aabb.destroy(ctx);
        for b in self.shell_blases_aabb {
            b.destroy(ctx);
        }
        for b in self.shell_blases_lss {
            b.destroy(ctx);
        }
        for b in self.interact_blases_aabb {
            b.destroy(ctx);
        }
        self.atom_buf.destroy(ctx);
        self.meta_buf.destroy(ctx);
        self.bound_buf.destroy(ctx);
        self.cell_start_buf.destroy(ctx);
        self.cell_inst_buf.destroy(ctx);
        self.grid_uniform_buf.destroy(ctx);
    }
}

pub struct ActiveSiteEngine {
    pub ctx: GpuContext,
    // Registered species templates (CPU staging until build_scene)
    species_atoms: Vec<Vec<AtomSphere>>,
    species_meshes: Vec<Option<(Vec<[f32; 3]>, Vec<u32>)>>,
    species_records: Vec<SpeciesRecord>,
    scene: Option<BuiltScene>,
    // Compute pipelines
    pipe_rt_aabb: ComputePipeline,
    pipe_rt_lss: Option<ComputePipeline>,
    pipe_cell_list: ComputePipeline,
    pipe_morton_keys: ComputePipeline,
    pipe_radix_hist: ComputePipeline,
    pipe_radix_prefix: ComputePipeline,
    pipe_radix_scatter: ComputePipeline,
    pipe_gather_ligands: ComputePipeline,
    pipe_scatter_results: ComputePipeline,
}

impl ActiveSiteEngine {
    pub fn new() -> Result<Self, GpuError> {
        let ctx = GpuContext::new()?;

        let rt_bindings = [
            (0, vk::DescriptorType::ACCELERATION_STRUCTURE_KHR),
            (1, vk::DescriptorType::ACCELERATION_STRUCTURE_KHR),
            (2, vk::DescriptorType::STORAGE_BUFFER),
            (3, vk::DescriptorType::STORAGE_BUFFER),
            (4, vk::DescriptorType::STORAGE_BUFFER),
            (5, vk::DescriptorType::STORAGE_BUFFER),
        ];
        let pipe_rt_aabb = ComputePipeline::new(
            &ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/rt_aabb.spv")),
            &rt_bindings,
            std::mem::size_of::<SimPush>() as u32,
        )?;
        let pipe_rt_lss = if ctx.info.has_blackwell_spheres {
            Some(ComputePipeline::new(
                &ctx,
                include_bytes!(concat!(env!("OUT_DIR"), "/rt_lss.spv")),
                &rt_bindings,
                std::mem::size_of::<SimPush>() as u32,
            )?)
        } else {
            None
        };

        let cell_bindings = [
            (0, vk::DescriptorType::STORAGE_BUFFER),
            (1, vk::DescriptorType::STORAGE_BUFFER),
            (2, vk::DescriptorType::STORAGE_BUFFER),
            (3, vk::DescriptorType::STORAGE_BUFFER),
            (4, vk::DescriptorType::STORAGE_BUFFER),
            (5, vk::DescriptorType::STORAGE_BUFFER),
            (6, vk::DescriptorType::STORAGE_BUFFER),
            (7, vk::DescriptorType::UNIFORM_BUFFER),
        ];
        let pipe_cell_list = ComputePipeline::new(
            &ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/cell_list.spv")),
            &cell_bindings,
            std::mem::size_of::<SimPush>() as u32,
        )?;

        let sort_push = std::mem::size_of::<SortPush>() as u32;
        let pipe_morton_keys = ComputePipeline::new(
            &ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/morton_keys.spv")),
            &[
                (0, vk::DescriptorType::STORAGE_BUFFER),
                (1, vk::DescriptorType::STORAGE_BUFFER),
                (2, vk::DescriptorType::STORAGE_BUFFER),
            ],
            sort_push,
        )?;
        let pipe_radix_hist = ComputePipeline::new(
            &ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/radix_hist.spv")),
            &[
                (0, vk::DescriptorType::STORAGE_BUFFER),
                (1, vk::DescriptorType::STORAGE_BUFFER),
            ],
            sort_push,
        )?;
        let pipe_radix_prefix = ComputePipeline::new(
            &ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/radix_prefix.spv")),
            &[(0, vk::DescriptorType::STORAGE_BUFFER)],
            sort_push,
        )?;
        let pipe_radix_scatter = ComputePipeline::new(
            &ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/radix_scatter.spv")),
            &[
                (0, vk::DescriptorType::STORAGE_BUFFER),
                (1, vk::DescriptorType::STORAGE_BUFFER),
                (2, vk::DescriptorType::STORAGE_BUFFER),
                (3, vk::DescriptorType::STORAGE_BUFFER),
                (4, vk::DescriptorType::STORAGE_BUFFER),
            ],
            sort_push,
        )?;
        let pipe_gather_ligands = ComputePipeline::new(
            &ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/gather_ligands.spv")),
            &[
                (0, vk::DescriptorType::STORAGE_BUFFER),
                (1, vk::DescriptorType::STORAGE_BUFFER),
                (2, vk::DescriptorType::STORAGE_BUFFER),
            ],
            sort_push,
        )?;
        let pipe_scatter_results = ComputePipeline::new(
            &ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/scatter_results.spv")),
            &[
                (0, vk::DescriptorType::STORAGE_BUFFER),
                (1, vk::DescriptorType::STORAGE_BUFFER),
                (2, vk::DescriptorType::STORAGE_BUFFER),
            ],
            sort_push,
        )?;

        Ok(Self {
            ctx,
            species_atoms: Vec::new(),
            species_meshes: Vec::new(),
            species_records: Vec::new(),
            scene: None,
            pipe_rt_aabb,
            pipe_rt_lss,
            pipe_cell_list,
            pipe_morton_keys,
            pipe_radix_hist,
            pipe_radix_prefix,
            pipe_radix_scatter,
            pipe_gather_ligands,
            pipe_scatter_results,
        })
    }

    /// Register a sphere-primitive species (protein domain, active-site pocket, CG complex, cell).
    /// Returns its `species_id`.
    pub fn add_sphere_species(&mut self, atoms: Vec<AtomSphere>) -> Result<u32, GpuError> {
        if atoms.is_empty() {
            return Err(GpuError::Other("Species must have at least 1 atom".into()));
        }
        let offset: u32 = self
            .species_atoms
            .iter()
            .map(|v| v.len() as u32)
            .sum();
        let b_rad = atoms
            .iter()
            .map(|a| {
                let [x, y, z, r] = a.pos_radius;
                (x * x + y * y + z * z).sqrt() + r
            })
            .fold(0.0f32, f32::max);
        let id = self.species_records.len() as u32;
        self.species_records.push(SpeciesRecord {
            atom_offset: offset,
            atom_count: atoms.len() as u32,
            bounding_radius: b_rad,
            is_mesh: false,
        });
        self.species_atoms.push(atoms);
        self.species_meshes.push(None);
        Ok(id)
    }

    /// Register a triangle-mesh species (cryo-ET cristae membrane, cell envelope, tissue/organ).
    pub fn add_mesh_species(
        &mut self,
        vertices: Vec<[f32; 3]>,
        indices: Vec<u32>,
    ) -> Result<u32, GpuError> {
        if vertices.is_empty() || indices.len() < 3 {
            return Err(GpuError::Other("Mesh species must have >= 1 triangle".into()));
        }
        let b_rad = vertices
            .iter()
            .map(|&[x, y, z]| (x * x + y * y + z * z).sqrt())
            .fold(0.0f32, f32::max);
        let id = self.species_records.len() as u32;
        self.species_records.push(SpeciesRecord {
            atom_offset: 0,
            atom_count: 0,
            bounding_radius: b_rad,
            is_mesh: true,
        });
        self.species_atoms.push(Vec::new());
        self.species_meshes.push(Some((vertices, indices)));
        Ok(id)
    }

    /// Compile shared BLAS library + TLASes + instanced cell-list grid for `instances`.
    pub fn build_scene(
        &mut self,
        instances: Vec<DomainInstance>,
        box_size: f32,
        ligand_radius: f32,
        r_cut: f32,
        kappa: f32,
        eps_r: f32,
        build_blackwell_lss: bool,
    ) -> Result<SceneStats, GpuError> {
        if let Some(old) = self.scene.take() {
            old.destroy(&self.ctx);
        }
        if instances.is_empty() {
            return Err(GpuError::Other("Scene must have >= 1 instance".into()));
        }

        // Flatten unique species atoms into one shared read-only GPU buffer.
        let mut all_atoms: Vec<AtomSphere> = Vec::new();
        for sp in &self.species_atoms {
            all_atoms.extend_from_slice(sp);
        }
        if all_atoms.is_empty() {
            // Dummy atom if scene only has meshes
            all_atoms.push(AtomSphere::default());
        }
        let atom_buf = GpuBuffer::new_device_local(
            &self.ctx,
            &all_atoms,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            false,
        )?;

        // Build shared BLASes (once per unique species!).
        let use_lss = build_blackwell_lss && self.ctx.info.has_blackwell_spheres;
        let mut shell_blases_aabb = Vec::with_capacity(self.species_records.len());
        let mut shell_blases_lss = Vec::new();
        let mut interact_blases_aabb = Vec::with_capacity(self.species_records.len());

        for (sid, rec) in self.species_records.iter().enumerate() {
            if rec.is_mesh {
                let (verts, idxs) = self.species_meshes[sid].as_ref().unwrap();
                let b1 = Blas::build_triangles(&self.ctx, verts, idxs)?;
                let b3 = Blas::build_triangles(&self.ctx, verts, idxs)?;
                shell_blases_aabb.push(b1);
                if use_lss {
                    shell_blases_lss.push(Blas::build_triangles(&self.ctx, verts, idxs)?);
                }
                interact_blases_aabb.push(b3);
            } else {
                let atoms = &self.species_atoms[sid];
                shell_blases_aabb.push(Blas::build_spheres(
                    &self.ctx,
                    atoms,
                    rec.atom_offset,
                    ligand_radius,
                    SphereBlasMode::PortableAabb,
                    false,
                )?);
                if use_lss {
                    shell_blases_lss.push(Blas::build_spheres(
                        &self.ctx,
                        atoms,
                        rec.atom_offset,
                        ligand_radius,
                        SphereBlasMode::BlackwellSpheres,
                        true, // OPAQUE hardware spheres: 100% in RT-Core silicon!
                    )?);
                }
                interact_blases_aabb.push(Blas::build_spheres(
                    &self.ctx,
                    atoms,
                    rec.atom_offset,
                    ligand_radius + r_cut,
                    SphereBlasMode::PortableAabb,
                    false,
                )?);
            }
        }

        // Build per-instance metadata + world bounding spheres + two-level spatial hash grid.
        let mut metas = Vec::with_capacity(instances.len());
        let mut bounds = Vec::with_capacity(instances.len());
        let mut masks = Vec::with_capacity(instances.len());
        let mut effective_atom_count: u64 = 0;
        let mut max_inst_radius: f32 = 1.0;

        for (idx, inst) in instances.iter().enumerate() {
            let rec = self
                .species_records
                .get(inst.species_id as usize)
                .ok_or_else(|| GpuError::Other(format!("Unknown species_id {}", inst.species_id)))?;
            let inv = invert_affine_3x4(&inst.transform);
            metas.push(InstanceMeta {
                world_to_local: inv,
                atom_offset: rec.atom_offset,
                atom_count: rec.atom_count,
                species_id: inst.species_id,
                flags: 0,
            });
            let center = [
                inst.transform[0][3],
                inst.transform[1][3],
                inst.transform[2][3],
            ];
            let scale = max_col_scale(&inst.transform);
            let b_rad = rec.bounding_radius * scale;
            max_inst_radius = max_inst_radius.max(b_rad);
            bounds.push(InstanceBound {
                center_radius: [center[0], center[1], center[2], b_rad],
            });
            masks.push(0xFF);
            effective_atom_count += rec.atom_count as u64;
            let _ = idx;
        }

        // Normalize custom_id = instance index so shader looks up metas[inst_idx] directly.
        let indexed_instances: Vec<DomainInstance> = instances
            .iter()
            .enumerate()
            .map(|(i, inst)| DomainInstance {
                species_id: inst.species_id,
                transform: inst.transform,
                custom_id: i as u32,
            })
            .collect();

        let shell_tlas_aabb = Tlas::build(&self.ctx, &shell_blases_aabb, &indexed_instances, &masks)?;
        let shell_tlas_lss = if use_lss {
            Some(Tlas::build(&self.ctx, &shell_blases_lss, &indexed_instances, &masks)?)
        } else {
            None
        };
        let interact_tlas_aabb =
            Tlas::build(&self.ctx, &interact_blases_aabb, &indexed_instances, &masks)?;

        // Build fair two-level instanced spatial-hash grid for `cell_list.comp`.
        // Cell size >= max_inst_radius + r_cut + 20 Å so 3x3x3 stencil covers all touching instances.
        let min_cell = (max_inst_radius + ligand_radius + r_cut + 25.0).max(1.0);
        let grid_dim = ((box_size / min_cell).floor() as u32).clamp(1, 64);
        let cell_size = box_size / (grid_dim as f32);
        let inv_cell_size = 1.0 / cell_size;
        let total_cells = (grid_dim * grid_dim * grid_dim) as usize;

        let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); total_cells];
        for (i, b) in bounds.iter().enumerate() {
            let cx = ((b.center_radius[0] * inv_cell_size).floor() as i32)
                .clamp(0, grid_dim as i32 - 1) as usize;
            let cy = ((b.center_radius[1] * inv_cell_size).floor() as i32)
                .clamp(0, grid_dim as i32 - 1) as usize;
            let cz = ((b.center_radius[2] * inv_cell_size).floor() as i32)
                .clamp(0, grid_dim as i32 - 1) as usize;
            let cid = cx + (grid_dim as usize) * (cy + (grid_dim as usize) * cz);
            buckets[cid].push(i as u32);
        }

        let mut cell_start = Vec::with_capacity(total_cells + 1);
        let mut cell_instances = Vec::with_capacity(instances.len());
        let mut cursor = 0u32;
        for b in &buckets {
            cell_start.push(cursor);
            cell_instances.extend_from_slice(b);
            cursor += b.len() as u32;
        }
        cell_start.push(cursor);
        if cell_instances.is_empty() {
            cell_instances.push(0);
        }

        let meta_buf = GpuBuffer::new_device_local(
            &self.ctx,
            &metas,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            false,
        )?;
        let bound_buf = GpuBuffer::new_device_local(
            &self.ctx,
            &bounds,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            false,
        )?;
        let cell_start_buf = GpuBuffer::new_device_local(
            &self.ctx,
            &cell_start,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            false,
        )?;
        let cell_inst_buf = GpuBuffer::new_device_local(
            &self.ctx,
            &cell_instances,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            false,
        )?;
        let grid_uniform = GridUniform {
            grid_dim,
            inv_cell_size,
            max_inst_radius,
            _pad: 0,
        };
        let grid_uniform_buf = GpuBuffer::new_device_local(
            &self.ctx,
            &[grid_uniform],
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            false,
        )?;

        let stats = SceneStats {
            species_count: self.species_records.len(),
            total_unique_atoms: all_atoms.len(),
            instance_count: instances.len(),
            effective_atom_count,
            blas_aabb_bytes: shell_blases_aabb.iter().map(|b| b.vram_bytes).sum(),
            blas_lss_bytes: shell_blases_lss.iter().map(|b| b.vram_bytes).sum(),
            blas_interact_bytes: interact_blases_aabb.iter().map(|b| b.vram_bytes).sum(),
            tlas_aabb_bytes: shell_tlas_aabb.vram_bytes,
            tlas_lss_bytes: shell_tlas_lss.as_ref().map_or(0, |t| t.vram_bytes),
            tlas_interact_bytes: interact_tlas_aabb.vram_bytes,
            cell_grid_bytes: meta_buf.size + bound_buf.size + cell_start_buf.size + cell_inst_buf.size,
        };

        self.scene = Some(BuiltScene {
            box_size,
            ligand_radius,
            r_cut,
            kappa,
            inv_eps_r: 1.0 / eps_r.max(1e-3),
            instances: indexed_instances,
            masks,
            atom_buf,
            meta_buf,
            bound_buf,
            cell_start_buf,
            cell_inst_buf,
            grid_uniform_buf,
            shell_blases_aabb,
            shell_blases_lss,
            interact_blases_aabb,
            shell_tlas_aabb,
            shell_tlas_lss,
            interact_tlas_aabb,
            _stats: stats.clone(),
        });

        Ok(stats)
    }

    /// Update instance transforms in-place and perform a fast hardware TLAS refit (ms).
    pub fn refit_transforms(&mut self, new_transforms: &[[[f32; 4]; 3]]) -> Result<f64, GpuError> {
        let scene = self
            .scene
            .as_mut()
            .ok_or_else(|| GpuError::Other("Scene not built".into()))?;
        if new_transforms.len() != scene.instances.len() {
            return Err(GpuError::Other("Transform count mismatch".into()));
        }
        let mut metas = Vec::with_capacity(scene.instances.len());
        for (i, tf) in new_transforms.iter().enumerate() {
            scene.instances[i].transform = *tf;
            let rec = &self.species_records[scene.instances[i].species_id as usize];
            metas.push(InstanceMeta {
                world_to_local: invert_affine_3x4(tf),
                atom_offset: rec.atom_offset,
                atom_count: rec.atom_count,
                species_id: scene.instances[i].species_id,
                flags: 0,
            });
        }
        let staging = GpuBuffer::new_host_visible(
            &self.ctx,
            &metas,
            vk::BufferUsageFlags::TRANSFER_SRC,
            false,
        )?;
        self.ctx.submit_and_wait(|cmd| {
            let region = [vk::BufferCopy::default().size(staging.size)];
            unsafe {
                self.ctx
                    .device
                    .cmd_copy_buffer(cmd, staging.buffer, scene.meta_buf.buffer, &region);
            }
        })?;
        staging.destroy(&self.ctx);

        let t1 = scene.shell_tlas_aabb.refit(
            &self.ctx,
            &scene.shell_blases_aabb,
            &scene.instances,
            &scene.masks,
        )?;
        let t2 = if let Some(ref lss) = scene.shell_tlas_lss {
            lss.refit(
                &self.ctx,
                &scene.shell_blases_lss,
                &scene.instances,
                &scene.masks,
            )?
        } else {
            0.0
        };
        let t3 = scene.interact_tlas_aabb.refit(
            &self.ctx,
            &scene.interact_blases_aabb,
            &scene.instances,
            &scene.masks,
        )?;
        Ok(t1 + t2 + t3)
    }

    /// Execute a batch of active-site CCD + optional short-range force queries on GPU.
    ///
    /// If `morton_sort` is true, runs the 4-pass 8-bit GPU 3D Morton radix sort on the ligands
    /// before querying and scatters results back to original order (with exact separate timings).
    /// `repeats` runs the query kernel `repeats` times back-to-back and averages `query_ms`
    /// for stable sub-millisecond timing without host round-trip noise.
    pub fn query_batch(
        &self,
        ligands: &[LigandParticle],
        backend: QueryBackend,
        morton_sort: bool,
        run_forces: bool,
        repeats: u32,
    ) -> Result<(Vec<QueryResult>, QueryTiming), GpuError> {
        self.query_batch_with_flags(
            ligands,
            backend,
            morton_sort,
            if run_forces { 1 } else { 0 },
            repeats,
        )
    }

    /// Execute a query batch with explicit shader `flags` bitmask:
    /// bit 0 = run_forces, bit 1 = hydrophobic/H-bond velcro, bit 2 = exclude_self_instance.
    pub fn query_batch_with_flags(
        &self,
        ligands: &[LigandParticle],
        backend: QueryBackend,
        morton_sort: bool,
        flags: u32,
        repeats: u32,
    ) -> Result<(Vec<QueryResult>, QueryTiming), GpuError> {
        let scene = self
            .scene
            .as_ref()
            .ok_or_else(|| GpuError::Other("Scene not built".into()))?;
        let n = ligands.len();
        if n == 0 {
            return Ok((Vec::new(), QueryTiming::default()));
        }
        let repeats = repeats.max(1);

        // Upload ligands & allocate output buffer on device
        let lig_in_buf = GpuBuffer::new_device_local(
            &self.ctx,
            ligands,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            false,
        )?;
        let res_final_buf = GpuBuffer::new(
            &self.ctx,
            (n * std::mem::size_of::<QueryResult>()) as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            false,
        )?;

        // Optional GPU 3D Morton sort
        let mut sort_ms = 0.0f64;
        let sort_state = if morton_sort {
            let lig_sorted_buf = GpuBuffer::new(
                &self.ctx,
                (n * std::mem::size_of::<LigandParticle>()) as u64,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                false,
            )?;
            let res_sorted_buf = GpuBuffer::new(
                &self.ctx,
                (n * std::mem::size_of::<QueryResult>()) as u64,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                false,
            )?;
            let (vals_sorted_buf, ms) = self.run_gpu_morton_sort(&lig_in_buf, &lig_sorted_buf, n)?;
            sort_ms = ms;
            Some((lig_sorted_buf, res_sorted_buf, vals_sorted_buf))
        } else {
            None
        };

        let active_lig_buf = sort_state
            .as_ref()
            .map(|(l, _, _)| l)
            .unwrap_or(&lig_in_buf);
        let active_res_buf = sort_state
            .as_ref()
            .map(|(_, r, _)| r)
            .unwrap_or(&res_final_buf);

        let sim_push = SimPush {
            num_ligands: n as u32,
            num_instances: scene.instances.len() as u32,
            box_size: scene.box_size,
            r_cut: scene.r_cut,
            kappa: scene.kappa,
            inv_eps_r: scene.inv_eps_r,
            ligand_pad: scene.ligand_radius,
            flags,
        };

        let query_total_ms = match backend {
            QueryBackend::RtAabb => self.dispatch_rt(
                &self.pipe_rt_aabb,
                scene.shell_tlas_aabb.handle,
                scene.interact_tlas_aabb.handle,
                &scene.atom_buf,
                &scene.meta_buf,
                active_lig_buf,
                active_res_buf,
                sim_push,
                repeats,
            )?,
            QueryBackend::RtBlackwell => {
                let pipe = self.pipe_rt_lss.as_ref().ok_or_else(|| {
                    GpuError::Other("Blackwell hardware spheres not supported on this GPU".into())
                })?;
                let lss_tlas = scene.shell_tlas_lss.as_ref().ok_or_else(|| {
                    GpuError::Other(
                        "Scene was built with build_blackwell_lss=false".into(),
                    )
                })?;
                self.dispatch_rt(
                    pipe,
                    lss_tlas.handle,
                    scene.interact_tlas_aabb.handle,
                    &scene.atom_buf,
                    &scene.meta_buf,
                    active_lig_buf,
                    active_res_buf,
                    sim_push,
                    repeats,
                )?
            }
            QueryBackend::CellList => self.dispatch_cell_list(
                scene,
                active_lig_buf,
                active_res_buf,
                sim_push,
                repeats,
            )?,
        };
        let query_ms = query_total_ms / (repeats as f64);

        // Scatter results back into original caller order if Morton-sorted
        if let Some((lig_sorted_buf, res_sorted_buf, vals_sorted_buf)) = sort_state {
            let scatter_ms =
                self.run_scatter_results(&res_sorted_buf, &vals_sorted_buf, &res_final_buf, n)?;
            sort_ms += scatter_ms;
            lig_sorted_buf.destroy(&self.ctx);
            res_sorted_buf.destroy(&self.ctx);
            vals_sorted_buf.destroy(&self.ctx);
        }

        let results: Vec<QueryResult> = res_final_buf.read_vec(&self.ctx, n)?;
        lig_in_buf.destroy(&self.ctx);
        res_final_buf.destroy(&self.ctx);

        Ok((
            results,
            QueryTiming {
                sort_ms,
                query_ms,
                total_ms: sort_ms + query_ms,
            },
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_rt(
        &self,
        pipe: &ComputePipeline,
        shell_tlas: vk::AccelerationStructureKHR,
        interact_tlas: vk::AccelerationStructureKHR,
        atom_buf: &GpuBuffer,
        meta_buf: &GpuBuffer,
        lig_buf: &GpuBuffer,
        res_buf: &GpuBuffer,
        push: SimPush,
        repeats: u32,
    ) -> Result<f64, GpuError> {
        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
                descriptor_count: 2,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 4,
            },
        ];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&pool_sizes);
        let pool = unsafe { self.ctx.device.create_descriptor_pool(&pool_info, None)? };
        let layouts = [pipe.set_layout];
        let alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(&layouts);
        let dset = unsafe { self.ctx.device.allocate_descriptor_sets(&alloc)?[0] };

        let as0 = [shell_tlas];
        let mut as_w0 = vk::WriteDescriptorSetAccelerationStructureKHR::default()
            .acceleration_structures(&as0);
        let as1 = [interact_tlas];
        let mut as_w1 = vk::WriteDescriptorSetAccelerationStructureKHR::default()
            .acceleration_structures(&as1);

        let b2 = [vk::DescriptorBufferInfo::default()
            .buffer(atom_buf.buffer)
            .range(vk::WHOLE_SIZE)];
        let b3 = [vk::DescriptorBufferInfo::default()
            .buffer(meta_buf.buffer)
            .range(vk::WHOLE_SIZE)];
        let b4 = [vk::DescriptorBufferInfo::default()
            .buffer(lig_buf.buffer)
            .range(vk::WHOLE_SIZE)];
        let b5 = [vk::DescriptorBufferInfo::default()
            .buffer(res_buf.buffer)
            .range(vk::WHOLE_SIZE)];

        let mut w0 = vk::WriteDescriptorSet::default()
            .dst_set(dset)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
            .push_next(&mut as_w0);
        w0.descriptor_count = 1;
        let mut w1 = vk::WriteDescriptorSet::default()
            .dst_set(dset)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
            .push_next(&mut as_w1);
        w1.descriptor_count = 1;

        let writes = [
            w0,
            w1,
            vk::WriteDescriptorSet::default()
                .dst_set(dset)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&b2),
            vk::WriteDescriptorSet::default()
                .dst_set(dset)
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&b3),
            vk::WriteDescriptorSet::default()
                .dst_set(dset)
                .dst_binding(4)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&b4),
            vk::WriteDescriptorSet::default()
                .dst_set(dset)
                .dst_binding(5)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&b5),
        ];
        unsafe { self.ctx.device.update_descriptor_sets(&writes, &[]) };

        let groups = push.num_ligands.div_ceil(64);
        let push_bytes = bytemuck::bytes_of(&push);
        let barrier = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];

        let ms = self.ctx.submit_timed(|cmd| unsafe {
            self.ctx
                .device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
            self.ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipe.pipeline_layout,
                0,
                &[dset],
                &[],
            );
            self.ctx.device.cmd_push_constants(
                cmd,
                pipe.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                push_bytes,
            );
            for r in 0..repeats {
                self.ctx.device.cmd_dispatch(cmd, groups, 1, 1);
                if r + 1 < repeats {
                    self.ctx.device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &barrier,
                        &[],
                        &[],
                    );
                }
            }
        })?;

        unsafe { self.ctx.device.destroy_descriptor_pool(pool, None) };
        Ok(ms)
    }

    fn dispatch_cell_list(
        &self,
        scene: &BuiltScene,
        lig_buf: &GpuBuffer,
        res_buf: &GpuBuffer,
        push: SimPush,
        repeats: u32,
    ) -> Result<f64, GpuError> {
        let pipe = &self.pipe_cell_list;
        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 7,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: 1,
            },
        ];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&pool_sizes);
        let pool = unsafe { self.ctx.device.create_descriptor_pool(&pool_info, None)? };
        let layouts = [pipe.set_layout];
        let dset = unsafe {
            self.ctx.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&layouts),
            )?[0]
        };

        let bufs = [
            &scene.atom_buf,
            &scene.meta_buf,
            &scene.bound_buf,
            &scene.cell_start_buf,
            &scene.cell_inst_buf,
            lig_buf,
            res_buf,
            &scene.grid_uniform_buf,
        ];
        let infos: Vec<[vk::DescriptorBufferInfo; 1]> = bufs
            .iter()
            .map(|b| {
                [vk::DescriptorBufferInfo::default()
                    .buffer(b.buffer)
                    .range(vk::WHOLE_SIZE)]
            })
            .collect();
        let writes: Vec<vk::WriteDescriptorSet> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(dset)
                    .dst_binding(i as u32)
                    .descriptor_type(if i == 7 {
                        vk::DescriptorType::UNIFORM_BUFFER
                    } else {
                        vk::DescriptorType::STORAGE_BUFFER
                    })
                    .buffer_info(info)
            })
            .collect();
        unsafe { self.ctx.device.update_descriptor_sets(&writes, &[]) };

        let groups = push.num_ligands.div_ceil(64);
        let push_bytes = bytemuck::bytes_of(&push);
        let barrier = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];

        let ms = self.ctx.submit_timed(|cmd| unsafe {
            self.ctx
                .device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
            self.ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipe.pipeline_layout,
                0,
                &[dset],
                &[],
            );
            self.ctx.device.cmd_push_constants(
                cmd,
                pipe.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                push_bytes,
            );
            for r in 0..repeats {
                self.ctx.device.cmd_dispatch(cmd, groups, 1, 1);
                if r + 1 < repeats {
                    self.ctx.device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &barrier,
                        &[],
                        &[],
                    );
                }
            }
        })?;

        unsafe { self.ctx.device.destroy_descriptor_pool(pool, None) };
        Ok(ms)
    }

    fn run_gpu_morton_sort(
        &self,
        lig_in: &GpuBuffer,
        lig_sorted: &GpuBuffer,
        n: usize,
    ) -> Result<(GpuBuffer, f64), GpuError> {
        let num_groups = (n as u32).div_ceil(256);
        let u32_bytes = (n * 4) as u64;
        let hist_bytes = (num_groups as u64) * 256 * 4;

        let keys_a = GpuBuffer::new(
            &self.ctx,
            u32_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            false,
        )?;
        let keys_b = GpuBuffer::new(
            &self.ctx,
            u32_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            false,
        )?;
        let vals_a = GpuBuffer::new(
            &self.ctx,
            u32_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            false,
        )?;
        let vals_b = GpuBuffer::new(
            &self.ctx,
            u32_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            false,
        )?;
        let hist_buf = GpuBuffer::new(
            &self.ctx,
            hist_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            false,
        )?;

        // Allocate descriptor sets for: keys, 4x(hist, prefix, scatter), gather = 14 sets
        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 64,
        }];
        let pool = unsafe {
            self.ctx.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(16)
                    .pool_sizes(&pool_sizes),
                None,
            )?
        };

        let ds_morton = self.alloc_storage_set(pool, &self.pipe_morton_keys, &[lig_in, &keys_a, &vals_a])?;
        let ds_hist_a = self.alloc_storage_set(pool, &self.pipe_radix_hist, &[&keys_a, &hist_buf])?;
        let ds_hist_b = self.alloc_storage_set(pool, &self.pipe_radix_hist, &[&keys_b, &hist_buf])?;
        let ds_prefix = self.alloc_storage_set(pool, &self.pipe_radix_prefix, &[&hist_buf])?;
        let ds_scat_ab = self.alloc_storage_set(
            pool,
            &self.pipe_radix_scatter,
            &[&keys_a, &vals_a, &hist_buf, &keys_b, &vals_b],
        )?;
        let ds_scat_ba = self.alloc_storage_set(
            pool,
            &self.pipe_radix_scatter,
            &[&keys_b, &vals_b, &hist_buf, &keys_a, &vals_a],
        )?;
        // After 4 passes (0, 8, 16, 24), result is back in keys_a / vals_a!
        let ds_gather = self.alloc_storage_set(
            pool,
            &self.pipe_gather_ligands,
            &[lig_in, &vals_a, lig_sorted],
        )?;

        let barrier = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
        let mem_barrier = |cmd: vk::CommandBuffer| unsafe {
            self.ctx.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &barrier,
                &[],
                &[],
            );
        };

        let ms = self.ctx.submit_timed(|cmd| unsafe {
            let sp0 = SortPush {
                num_items: n as u32,
                num_groups,
                bit_shift: 0,
                _pad: 0,
            };
            // 1. Compute 30-bit 3D Morton keys
            self.bind_and_dispatch(cmd, &self.pipe_morton_keys, ds_morton, &sp0, num_groups);
            mem_barrier(cmd);

            // 2. 4 passes of 8-bit stable radix sort (bits 0, 8, 16, 24)
            for pass in 0u32..4u32 {
                let sp = SortPush {
                    num_items: n as u32,
                    num_groups,
                    bit_shift: pass * 8,
                    _pad: 0,
                };
                let (d_hist, d_scat) = if pass % 2 == 0 {
                    (ds_hist_a, ds_scat_ab)
                } else {
                    (ds_hist_b, ds_scat_ba)
                };
                self.bind_and_dispatch(cmd, &self.pipe_radix_hist, d_hist, &sp, num_groups);
                mem_barrier(cmd);
                self.bind_and_dispatch(cmd, &self.pipe_radix_prefix, ds_prefix, &sp, 1);
                mem_barrier(cmd);
                self.bind_and_dispatch(cmd, &self.pipe_radix_scatter, d_scat, &sp, num_groups);
                mem_barrier(cmd);
            }

            // 3. Gather ligands into contiguous Morton-sorted order
            self.bind_and_dispatch(cmd, &self.pipe_gather_ligands, ds_gather, &sp0, num_groups);
        })?;

        unsafe { self.ctx.device.destroy_descriptor_pool(pool, None) };
        keys_a.destroy(&self.ctx);
        keys_b.destroy(&self.ctx);
        vals_b.destroy(&self.ctx);
        hist_buf.destroy(&self.ctx);

        Ok((vals_a, ms))
    }

    fn run_scatter_results(
        &self,
        res_sorted: &GpuBuffer,
        vals_sorted: &GpuBuffer,
        res_final: &GpuBuffer,
        n: usize,
    ) -> Result<f64, GpuError> {
        let num_groups = (n as u32).div_ceil(256);
        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 3,
        }];
        let pool = unsafe {
            self.ctx.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&pool_sizes),
                None,
            )?
        };
        let ds = self.alloc_storage_set(
            pool,
            &self.pipe_scatter_results,
            &[res_sorted, vals_sorted, res_final],
        )?;
        let sp = SortPush {
            num_items: n as u32,
            num_groups,
            bit_shift: 0,
            _pad: 0,
        };
        let ms = self.ctx.submit_timed(|cmd| unsafe {
            self.bind_and_dispatch(cmd, &self.pipe_scatter_results, ds, &sp, num_groups);
        })?;
        unsafe { self.ctx.device.destroy_descriptor_pool(pool, None) };
        Ok(ms)
    }

    fn alloc_storage_set(
        &self,
        pool: vk::DescriptorPool,
        pipe: &ComputePipeline,
        bufs: &[&GpuBuffer],
    ) -> Result<vk::DescriptorSet, GpuError> {
        let layouts = [pipe.set_layout];
        let ds = unsafe {
            self.ctx.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&layouts),
            )?[0]
        };
        let infos: Vec<[vk::DescriptorBufferInfo; 1]> = bufs
            .iter()
            .map(|b| {
                [vk::DescriptorBufferInfo::default()
                    .buffer(b.buffer)
                    .range(vk::WHOLE_SIZE)]
            })
            .collect();
        let writes: Vec<vk::WriteDescriptorSet> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(ds)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(info)
            })
            .collect();
        unsafe { self.ctx.device.update_descriptor_sets(&writes, &[]) };
        Ok(ds)
    }

    unsafe fn bind_and_dispatch(
        &self,
        cmd: vk::CommandBuffer,
        pipe: &ComputePipeline,
        ds: vk::DescriptorSet,
        push: &SortPush,
        groups: u32,
    ) {
        unsafe {
            self.ctx
                .device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
            self.ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipe.pipeline_layout,
                0,
                &[ds],
                &[],
            );
            self.ctx.device.cmd_push_constants(
                cmd,
                pipe.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(push),
            );
            self.ctx.device.cmd_dispatch(cmd, groups, 1, 1);
        }
    }
}

impl Drop for ActiveSiteEngine {
    fn drop(&mut self) {
        if let Some(s) = self.scene.take() {
            s.destroy(&self.ctx);
        }
        // Pipelines must be destroyed before ctx drops (we swap dummy or rely on manual cleanup).
        // Note: Rust drops fields in declaration order, so ctx would drop first unless we destroy here.
        let dummy = || ComputePipeline {
            set_layout: vk::DescriptorSetLayout::null(),
            pipeline_layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
        };
        std::mem::replace(&mut self.pipe_rt_aabb, dummy()).destroy(&self.ctx);
        if let Some(p) = self.pipe_rt_lss.take() {
            p.destroy(&self.ctx);
        }
        std::mem::replace(&mut self.pipe_cell_list, dummy()).destroy(&self.ctx);
        std::mem::replace(&mut self.pipe_morton_keys, dummy()).destroy(&self.ctx);
        std::mem::replace(&mut self.pipe_radix_hist, dummy()).destroy(&self.ctx);
        std::mem::replace(&mut self.pipe_radix_prefix, dummy()).destroy(&self.ctx);
        std::mem::replace(&mut self.pipe_radix_scatter, dummy()).destroy(&self.ctx);
        std::mem::replace(&mut self.pipe_gather_ligands, dummy()).destroy(&self.ctx);
        std::mem::replace(&mut self.pipe_scatter_results, dummy()).destroy(&self.ctx);
    }
}

fn max_col_scale(m: &[[f32; 4]; 3]) -> f32 {
    let mut s = 0.0f32;
    for c in 0..3 {
        let len = (m[0][c] * m[0][c] + m[1][c] * m[1][c] + m[2][c] * m[2][c]).sqrt();
        s = s.max(len);
    }
    s.max(1e-6)
}

/// Invert a general 3x4 affine transform `[M | t]` -> `[M^-1 | -M^-1 t]`.
fn invert_affine_3x4(m: &[[f32; 4]; 3]) -> [[f32; 4]; 3] {
    let a = m[0][0] as f64;
    let b = m[0][1] as f64;
    let c = m[0][2] as f64;
    let d = m[1][0] as f64;
    let e = m[1][1] as f64;
    let f = m[1][2] as f64;
    let g = m[2][0] as f64;
    let h = m[2][1] as f64;
    let i = m[2][2] as f64;

    let c00 = e * i - f * h;
    let c01 = -(d * i - f * g);
    let c02 = d * h - e * g;
    let det = a * c00 + b * c01 + c * c02;
    let inv_det = if det.abs() > 1e-18 { 1.0 / det } else { 1.0 };

    let r = [
        [c00 * inv_det, -(b * i - c * h) * inv_det, (b * f - c * e) * inv_det],
        [c01 * inv_det, (a * i - c * g) * inv_det, -(a * f - c * d) * inv_det],
        [c02 * inv_det, -(a * h - b * g) * inv_det, (a * e - b * d) * inv_det],
    ];
    let tx = m[0][3] as f64;
    let ty = m[1][3] as f64;
    let tz = m[2][3] as f64;
    [
        [
            r[0][0] as f32,
            r[0][1] as f32,
            r[0][2] as f32,
            -(r[0][0] * tx + r[0][1] * ty + r[0][2] * tz) as f32,
        ],
        [
            r[1][0] as f32,
            r[1][1] as f32,
            r[1][2] as f32,
            -(r[1][0] * tx + r[1][1] * ty + r[1][2] * tz) as f32,
        ],
        [
            r[2][0] as f32,
            r[2][1] as f32,
            r[2][2] as f32,
            -(r[2][0] * tx + r[2][1] * ty + r[2][2] * tz) as f32,
        ],
    ]
}
