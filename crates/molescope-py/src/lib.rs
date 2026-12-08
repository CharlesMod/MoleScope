use molescope_core::device::GpuContext;
use molescope_core::engine::{ActiveSiteEngine, QueryBackend};
use molescope_core::types::{AtomSphere, DomainInstance, LigandParticle};
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[pyfunction]
fn device_info(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let ctx = GpuContext::new().map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let info = &ctx.info;
    let d = PyDict::new(py);
    d.set_item("name", &info.name)?;
    d.set_item("api_version", &info.api_version)?;
    d.set_item("vram_mb", info.vram_mb)?;
    d.set_item("has_ray_query", info.has_ray_query)?;
    d.set_item("has_accel_struct", info.has_accel_struct)?;
    d.set_item("has_blackwell_spheres", info.has_blackwell_spheres)?;
    d.set_item("has_invocation_reorder", info.has_invocation_reorder)?;
    d.set_item("has_cooperative_matrix", info.has_cooperative_matrix)?;
    d.set_item("timestamp_period_ns", info.timestamp_period_ns)?;
    Ok(d.into())
}

#[pyclass(unsendable)]
struct PyActiveSiteEngine {
    inner: ActiveSiteEngine,
}

#[pymethods]
impl PyActiveSiteEngine {
    #[new]
    fn new() -> PyResult<Self> {
        let inner =
            ActiveSiteEngine::new().map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    fn device_info(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let info = &self.inner.ctx.info;
        let d = PyDict::new(py);
        d.set_item("name", &info.name)?;
        d.set_item("api_version", &info.api_version)?;
        d.set_item("vram_mb", info.vram_mb)?;
        d.set_item("has_ray_query", info.has_ray_query)?;
        d.set_item("has_accel_struct", info.has_accel_struct)?;
        d.set_item("has_blackwell_spheres", info.has_blackwell_spheres)?;
        d.set_item("has_invocation_reorder", info.has_invocation_reorder)?;
        d.set_item("has_cooperative_matrix", info.has_cooperative_matrix)?;
        d.set_item("timestamp_period_ns", info.timestamp_period_ns)?;
        Ok(d.into())
    }

    /// Register a sphere species from an (N, 8) float32 array:
    /// `[x, y, z, vdw_radius, charge_e, epsilon_kcal, flags, atom_type]`.
    fn add_sphere_species(&mut self, atoms: PyReadonlyArray2<'_, f32>) -> PyResult<u32> {
        let view = atoms.as_array();
        if view.ncols() != 8 {
            return Err(PyValueError::new_err("atoms must have shape (N, 8) float32"));
        }
        let slice = view
            .as_slice()
            .ok_or_else(|| PyValueError::new_err("atoms must be C-contiguous"))?;
        let packed: Vec<AtomSphere> = slice
            .chunks_exact(8)
            .map(|c| AtomSphere {
                pos_radius: [c[0], c[1], c[2], c[3]],
                props: [c[4], c[5], c[6], c[7]],
            })
            .collect();
        self.inner
            .add_sphere_species(packed)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    /// Register a triangle mesh species (cryo-ET cristae, cell, tissue, organ).
    fn add_mesh_species(
        &mut self,
        vertices: PyReadonlyArray2<'_, f32>,
        indices: PyReadonlyArray1<'_, u32>,
    ) -> PyResult<u32> {
        let v = vertices.as_array();
        if v.ncols() != 3 {
            return Err(PyValueError::new_err("vertices must have shape (V, 3) float32"));
        }
        let v_slice = v
            .as_slice()
            .ok_or_else(|| PyValueError::new_err("vertices must be C-contiguous"))?;
        let verts: Vec<[f32; 3]> = v_slice.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        let idxs = indices
            .as_slice()
            .map_err(|_| PyValueError::new_err("indices must be C-contiguous"))?
            .to_vec();
        self.inner
            .add_mesh_species(verts, idxs)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    /// Build shared BLASes, TLASes, and instanced spatial hash grid.
    /// `species_ids`: (M,) uint32, `transforms`: (M, 3, 4) float32 row-major local->world.
    #[pyo3(signature = (species_ids, transforms, box_size, ligand_radius=2.0, r_cut=5.0, kappa=0.125, eps_r=78.5, build_blackwell_lss=true))]
    fn build_scene(
        &mut self,
        py: Python<'_>,
        species_ids: PyReadonlyArray1<'_, u32>,
        transforms: PyReadonlyArray3<'_, f32>,
        box_size: f32,
        ligand_radius: f32,
        r_cut: f32,
        kappa: f32,
        eps_r: f32,
        build_blackwell_lss: bool,
    ) -> PyResult<Py<PyDict>> {
        let sids = species_ids
            .as_slice()
            .map_err(|_| PyValueError::new_err("species_ids must be contiguous"))?;
        let tf = transforms.as_array();
        if tf.shape()[0] != sids.len() || tf.shape()[1] != 3 || tf.shape()[2] != 4 {
            return Err(PyValueError::new_err(
                "transforms must have shape (M, 3, 4) float32 matching species_ids",
            ));
        }
        let tf_slice = tf
            .as_slice()
            .ok_or_else(|| PyValueError::new_err("transforms must be C-contiguous"))?;

        let instances: Vec<DomainInstance> = sids
            .iter()
            .enumerate()
            .map(|(i, &sid)| {
                let base = i * 12;
                DomainInstance {
                    species_id: sid,
                    transform: [
                        [tf_slice[base], tf_slice[base + 1], tf_slice[base + 2], tf_slice[base + 3]],
                        [tf_slice[base + 4], tf_slice[base + 5], tf_slice[base + 6], tf_slice[base + 7]],
                        [tf_slice[base + 8], tf_slice[base + 9], tf_slice[base + 10], tf_slice[base + 11]],
                    ],
                    custom_id: i as u32,
                }
            })
            .collect();

        let stats = self
            .inner
            .build_scene(
                instances,
                box_size,
                ligand_radius,
                r_cut,
                kappa,
                eps_r,
                build_blackwell_lss,
            )
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

        let d = PyDict::new(py);
        d.set_item("species_count", stats.species_count)?;
        d.set_item("total_unique_atoms", stats.total_unique_atoms)?;
        d.set_item("instance_count", stats.instance_count)?;
        d.set_item("effective_atom_count", stats.effective_atom_count)?;
        d.set_item("blas_aabb_bytes", stats.blas_aabb_bytes)?;
        d.set_item("blas_lss_bytes", stats.blas_lss_bytes)?;
        d.set_item("blas_interact_bytes", stats.blas_interact_bytes)?;
        d.set_item("tlas_aabb_bytes", stats.tlas_aabb_bytes)?;
        d.set_item("tlas_lss_bytes", stats.tlas_lss_bytes)?;
        d.set_item("tlas_interact_bytes", stats.tlas_interact_bytes)?;
        d.set_item("cell_grid_bytes", stats.cell_grid_bytes)?;
        Ok(d.into())
    }

    /// Fast in-place hardware TLAS refit for articulated domain motion (returns GPU ms).
    fn refit_transforms(&mut self, transforms: PyReadonlyArray3<'_, f32>) -> PyResult<f64> {
        let tf = transforms.as_array();
        if tf.shape()[1] != 3 || tf.shape()[2] != 4 {
            return Err(PyValueError::new_err("transforms must have shape (M, 3, 4)"));
        }
        let s = tf
            .as_slice()
            .ok_or_else(|| PyValueError::new_err("transforms must be C-contiguous"))?;
        let m = tf.shape()[0];
        let mut out = Vec::with_capacity(m);
        for i in 0..m {
            let b = i * 12;
            out.push([
                [s[b], s[b + 1], s[b + 2], s[b + 3]],
                [s[b + 4], s[b + 5], s[b + 6], s[b + 7]],
                [s[b + 8], s[b + 9], s[b + 10], s[b + 11]],
            ]);
        }
        self.inner
            .refit_transforms(&out)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    /// Run active-site CCD + optional short-range force queries.
    ///
    /// `positions`: (N, 3) float32 in `[0, box_size)` (converted to `int32` fixed-point),
    /// `displacements`: (N, 3) float32 in Å,
    /// `radii`: (N,) float32 in Å,
    /// `charges`: (N,) float32 in e,
    /// `backend`: "cell_list" | "rt_aabb" | "rt_blackwell".
    #[pyo3(signature = (positions, displacements, radii, charges, box_size, backend="rt_aabb", morton_sort=true, run_forces=true, repeats=1, hydrophobic_velcro=false, exclude_self_instance=false))]
    fn query_batch(
        &self,
        py: Python<'_>,
        positions: PyReadonlyArray2<'_, f32>,
        displacements: PyReadonlyArray2<'_, f32>,
        radii: PyReadonlyArray1<'_, f32>,
        charges: PyReadonlyArray1<'_, f32>,
        box_size: f32,
        backend: &str,
        morton_sort: bool,
        run_forces: bool,
        repeats: u32,
        hydrophobic_velcro: bool,
        exclude_self_instance: bool,
    ) -> PyResult<Py<PyDict>> {
        let be = match backend {
            "cell_list" => QueryBackend::CellList,
            "rt_aabb" => QueryBackend::RtAabb,
            "rt_blackwell" => QueryBackend::RtBlackwell,
            other => {
                return Err(PyValueError::new_err(format!(
                    "Unknown backend '{other}' (expected cell_list | rt_aabb | rt_blackwell)"
                )))
            }
        };

        let pos = positions.as_array();
        let disp = displacements.as_array();
        let rad = radii
            .as_slice()
            .map_err(|_| PyValueError::new_err("radii must be contiguous"))?;
        let chg = charges
            .as_slice()
            .map_err(|_| PyValueError::new_err("charges must be contiguous"))?;

        let n = pos.shape()[0];
        if pos.shape()[1] != 3 || disp.shape()[0] != n || disp.shape()[1] != 3 || rad.len() != n || chg.len() != n {
            return Err(PyValueError::new_err("Mismatched ligand input array shapes"));
        }
        let ps = pos
            .as_slice()
            .ok_or_else(|| PyValueError::new_err("positions must be contiguous"))?;
        let ds = disp
            .as_slice()
            .ok_or_else(|| PyValueError::new_err("displacements must be contiguous"))?;

        let scale = 4294967296.0f64 / (box_size as f64);
        let ligands: Vec<LigandParticle> = (0..n)
            .map(|i| {
                let to_u32 = |v: f32| -> u32 {
                    let wrapped = (v as f64).rem_euclid(box_size as f64);
                    ((wrapped * scale).floor() as u64 & 0xFFFF_FFFF) as u32
                };
                LigandParticle {
                    ipos: [to_u32(ps[i * 3]), to_u32(ps[i * 3 + 1]), to_u32(ps[i * 3 + 2])],
                    radius: rad[i],
                    disp_charge: [ds[i * 3], ds[i * 3 + 1], ds[i * 3 + 2], chg[i]],
                }
            })
            .collect();

        let mut flags = if run_forces { 1u32 } else { 0u32 };
        if hydrophobic_velcro {
            flags |= 2u32;
        }
        if exclude_self_instance {
            flags |= 4u32;
        }
        let (results, timing) = self
            .inner
            .query_batch_with_flags(&ligands, be, morton_sort, flags, repeats)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

        let mut forces = Vec::with_capacity(n * 3);
        let mut energies = Vec::with_capacity(n);
        let mut t_hits = Vec::with_capacity(n);
        let mut hit_inst = Vec::with_capacity(n);
        let mut hit_atom = Vec::with_capacity(n);
        let mut nbr_cnt = Vec::with_capacity(n);

        for r in &results {
            forces.push(r.force_energy[0]);
            forces.push(r.force_energy[1]);
            forces.push(r.force_energy[2]);
            energies.push(r.force_energy[3]);
            t_hits.push(r.t_hit);
            hit_inst.push(r.hit_instance_id);
            hit_atom.push(r.hit_atom_id);
            nbr_cnt.push(r.neighbor_count);
        }

        let d = PyDict::new(py);
        d.set_item("forces", PyArray2::from_vec2(py, &forces.chunks(3).map(|c| c.to_vec()).collect::<Vec<_>>())?)?;
        d.set_item("energies", PyArray1::from_vec(py, energies))?;
        d.set_item("t_hit", PyArray1::from_vec(py, t_hits))?;
        d.set_item("hit_instance", PyArray1::from_vec(py, hit_inst))?;
        d.set_item("hit_atom", PyArray1::from_vec(py, hit_atom))?;
        d.set_item("neighbor_count", PyArray1::from_vec(py, nbr_cnt))?;
        d.set_item("sort_ms", timing.sort_ms)?;
        d.set_item("query_ms", timing.query_ms)?;
        d.set_item("total_ms", timing.total_ms)?;
        Ok(d.into())
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(device_info, m)?)?;
    m.add_class::<PyActiveSiteEngine>()?;
    Ok(())
}
