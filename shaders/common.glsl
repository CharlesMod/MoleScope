// Shared std430 data structures and exact physics primitives for MoleScope.
// Every backend (cell_list, rt_aabb, rt_lss) evaluates the exact same math.

struct AtomSphere {
    vec4 pos_radius;   // [x, y, z, vdw_radius_A] in species local frame
    vec4 props;        // [charge_e, epsilon_kcal, flags_f32, atom_type_f32]
};

struct LigandParticle {
    uint ix;
    uint iy;
    uint iz;
    float radius;      // ligand steric radius (Å)
    vec4 disp_charge;  // [dx, dy, dz (Å), charge_e]
};

struct QueryResult {
    vec4 force_energy; // [fx, fy, fz (kcal/mol/Å), energy (kcal/mol)]
    float t_hit;       // earliest CCD hit fraction in [0, 1], or 2.0 if no hit
    uint hit_instance; // instance custom_id, or 0xFFFFFFFF if no hit
    uint hit_atom;     // atom index within species BLAS, or 0xFFFFFFFF if no hit
    uint neighbor_cnt; // count of receptor atoms within interaction cutoff
};

struct InstanceMeta {
    vec4 w2l_row0;     // world -> local affine matrix rows (3x4)
    vec4 w2l_row1;
    vec4 w2l_row2;
    uint atom_offset;
    uint atom_count;
    uint species_id;
    uint flags;
};

#ifndef NO_SIM_PUSH
// Push constants shared across query kernels (32 bytes).
layout(push_constant) uniform SimPush {
    uint num_ligands;
    uint num_instances;
    float box_size;        // cubic box edge length in model units (Å for ribosome)
    float r_cut;           // short-range interaction cutoff beyond steric contact (Å)
    float kappa;           // Debye-Huckel inverse screening length (Å^-1, ~0.125 @ 150mM salt)
    float inv_eps_r;       // 1 / dielectric constant (1 / 78.5 for water)
    float ligand_pad;      // ligand radius baked into BLAS inflation
    uint flags;            // bit 0 = run_forces, bit 1 = advance_positions
} pc;
#endif

const float COULOMB_KCAL_A = 332.0637; // e^2 / (4 pi eps_0) in kcal·Å / (mol·e^2)
const float INV_U32_MAX_P1 = 2.3283064365386963e-10; // 2^-32

vec3 fixed_to_world(uvec3 ipos, float box_size) {
    return vec3(ipos) * (box_size * INV_U32_MAX_P1);
}

uvec3 world_to_fixed(vec3 pos, float box_size) {
    vec3 frac = fract(pos / box_size);
    return uvec3(frac * 4294967296.0);
}

// Transform point or vector using 3x4 row-major world->local matrix.
vec3 xform_point(InstanceMeta m, vec3 p) {
    return vec3(
        dot(m.w2l_row0.xyz, p) + m.w2l_row0.w,
        dot(m.w2l_row1.xyz, p) + m.w2l_row1.w,
        dot(m.w2l_row2.xyz, p) + m.w2l_row2.w
    );
}

vec3 xform_vec_transposed(InstanceMeta m, vec3 v_local) {
    // For rigid rotation R = (w2l)^T, R * v_local = row0*vx + row1*vy + row2*vz
    return m.w2l_row0.xyz * v_local.x
         + m.w2l_row1.xyz * v_local.y
         + m.w2l_row2.xyz * v_local.z;
}

// Exact ray-sphere intersection for ray P(t) = ro + t * rd, t in [t_min, t_max].
// Returns true and sets t_hit to earliest intersection in [t_min, t_max].
bool intersect_sphere(vec3 ro, vec3 rd, vec3 center, float radius, float t_min, float t_max, out float t_hit) {
    vec3 oc = ro - center;
    float a = dot(rd, rd);
    if (a < 1e-20) return false;
    float b = dot(oc, rd);
    float c = dot(oc, oc) - radius * radius;
    float disc = b * b - a * c;
    if (disc < 0.0) return false;
    float sq = sqrt(disc);
    float inv_a = 1.0 / a;
    float t0 = (-b - sq) * inv_a;
    if (t0 >= t_min && t0 <= t_max) {
        t_hit = t0;
        return true;
    }
    // Check starting inside sphere (t0 < t_min < t1): treat as immediate contact at t_min.
    float t1 = (-b + sq) * inv_a;
    if (t0 < t_min && t1 >= t_min) {
        t_hit = t_min;
        return true;
    }
    return false;
}

// Exact short-range active-site & protein-interface force/energy between query atom
// (at p_local, radius r_lig, charge q_lig, chem_class q_class) and receptor atom `a`.
// When `use_velcro` is true, adds implicit-solvent hydrophobic (C/S-C/S), H-bond (N-O),
// and van der Waals dispersion attraction in [sigma, sigma + r_hyd] so subunits physically
// self-stitch in water without any target-coordinate cheating.
// Returns vec4(fx_local, fy_local, fz_local, energy_kcal).
vec4 pair_force_energy_ex(
    vec3 p_local, float r_lig, float q_lig, int q_class,
    AtomSphere a, float r_cut, float kappa, float inv_eps_r, bool use_velcro
) {
    vec3 d = p_local - a.pos_radius.xyz; // points receptor atom -> query atom
    float r2 = dot(d, d);
    float sigma = a.pos_radius.w + r_lig;
    float r_max = sigma + r_cut;
    if (r2 >= r_max * r_max) {
        return vec4(0.0);
    }
    float r = max(sqrt(r2), 0.5);
    float inv_r = 1.0 / r;

    // 1. Screened Debye-Huckel electrostatics: E = C * q_i * q_j * exp(-kappa * r) / (eps_r * r)
    float q_prod = q_lig * a.props.x;
    float exp_kr = exp(-kappa * r);
    float e_dh = (COULOMB_KCAL_A * inv_eps_r) * q_prod * exp_kr * inv_r;
    float f_dh_mag = e_dh * (inv_r + kappa);

    // 2. Stiff 1.0x steric exclusion (true lock-and-key shape complementarity; N-O H-bonds allowed to 2.85 A).
    int a_class = int(a.props.w + 0.5);
    bool is_hbond = use_velcro && ((q_class == 2 && a_class == 3) || (q_class == 3 && a_class == 2));
    float sigma_eff = is_hbond ? 2.85 : sigma;

    float e_st = 0.0;
    float f_st_mag = 0.0;
    if (r < sigma_eff) {
        float pen = sigma_eff - r;
        float k_rep = 45.0 * max(a.props.y, 0.25); // stiff enough to keep clashes near 0
        e_st = 0.5 * k_rep * pen * pen;
        f_st_mag = k_rep * pen;
    }

    // 3. Short-range implicit-solvent hydrophobic + H-bond velcro (r_hyd = 3.8 A):
    //    Short range rewards exact atomic shape complementarity without collapsing hollow rings.
    float e_vel = 0.0;
    float f_vel_mag = 0.0;
    if (use_velcro) {
        float eps_w = 0.06; // weak generic dispersion
        if (q_class == 1 && a_class == 1) {
            eps_w = 0.48;   // hydrophobic C/S - C/S (water entropy)
        } else if (is_hbond) {
            eps_w = 0.65;   // polar H-bond N - O complementarity
        }
        float r_hyd = min(r_cut, 3.8);
        if (r < sigma_eff) {
            e_vel = -eps_w;
        } else if (r < sigma_eff + r_hyd) {
            float u = (r - sigma_eff) / r_hyd;
            float ang = 1.5707963 * u;
            float c = cos(ang);
            float s = sin(ang);
            e_vel = -eps_w * c * c;
            f_vel_mag = -eps_w * (3.14159265 / r_hyd) * c * s;
        }
    }

    float f_mag = f_dh_mag + f_st_mag + f_vel_mag;
    return vec4(d * (f_mag * inv_r), e_dh + e_st + e_vel);
}

vec4 pair_force_energy(vec3 p_local, float r_lig, float q_lig, AtomSphere a, float r_cut, float kappa, float inv_eps_r) {
    return pair_force_energy_ex(p_local, r_lig, q_lig, 0, a, r_cut, kappa, inv_eps_r, false);
}

// 30-bit 3D Morton code (10 bits per axis) directly from uint32 fixed-point coordinates.
uint expand_bits_10(uint v) {
    v = (v | (v << 16u)) & 0x030000FFu;
    v = (v | (v <<  8u)) & 0x0300F00Fu;
    v = (v | (v <<  4u)) & 0x030C30C3u;
    v = (v | (v <<  2u)) & 0x09249249u;
    return v;
}

uint morton3d_u32(uvec3 ipos) {
    uint x = ipos.x >> 22u;
    uint y = ipos.y >> 22u;
    uint z = ipos.z >> 22u;
    return expand_bits_10(x) | (expand_bits_10(y) << 1u) | (expand_bits_10(z) << 2u);
}
