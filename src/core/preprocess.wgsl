// preprocess compute pass. One invocation per splat.
// Prepended at pipeline creation: src/shaders/camera.wgsl, src/core/splat2d.wgsl.
// Layouts: src/gpu/layout.ts. Wiring: src/gpu/splat-renderer.ts.
//
// Reads the raw splat attributes and the camera; writes one Splat2D per splat plus
// the (key, value) pairs that the radix sort orders.

override WG_SIZE: u32 = 256u;

const INVALID_SORT_KEY = 0xFFFFFFFFu;

// Spherical harmonic coefficients
// Degree 0
const SH_C0: f32 = 0.28209479177387814;
// Degree 1
const SH_C1: f32 = 0.4886025119029199;
// Degree 2
const SH_C2_0: f32 = 1.0925484305920792;
const SH_C2_1: f32 = -1.0925484305920792;
const SH_C2_2: f32 = 0.31539156525252005;
const SH_C2_3: f32 = -1.0925484305920792;
const SH_C2_4: f32 = 0.5462742152960396;
// Degree 3
const SH_C3_0: f32 = -0.5900435899266435;
const SH_C3_1: f32 = 2.890611442640554;
const SH_C3_2: f32 = -0.4570457994644658;
const SH_C3_3: f32 = 0.3731763325901154;
const SH_C3_4: f32 = -0.4570457994644658;
const SH_C3_5: f32 = 1.445305721320277;
const SH_C3_6: f32 = -0.5900435899266435;

struct PreprocessParams {
  count: u32,       // number of splats
  shDegree: u32,    // 0..3; sh has 3 * (shDegree+1)^2 floats per splat
  _pad0: u32,
  _pad1: u32,
}

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<uniform> params: PreprocessParams;

// Raw attributes, as stored in the .ply (see layout.ts for indexing and activations).
@group(1) @binding(0) var<storage, read> position: array<f32>;   // 3 per splat
@group(1) @binding(1) var<storage, read> scale: array<f32>;      // 3 per splat, log-space
@group(1) @binding(2) var<storage, read> rotation: array<f32>;   // 4 per splat, (w, x, y, z), unnormalized
@group(1) @binding(3) var<storage, read> opacity: array<f32>;    // 1 per splat, logit
@group(1) @binding(4) var<storage, read> sh: array<f32>;         // 3 * (shDegree+1)^2 per splat, [coeff][rgb]

@group(2) @binding(0) var<storage, read_write> splats2d: array<Splat2D>;
@group(2) @binding(1) var<storage, read_write> sortKeys: array<u32>;    // radix sort input keys
@group(2) @binding(2) var<storage, read_write> sortValues: array<u32>;  // radix sort input values (splat indices)

@compute @workgroup_size(WG_SIZE)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  // Dispatch contract: the TS side dispatches in 2D when more than 65535 workgroups are needed.
  let i = gid.x + gid.y * nwg.x * WG_SIZE;
  if (i >= params.count) { return; }

  sortValues[i] = i;

  // activations (scale, rotation, opacity) — see layout.ts.
  let base = i * 3;
  let base_rot = i * 4;
  let scale = exp(vec3f(scale[base], scale[base+1], scale[base+2]));
  let rot = normalize(vec4f(rotation[base_rot + 1], rotation[base_rot+2], rotation[base_rot+3], rotation[base_rot]));
  let opacity = sigmoid(opacity[i]);

  // 3D covariance from scale + rotation.
  // Σ = R S Sᵀ Rᵀ
  let scale_m = mat3x3(vec3f(scale.x, 0.0, 0.0),
                       vec3f(0.0, scale.y, 0.0),
                       vec3f(0.0, 0.0, scale.z));

  let rot_m = mat3x3(vec3f(1.0 - 2.0 * (rot.y * rot.y + rot.z * rot.z), 2.0 * (rot.x * rot.y + rot.z * rot.w), 2.0 * (rot.x * rot.z - rot.y * rot.w)),
                     vec3f(2.0 * (rot.x * rot.y - rot.z * rot.w), 1.0 - 2.0 * (rot.x * rot.x + rot.z * rot.z), 2.0 * (rot.y * rot.z + rot.x * rot.w)),
                     vec3f(2.0 * (rot.x * rot.z + rot.y * rot.w), 2.0 * (rot.y * rot.z - rot.x * rot.w), 1.0 - 2.0 * (rot.x * rot.x + rot.y * rot.y)));

  let rs_m = rot_m * scale_m;
  let cov_m = rs_m * transpose(rs_m);

  // transform to view space; cull splats outside the frustum (radius = 0).
  // Remember: view space looks down -Z, so visible points have negative z.
  let splat_pos = vec3f(position[base], position[base+1], position[base+2]);
  let splat_view = camera.view * vec4f(splat_pos.xyz, 1.0);
  let depth = -splat_view.z;
  let near = camera.proj[3][2] / camera.proj[2][2];

  // cull splats
  if (depth < near) {
    splats2d[i].radius = 0;
    sortKeys[i] = INVALID_SORT_KEY;
    return; 
  }

  // project the covariance to 2D (EWA splatting: Zwicker et al. 2001; 3DGS paper eq. 5),
  // then compute the conic and a screen-space radius.
  // Σ₂ = J W Σ Wᵀ Jᵀ
  let view_m = mat3x3(camera.view[0].xyz, camera.view[1].xyz, camera.view[2].xyz);
  let limxy = (camera.viewport * 1.3) / (2 * camera.focal);
  let sx = clamp(splat_view.x / depth, -limxy.x, limxy.x);
  let sy = clamp(splat_view.y / depth, -limxy.y, limxy.y);

  let jac_m = mat3x2(camera.focal.x / depth, 0.0, 
                     0.0, camera.focal.y / depth,
                     camera.focal.x * sx / depth, camera.focal.y * sy / depth);

  // coveriance matrix
  let cov_2d = jac_m * view_m * cov_m * transpose(view_m) * transpose(jac_m);

  // conic Σ₂⁻¹ = 1/(ac − b²) · [[c, −b], [−b, a]]
  let abc = vec3f(cov_2d[0].x + 0.3, cov_2d[1].x, cov_2d[1].y + 0.3);

  let m = (abc.x + abc.z) * 0.5;
  let det = abc.x * abc.z - abc.y * abc.y;
  let eig = m + sqrt(max(0.1, m * m - det));
  let r_px = 3 * sqrt(eig);
  let conic = vec3f(abc.z, -abc.y, abc.x) / det;

  let c = camera.proj * vec4f(splat_view.xyz, 1.0);
  let nc = c.xyz / c.w;
  let u = (0.5 * nc.x + 0.5) * camera.viewport.x;
  let v = (0.5 - nc.y * 0.5) * camera.viewport.y; 

  // cull splats outside of view
  if ((u + r_px < 0) || (u - r_px > camera.viewport.x) || (v + r_px < 0) || (v - r_px > camera.viewport.y)) { 
    splats2d[i].radius = 0;
    sortKeys[i] = INVALID_SORT_KEY;
    return;
  }

  // evaluate SH for the view direction to get color.
  let view_dir = normalize(splat_pos - getCameraPosition(camera));

  // constants
  let k = (params.shDegree + 1) * (params.shDegree + 1);
  let x = view_dir.x;
  let y = view_dir.y;
  let z = view_dir.z;
  let xx = x * x;
  let yy = y * y;
  let zz = z * z;
  let xy = x * y;
  let yz = y * z;
  let xz = x * z;

  var color_rgb = vec3f(0.0, 0.0, 0.0);

  let sh_base = i * 3 * k;

  // evaluating spherical harmonics
  // https://github.com/graphdeco-inria/gaussian-splatting/blob/main/utils/sh_utils.py
  for (var j:u32 = 0; j<3; j++)
  {
    let offset = sh_base + j;
    var color = SH_C0 * sh[offset];
    if (params.shDegree > 0)
    {
      color += SH_C1 * (-y * sh[offset + 3] + z * sh[offset + 3 * 2] - x * sh[offset + 3 * 3]);
      if (params.shDegree > 1)
      {
        color += SH_C2_0 * xy * sh[offset + 3 * 4] + SH_C2_1 * yz * sh[offset + 3 * 5] + SH_C2_2 * (2.0 * zz - xx - yy) * sh[offset + 3 * 6];
        color += SH_C2_3 * xz * sh[offset + 3 * 7] + SH_C2_4 * (xx - yy) * sh[offset + 3 * 8];
        if (params.shDegree > 2)
        {
          color += SH_C3_0 * y * (3.0 * xx - yy) * sh[offset + 3 * 9] + SH_C3_1 * xy * z * sh[offset + 3 * 10];
          color += SH_C3_2 * y * (4.0 * zz - xx - yy) * sh[offset + 3 * 11];
          color += SH_C3_3 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * sh[offset + 3 * 12];
          color += SH_C3_4 * x * (4.0 * zz - xx - yy) * sh[offset + 3 * 13];
          color += SH_C3_5 * z * (xx - yy) * sh[offset + 3 * 14];
          color += SH_C3_6 * x * (xx - 3.0 * yy) * sh[offset + 3 * 15];
        }
      }
    }
    color = max(0, color + 0.5);
    color_rgb[j] = color;
  }

  // writing splats
  splats2d[i].center = vec2(u, v);
  splats2d[i].radius = r_px;
  splats2d[i].depth = depth;
  splats2d[i].conicOpacity = vec4(conic.xyz, opacity);
  splats2d[i].color = vec4(color_rgb, 0.0);

  // sorting back to front so we need to flip the depth bits
  sortKeys[i] = ~bitcast<u32>(depth);
}

fn sigmoid(x: f32) -> f32 {
  return 1.0 / (1 + exp(-x));
}