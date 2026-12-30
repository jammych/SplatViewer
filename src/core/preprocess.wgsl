// STUB — preprocess compute pass. One invocation per splat.
// Prepended at pipeline creation: src/shaders/camera.wgsl, src/core/splat2d.wgsl.
// Layouts: src/gpu/layout.ts. Wiring: src/gpu/splat-renderer.ts.
//
// Reads the raw splat attributes and the camera; writes one Splat2D per splat plus
// the (key, value) pairs that the radix sort orders.

override WG_SIZE: u32 = 256u;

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

  // TODO: activations (scale, rotation, opacity) — see layout.ts.
  // TODO: 3D covariance from scale + rotation.
  // TODO: transform to view space; cull splats outside the frustum (radius = 0).
  //       Remember: view space looks down -Z, so visible points have negative z.
  // TODO: project the covariance to 2D (EWA splatting: Zwicker et al. 2001; 3DGS paper eq. 5),
  //       then compute the conic and a screen-space radius.
  // TODO: evaluate SH for the view direction to get color.
  // TODO: write splats2d[i].
  // TODO: write sortKeys[i] and sortValues[i] = i.
  //       The sort is ascending on all 32 bits and draws index 0 first, so choose a key
  //       whose ascending order matches your blend order. Culled splats need a key that
  //       sorts them out of the way (and radius = 0 so the vertex shader drops them).
}
