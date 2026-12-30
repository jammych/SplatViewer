// STUB — render pass: one instanced quad per splat, drawn in sorted order.
// Prepended at pipeline creation: src/shaders/camera.wgsl, src/core/splat2d.wgsl.
// Layouts: src/gpu/layout.ts. Wiring: src/gpu/splat-renderer.ts.
//
// Draw call: draw(4, splatCount) as a triangle strip.
//   vertex_index   0..3 = quad corner (strip order: (-1,-1), (1,-1), (-1,1), (1,1) is one option)
//   instance_index 0..N-1 = position in draw order; the splat is splats2d[sortedIndices[instance_index]]
//
// The blend state is configured in TS (SPLAT_BLEND in src/gpu/splat-renderer.ts) and has to
// match the draw order your sort keys produce and what fs_main outputs.

@group(0) @binding(0) var<uniform> camera: Camera;

@group(1) @binding(0) var<storage, read> splats2d: array<Splat2D>;
@group(1) @binding(1) var<storage, read> sortedIndices: array<u32>;

struct VertexOut {
  @builtin(position) position: vec4<f32>,
  // TODO: add the varyings fs_main needs.
}

@vertex
fn vs_main(@builtin(vertex_index) vertexIndex: u32, @builtin(instance_index) instanceIndex: u32) -> VertexOut {
  var out: VertexOut;
  // TODO: fetch the splat, drop culled ones, expand the quad corner by the splat's radius,
  //       and convert to clip space.
  // Placeholder: every vertex at the same point, so nothing is rasterized.
  out.position = vec4<f32>(0.0, 0.0, 0.0, 1.0);
  return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  // TODO: evaluate the 2D Gaussian with the conic, combine with opacity, discard negligible
  //       fragments, and return a color in the form your blend state expects.
  return vec4<f32>(0.0);
}
