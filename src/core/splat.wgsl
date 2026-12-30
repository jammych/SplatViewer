// Render pass: one instanced quad per splat, drawn in sorted order.
// Prepended at pipeline creation: src/shaders/camera.wgsl, src/core/splat2d.wgsl.
// Layouts: src/gpu/layout.ts. Wiring: src/gpu/splat-renderer.ts.
//
// Draw call: draw(4, splatCount) as a triangle strip.
//   vertex_index   0..3 = quad corner (strip order: (-1,-1), (1,-1), (-1,1), (1,1) is one option)
//   instance_index 0..N-1 = position in draw order; the splat is splats2d[sortedIndices[instance_index]]
//
// The blend state is configured in TS (SPLAT_BLEND in src/gpu/splat-renderer.ts) and has to
// match the draw order your sort keys produce and what fs_main outputs.

const CUTOFF:f32 = 1.9;

@group(0) @binding(0) var<uniform> camera: Camera;

@group(1) @binding(0) var<storage, read> splats2d: array<Splat2D>;
@group(1) @binding(1) var<storage, read> sortedIndices: array<u32>;

const QUAD_CORNERS = array<vec2f, 4>(vec2f(-1, -1), vec2f(1, -1), vec2f(-1, 1), vec2f(1, 1));

struct VertexOut {
  @builtin(position) position: vec4<f32>,
  @location(0) @interpolate(flat)color: vec4<f32>,
  @location(1) offset: vec2<f32>,
  @location(2) @interpolate(flat) conic: vec4<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vertexIndex: u32, @builtin(instance_index) instanceIndex: u32) -> VertexOut {
  var out: VertexOut;
  // fetch the splat, drop culled ones, expand the quad corner by the splat's radius,
  // and convert to clip space.

  out.position = vec4<f32>(0.5, 0.5, 0.0, 1);
  let splat = splats2d[sortedIndices[instanceIndex]];

  if (splat.radius == 0) { 
    out.position = vec4<f32>(0.0, 0.0, 0.0, -1.0); 
    return out; 
  }

  out.color = splat.color;
  out.conic = splat.conicOpacity;

  var pos = (splat.center / camera.viewport) * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0);
  let r = vec2f(splat.radius, splat.radius);
  let corner = r * QUAD_CORNERS[vertexIndex];
  out.offset = corner;
  pos += (2 * corner / camera.viewport);

  out.position.xy = pos;
  return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  // evaluate the 2D Gaussian with the conic, combine with opacity, discard negligible
  // fragments, and return a color in the form your blend state expects.

  // A·dx² + 2B·dx·dy + C·dy²
  let q = in.conic.x * in.offset.x * in.offset.x + 2 * in.conic.y * in.offset.x * in.offset.y + in.conic.z * in.offset.y * in.offset.y;
  let alpha = in.conic.w * exp(-0.5 * q);
  // discard alphas lower than 1/255
  if (alpha < 0.003921568627450) { discard; }

  // discard more
  let cutoff = min(3.0, sqrt(2.0 * log(255.0 * alpha)));
  if (cutoff < CUTOFF) { discard; }

  return vec4(in.color.xyz * (alpha), alpha);
}
