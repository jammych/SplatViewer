// Axis gizmo: X red, Y green, Z blue. Positive axes are labelled, negative ones are faint.
// Prepended at pipeline creation: src/shaders/camera.wgsl.
// Layouts: src/gpu/layout.ts (GIZMO_*). Wiring: src/gpu/gizmo-renderer.ts.
//
// Each instance is one line segment, expanded to a screen-space quad. It is drawn either
//   space = 0: in the world at params.origin, through camera.view and camera.proj, or
//   space = 1: in the corner of the screen, through the rotation part of camera.view only.

struct GizmoParams {
  origin: vec3<f32>,        // world-space center of the in-scene axes
  axisLength: f32,          // world units
  cornerCenter: vec2<f32>,  // device pixels, y down
  cornerRadius: f32,        // device pixels
  pixelRatio: f32,          // device pixels per CSS pixel
  basis: mat3x3<f32>,       // gizmo axes in the file's coordinates; Y is the scene's up
}

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<uniform> params: GizmoParams;

struct SegmentIn {
  @location(0) axisA: vec3<f32>,   // endpoints in units of axis length
  @location(1) axisB: vec3<f32>,
  @location(2) glyphA: vec2<f32>,  // extra screen offset in CSS pixels, y up (label strokes)
  @location(3) glyphB: vec2<f32>,
  @location(4) color: vec4<f32>,
  @location(5) space: f32,
}

struct GizmoOut {
  @builtin(position) position: vec4<f32>,
  @location(0) color: vec4<f32>,
  @location(1) across: f32,  // CSS pixels from the line's center
}

const HALF_WIDTH = 1.25;
const OUTLINE = 1.0;

/** Device pixels, y down. */
fn toScreen(gizmoAxis: vec3<f32>, glyph: vec2<f32>, space: f32) -> vec2<f32> {
  let axis = params.basis * gizmoAxis;
  var pixel: vec2<f32>;
  if (space < 0.5) {
    let clip = camera.proj * camera.view * vec4(params.origin + axis * params.axisLength, 1.0);
    let ndc = clip.xy / clip.w;
    pixel = vec2(0.5 + 0.5 * ndc.x, 0.5 - 0.5 * ndc.y) * camera.viewport;
  } else {
    let dir = (camera.view * vec4(axis, 0.0)).xy;
    pixel = params.cornerCenter + vec2(dir.x, -dir.y) * params.cornerRadius;
  }
  return pixel + vec2(glyph.x, -glyph.y) * params.pixelRatio;
}

@vertex
fn vs_main(@builtin(vertex_index) vertexIndex: u32, in: SegmentIn) -> GizmoOut {
  let a = toScreen(in.axisA, in.glyphA, in.space);
  let b = toScreen(in.axisB, in.glyphB, in.space);
  let along = f32(vertexIndex & 1u);
  let side = f32(vertexIndex >> 1u) * 2.0 - 1.0;

  // An axis pointing straight at the camera has no screen direction; draw it as a dot.
  let delta = b - a;
  let len = length(delta);
  let dir = select(vec2(1.0, 0.0), delta / max(len, 1e-6), len > 1e-3);
  let halfWidth = HALF_WIDTH + OUTLINE;
  let offset = vec2(-dir.y, dir.x) * side + dir * (along * 2.0 - 1.0);
  let pixel = mix(a, b, along) + offset * halfWidth * params.pixelRatio;

  var out: GizmoOut;
  let ndc = pixel / camera.viewport * 2.0 - 1.0;
  out.position = vec4(ndc.x, -ndc.y, 0.0, 1.0);
  out.color = in.color;
  out.across = side * halfWidth;
  return out;
}

@fragment
fn fs_main(in: GizmoOut) -> @location(0) vec4<f32> {
  let core = 1.0 - smoothstep(HALF_WIDTH - 0.25, HALF_WIDTH + 0.25, abs(in.across));
  return vec4(in.color.rgb * core * in.color.a, in.color.a);  // premultiplied, dark outline
}
