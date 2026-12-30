/**
 * GPU buffer layouts: the single source of truth for every buffer shared
 * between TypeScript and WGSL.
 *
 * For each buffer, document:
 *   - the WGSL declaration (copy it verbatim from the .wgsl file)
 *   - each field's byte offset and size
 *   - the alignment and stride (WGSL rules: vec3<f32> aligns to 16,
 *     struct alignment = largest member alignment, array stride rounds up to it)
 *   - usage flags, and which passes read / write it
 *
 * Export sizes and offsets as constants so TS upload code and WGSL agree.
 */

// ---------------------------------------------------------------------------
// Camera uniform (src/gpu/camera-uniform.ts, WGSL in src/shaders/camera.wgsl)
// ---------------------------------------------------------------------------
//
// struct Camera {                 offset  size  align
//   view: mat4x4<f32>,            0       64    16
//   proj: mat4x4<f32>,            64      64    16
//   focal: vec2<f32>,             128     8     8
//   viewport: vec2<f32>,          136     8     8
// }                               struct align 16, size 144 (no padding needed)
//
// Usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST.
// Written by the CPU every frame; read as var<uniform> camera: Camera.
//
// Conventions:
//   - Matrices are column-major (m[col*4 + row]), matching WGSL mat4x4.
//   - view: world -> view, right-handed. Camera looks down -Z, +X right, +Y up,
//     so points in front of the camera have NEGATIVE view-space z.
//   - proj: view -> clip, WebGPU depth range [0, 1] (near -> 0, far -> 1).
//   - focal: (fx, fy) in pixels; fy = 0.5 * viewport.y / tan(fovY / 2), fx = fy (square pixels).
//   - viewport: (width, height) of the canvas in device pixels.

export const CAMERA_VIEW_OFFSET = 0
export const CAMERA_PROJ_OFFSET = 64
export const CAMERA_FOCAL_OFFSET = 128
export const CAMERA_VIEWPORT_OFFSET = 136
export const CAMERA_SIZE = 144
export const CAMERA_FLOATS = CAMERA_SIZE / 4

// ---------------------------------------------------------------------------
// Splat attribute buffers (produced by src/io/ply.ts, uploaded by src/gpu/splat-buffers.ts)
// ---------------------------------------------------------------------------
//
// Structure-of-arrays: one storage buffer per attribute, splat i at index i.
// Every buffer is a tightly packed array<f32>, NOT array<vec3<f32>>:
// array<vec3<f32>> has a 16-byte stride in storage buffers (vec3 aligns to 16),
// so it would not match the 12-byte-per-splat CPU data. Read components by
// index instead, e.g. vec3(position[3u*i], position[3u*i+1u], position[3u*i+2u]).
//
// Values are stored RAW, exactly as in the .ply. Activations are the shader's job:
//   scale    log-space         → world-space scale = exp(scale)
//   rotation unnormalized quat → normalize before use
//   opacity  logit             → alpha = sigmoid(opacity)
//   sh       SH coefficients   → the DC term (coeff 0) is not yet an RGB color
//
// Usage for all: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST.
// Written by the CPU once (queue.writeBuffer); read-only in shaders (var<storage, read>).
//
// Binding     WGSL declaration                                 floats/splat  bytes/splat
// position    var<storage, read> position: array<f32>;         3             12
//               [3i+0]=x  [3i+1]=y  [3i+2]=z                   (PLY: x, y, z)
// scale       var<storage, read> scale: array<f32>;            3             12
//               [3i+0..2] = sx, sy, sz (log)                   (PLY: scale_0..2)
// rotation    var<storage, read> rotation: array<f32>;         4             16
//               [4i+0]=w  [4i+1]=x  [4i+2]=y  [4i+3]=z          (PLY: rot_0..3, rot_0 is w)
// opacity     var<storage, read> opacity: array<f32>;          1             4
//               [i] = logit(alpha)                             (PLY: opacity)
// sh          var<storage, read> sh: array<f32>;               3K            12K
//               K = (degree+1)^2 coefficients per splat, each an RGB triple, coefficient-major:
//               [i*3K + 3k + c] = coefficient k, channel c (c: 0=R 1=G 2=B)
//               k = 0 is DC (PLY: f_dc_0..2), k = 1..K-1 come from f_rest_*.
//               PLY stores f_rest channel-major (all R, then all G, then all B);
//               the parser re-interleaves to the layout above.
//
// Sizes at SH degree 3 (K = 16): 48 + 3 + 3 + 4 + 1 = 59 floats = 236 bytes/splat.
// The sh buffer alone is 192 bytes/splat, so 1M splats = 192 MB: past WebGPU's
// default 128 MiB maxStorageBufferBindingSize. That is why src/gpu/device.ts
// raises the limits to the adapter maximum.

export const SPLAT_POSITION_FLOATS = 3
export const SPLAT_SCALE_FLOATS = 3
export const SPLAT_ROTATION_FLOATS = 4
export const SPLAT_OPACITY_FLOATS = 1

/** Number of SH coefficients per color channel for a given degree: (degree+1)^2. */
export function shCoeffCount(degree: number): number {
  return (degree + 1) * (degree + 1)
}

/** Floats per splat in the sh buffer: 3 channels × (degree+1)^2 coefficients. */
export function shFloatsPerSplat(degree: number): number {
  return 3 * shCoeffCount(degree)
}

// ---------------------------------------------------------------------------
// Per-frame pipeline: preprocess → sort → render (src/gpu/splat-renderer.ts)
// ---------------------------------------------------------------------------
//
// The shaders live in src/core/. camera.wgsl and src/core/splat2d.wgsl are prepended
// to preprocess.wgsl and splat.wgsl when the pipelines are created.
//
// Extra GPU memory per splat on top of the attribute buffers: 48 (splats2d)
// + 2 × 4 (keys A/B) + 2 × 4 (values A/B) = 64 bytes, plus ~1 byte of histograms.

// --- Splat2D (src/core/splat2d.wgsl): written by preprocess, read by splat.wgsl ---
//
// struct Splat2D {                offset  size  align
//   center: vec2<f32>,            0       8     8
//   radius: f32,                  8       4     4
//   depth: f32,                   12      4     4
//   conicOpacity: vec4<f32>,      16      16    16
//   color: vec4<f32>,             32      16    16
// }                               struct align 16, size 48
//
// Buffer: array<Splat2D>, N elements, usage STORAGE.
// Change the struct freely, but keep SPLAT2D_SIZE equal to its WGSL size
// (a multiple of its alignment).
export const SPLAT2D_SIZE = 48

// --- Preprocess (src/core/preprocess.wgsl), compute, entry point "main" ---
//
// @group(0) @binding(0)  var<uniform> camera: Camera                     (camera uniform above)
// @group(0) @binding(1)  var<uniform> params: PreprocessParams
// @group(1) @binding(0..4) var<storage, read> position, scale, rotation, opacity, sh: array<f32>
// @group(2) @binding(0)  var<storage, read_write> splats2d: array<Splat2D>
// @group(2) @binding(1)  var<storage, read_write> sortKeys: array<u32>    (= keys A)
// @group(2) @binding(2)  var<storage, read_write> sortValues: array<u32>  (= values A)
//
// That is 8 storage buffers, exactly WebGPU's default maxStorageBuffersPerShaderStage.
// Adding a ninth means requesting a higher limit in src/gpu/device.ts.
//
// struct PreprocessParams {       offset  size
//   count: u32,                   0       4
//   shDegree: u32,                4       4
//   _pad0: u32, _pad1: u32,       8       8
// }                               size 16. Usage UNIFORM | COPY_DST, written on scene load.
//
// Dispatch: ceil(N / PREPROCESS_WG_SIZE) workgroups, split into (x, y) with
// x ≤ maxComputeWorkgroupsPerDimension. Shader index: gid.x + gid.y * nwg.x * WG_SIZE.
export const PREPROCESS_WG_SIZE = 256
export const PREPROCESS_PARAMS_SIZE = 16

// --- Radix sort (src/core/sort.wgsl), compute, entry points histogram / scan / scatter ---
//
// One bind group layout for all three entry points; one bind group per digit pass:
// @group(0) @binding(0)  var<uniform> params: SortParams
// @group(0) @binding(1)  var<storage, read> keysIn: array<u32>
// @group(0) @binding(2)  var<storage, read> valuesIn: array<u32>
// @group(0) @binding(3)  var<storage, read_write> keysOut: array<u32>
// @group(0) @binding(4)  var<storage, read_write> valuesOut: array<u32>
// @group(0) @binding(5)  var<storage, read_write> histograms: array<u32>
//
// Ping-pong: pass p binds (in, out) = (A, B) for even p, (B, A) for odd p.
// After SORT_PASSES (4, even) passes the sorted values are in values A.
//
// keys A/B, values A/B: N × u32 each, usage STORAGE.
// histograms: SORT_RADIX × numBlocks × u32, digit-major [digit * numBlocks + block], usage STORAGE.
//
// struct SortParams {             offset  size
//   count: u32,                   0       4
//   shift: u32,                   4       4    (8 * pass index)
//   numBlocks: u32,               8       4    (ceil(N / SORT_BLOCK_SIZE))
//   _pad: u32,                    12      4
// }                               size 16. One uniform buffer per pass, written on scene load.
//
// Per pass: histogram (numBlocks workgroups, 2D split like preprocess; block index
// wid.x + wid.y * nwg.x), scan (SORT_SCAN_WORKGROUPS workgroups), scatter (as histogram).
// Override constants passed to every sort pipeline: WG_SIZE, ELEMENTS_PER_THREAD.
export const SORT_WG_SIZE = 256
export const SORT_ELEMENTS_PER_THREAD = 4
export const SORT_BLOCK_SIZE = SORT_WG_SIZE * SORT_ELEMENTS_PER_THREAD
export const SORT_RADIX = 256
export const SORT_PASSES = 4
export const SORT_SCAN_WORKGROUPS = 1
export const SORT_PARAMS_SIZE = 16

// --- Render (src/core/splat.wgsl), entry points vs_main / fs_main ---
//
// @group(0) @binding(0)  var<uniform> camera: Camera
// @group(1) @binding(0)  var<storage, read> splats2d: array<Splat2D>
// @group(1) @binding(1)  var<storage, read> sortedIndices: array<u32>   (= values A after the sort)
//
// Draw: triangle-strip, draw(4, N). No vertex buffers, no depth attachment.
// Blend state: SPLAT_BLEND in src/gpu/splat-renderer.ts.

// ---------------------------------------------------------------------------
// Axis gizmo (src/gpu/gizmo-renderer.ts, WGSL in src/shaders/gizmo.wgsl)
// ---------------------------------------------------------------------------
//
// @group(0) @binding(0)  var<uniform> camera: Camera        (camera uniform above)
// @group(0) @binding(1)  var<uniform> params: GizmoParams
//
// struct GizmoParams {            offset  size  align
//   origin: vec3<f32>,            0       12    16
//   axisLength: f32,              12      4     4     (fits in the vec3's padding)
//   cornerCenter: vec2<f32>,      16      8     8
//   cornerRadius: f32,            24      4     4
//   pixelRatio: f32,              28      4     4
//   basis: mat3x3<f32>,           32      48    16    (3 columns, each padded to 16 bytes)
// }                               struct align 16, size 80
// Usage UNIFORM | COPY_DST, written every frame the gizmo is shown.
//
// Segment vertex buffer, one element per instance, tightly packed f32s (vertex buffers
// have no vec3 padding). Usage VERTEX | COPY_DST, written once.
//   @location(0) axisA: vec3      0       12
//   @location(1) axisB: vec3      12      12
//   @location(2) glyphA: vec2     24      8
//   @location(3) glyphB: vec2     32      8
//   @location(4) color: vec4      40      16
//   @location(5) space: f32       56      4     (0 = in the scene, 1 = screen corner)
//                                 stride 60
export const GIZMO_PARAMS_SIZE = 80
export const GIZMO_SEGMENT_FLOATS = 15
export const GIZMO_SEGMENT_SIZE = GIZMO_SEGMENT_FLOATS * 4
