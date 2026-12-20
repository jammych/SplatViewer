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
