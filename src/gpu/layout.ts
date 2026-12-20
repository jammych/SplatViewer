/**
 * GPU buffer layouts — the single source of truth for every buffer shared
 * between TypeScript and WGSL.
 *
 * For each buffer, document:
 *   - the WGSL struct (copy it verbatim from the .wgsl file)
 *   - each field's byte offset and size
 *   - the struct's alignment and stride (WGSL rules: vec3<f32> aligns to 16,
 *     struct alignment = largest member alignment, array stride rounds up to it)
 *   - usage flags, and which passes read / write it
 *
 * Export byte sizes and offsets as constants so TS upload code and WGSL agree.
 *
 * Example entry format:
 *
 *   // struct Camera {            offset  size
 *   //   view: mat4x4<f32>,        0       64
 *   //   proj: mat4x4<f32>,        64      64
 *   //   viewport: vec2<f32>,      128     8
 *   // }                           align 16, size 144 (padded from 136)
 *   // Usage: UNIFORM | COPY_DST. Written by CPU each frame; read by projection.
 *   export const CAMERA_SIZE = 144
 */

// No buffers yet.
export {}
