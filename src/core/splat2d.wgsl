// Projected 2D splat. Shared by preprocess.wgsl (writes) and splat.wgsl (reads).
// Byte layout documented in src/gpu/layout.ts (SPLAT2D_*). If you change this struct,
// update SPLAT2D_SIZE there; the TS side sizes the buffer from it.
//
// Prepended (after camera.wgsl) to preprocess.wgsl and splat.wgsl at pipeline creation.

struct Splat2D {
  center: vec2<f32>,        // offset 0:  screen-space center (choose pixels or NDC, and stick to it)
  radius: f32,              // offset 8:  screen-space extent of the quad; 0 = culled
  depth: f32,               // offset 12: view-space depth (handy for debugging)
  conicOpacity: vec4<f32>,  // offset 16: (conic.xyz = inverse 2D covariance a, b, c), w = opacity after activation
  color: vec4<f32>,         // offset 32: rgb from SH evaluation; w unused
}                           // size 48, align 16
