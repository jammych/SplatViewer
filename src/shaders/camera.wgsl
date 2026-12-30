// Camera uniform. Layout documented in src/gpu/layout.ts (CAMERA_*); keep in sync.
// Prepend this file (imported with ?raw) to any shader that needs the camera.

struct Camera {
  view: mat4x4<f32>,     // world -> view. Right-handed, camera looks down -Z.
  proj: mat4x4<f32>,     // view -> clip. WebGPU depth range [0, 1].
  focal: vec2<f32>,      // (fx, fy) in pixels
  viewport: vec2<f32>,   // (width, height) in pixels
}

fn getCameraPosition(camera: Camera) -> vec3f {
  // return camera.view[3].xyz;
  let R = transpose(mat3x3(-camera.view[0].xyz, -camera.view[1].xyz, -camera.view[2].xyz));
  return R * camera.view[3].xyz;
}