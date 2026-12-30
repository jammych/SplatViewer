# Splat Lab
Learning project: a 3D Gaussian splatting viewer in WebGPU, TypeScript and WGSL. No three.js, no splat libraries.

## Rules
- Never write or complete code in src/core/. The human writes projection, sorting and blending by hand.
  You may create files there only as stubs with TODO comments and the buffer layouts they must read and write.
- When asked about src/core/, explain concepts and point to the math; do not give WGSL solutions.
- Keep all GPU buffer layouts documented in src/gpu/layout.ts (struct, byte offsets, alignment).
- Use WGSL in .wgsl files imported with Vite's ?raw suffix.
- Request adapter limits maxStorageBufferBindingSize and maxBufferSize up to the adapter's maximum.

## Commands
- npm run dev: start the dev server
- npm run build: type-check and build