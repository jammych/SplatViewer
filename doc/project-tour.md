# Project tour: finding your way around Splat Lab

This is a short guided walk through the codebase. It assumes you know how a
graphics pipeline works (vertex → raster → fragment, blending, matrices) and are
comfortable reading TypeScript, but have never used WebGPU.

Budget about an hour. Each step names files to open; read them in order.

---

## 0. Run it

```sh
npm install
npm run dev      # open the printed localhost URL in Chrome or Edge
npm run build    # type-check + production build
```

You should see a dark canvas and a **Splat Lab** panel in the top right. Drag a
3DGS `.ply` file onto the page: the status line (bottom left) reports the splat
count and the scene appears. If it looks blurry, zoom in: the camera starts
outside the scene.

> This tour was written when the shaders in `src/core/` were still empty stubs.
> They are now implemented. Section 5 keeps the original exercise, in case you
> want to clear the shader bodies and write them yourself.

Open the browser DevTools console. All GPU and shader messages land there.

---

## 1. WebGPU in five minutes (for people who know OpenGL / D3D)

WebGPU is closer to Vulkan, Metal or D3D12 than to OpenGL: almost nothing is
implicit global state. Here are the objects you'll see, with rough equivalents:

| WebGPU | Roughly like | What it is |
|---|---|---|
| `GPUAdapter` | physical device | The GPU itself. You ask it what it supports (limits, features). |
| `GPUDevice` | logical device / GL context | Creates every other object. Can be **lost** (driver reset), and then everything it made is gone. |
| `GPUBuffer` | VBO / SSBO / UBO | Raw bytes. Its `usage` flags say how it may be used (`STORAGE`, `UNIFORM`, `COPY_DST`, …). |
| `GPUShaderModule` | compiled shader | WGSL source code. One module can contain several entry points. |
| `GPUBindGroupLayout` | descriptor set layout | The "signature" of a shader's resources: binding N is a uniform, binding M is a read-only storage buffer, and so on. |
| `GPUBindGroup` | descriptor set | The actual buffers plugged into that signature. |
| `GPURenderPipeline` / `GPUComputePipeline` | PSO / linked program + state | Shaders + bind group layouts + fixed-function state (blend, topology) baked together. |
| `GPUCommandEncoder` | command buffer | You record passes into it, then `finish()` it. |
| render / compute **pass** | render pass / dispatch scope | A block of draws (render) or dispatches (compute). |
| `device.queue` | queue | `submit()` command buffers; `writeBuffer()` to upload data. |

Three ideas cover most of what's different:

1. **Resources are bound in groups, not one at a time.** In WGSL you write
   `@group(1) @binding(0) var<storage, read> position: array<f32>;`. On the CPU
   side you build a bind group whose entry 0 is the position buffer, and call
   `pass.setBindGroup(1, thatGroup)`. Group and binding numbers must match on
   both sides.
2. **State is baked into pipelines.** Blend mode, primitive topology and shader
   entry points are fixed when the pipeline is created. Changing one means a
   different pipeline.
3. **Nothing runs until you submit.** You *record* work into an encoder each
   frame, then `queue.submit([encoder.finish()])`.

WGSL is the shading language. It reads like a mix of Rust and GLSL:
`let` is immutable, `var` is mutable, types are written after names
(`x: f32`), and vectors are `vec3<f32>`.

---

## 2. Folder map

```
src/
  main.ts            Entry point: startup, frame loop, device-loss recovery, file loading
  gpu/               Talking to WebGPU (yours to read; already written)
    device.ts          adapter + device, raised buffer limits, optional timestamp queries
    canvas.ts          canvas setup, resize to device pixels
    layout.ts          ★ every GPU buffer layout: the CPU↔GPU contract
    camera-uniform.ts  writes the camera uniform each frame
    splat-buffers.ts   uploads parsed splat attributes to storage buffers
    splat-renderer.ts  ★ builds the pipelines and records preprocess → sort → render
    gpu-timer.ts       per-pass GPU timing
  core/              ★ the actual Gaussian splatting, written by hand
    splat2d.wgsl       struct shared by preprocess and render
    preprocess.wgsl    compute: project each 3D Gaussian to a 2D splat
    sort.wgsl          compute: radix sort splats by depth
    splat.wgsl         render: draw each splat as a blended quad
  shaders/
    camera.wgsl        the Camera uniform struct, prepended to shaders that need it
  io/                .ply parsing in a Web Worker, drag-and-drop
  camera/            orbit camera math + mouse/touch controls
  math/mat4.ts       lookAt / perspective / small vector helpers
  ui/                error overlay, status line, lil-gui stats panel
doc/                 you are here
```

**Rule of the project** (see `CLAUDE.md`): everything in `src/core/` is
written by hand. The rest is scaffolding so you can concentrate on the
splatting itself.

---

## 3. Follow one frame (read in this order)

### 3a. Startup: `src/main.ts` → `start()`

Read `start()` top to bottom:

1. `initGpu()` (`gpu/device.ts`) gets an adapter and device. Note
   `requiredLimits`: WebGPU's default storage-buffer limit is 128 MiB, and splat
   scenes exceed it, so we ask for the adapter's maximum.
2. `configureCanvas()` (`gpu/canvas.ts`) connects the canvas to the device.
   Every frame, `context.getCurrentTexture()` returns the image to draw into
   (think "back buffer").
3. `new SplatRenderer(...)` builds all the pipelines once.
4. `device.lost.then(...)` is the recovery path: if the GPU resets, we throw
   everything away and call `start()` again.

### 3b. Loading a file: `loadFile()` in `main.ts`

```
drop .ply → io/drop.ts → io/loadPly.ts → Web Worker (io/ply.worker.ts → io/ply.ts)
          → SplatData (Float32Arrays) → camera.frame() → uploadSplats() → renderer.setScene()
```

- `io/ply.ts` reads the PLY header to find where each property sits, then copies
  values into one flat array per attribute.
- `gpu/splat-buffers.ts` copies those arrays into GPU storage buffers.
- `renderer.setScene()` allocates the intermediate buffers your shaders write
  (projected splats, sort keys and values, histograms) and the bind groups that
  connect them.

### 3c. Every frame: `frame()` in `main.ts` → `SplatRenderer.encode()`

```
camera.update()          write view/proj/focal/viewport into the camera uniform
encode():
  compute pass "preprocess"   1 thread per splat      core/preprocess.wgsl
  compute pass "sort"         4 × (histogram, scan, scatter)  core/sort.wgsl
  render pass  "render"       clear, then draw(4, N)  core/splat.wgsl
queue.submit()
```

Open `gpu/splat-renderer.ts` and find each piece in `encode()`. Then look at
the constructor to see how each shader module becomes a pipeline, and
`setScene()` to see which buffer lands in which `@group/@binding`.

---

## 4. The contract: `src/gpu/layout.ts`

This file has no runtime logic. It's documentation plus a few constants, and it
is the most important file to understand before writing shaders. For every
buffer it lists the WGSL declaration, the byte offsets, and who reads and writes
it.

Two WGSL memory rules trip everyone up once:

- **`vec3<f32>` is 16-byte aligned**, not 12. So `array<vec3<f32>>` has a
  16-byte stride. That's why splat attributes are flat `array<f32>` and you
  index them as `position[3u*i + 0u]`, and so on.
- **Struct size rounds up to its largest alignment.** `Splat2D` is laid out so
  no padding is needed. If you add fields, recompute the size and update
  `SPLAT2D_SIZE`.

Conventions to keep in mind when writing the math:

- Matrices are column-major (`m[col*4 + row]`), the same as WGSL `mat4x4`.
- View space is right-handed and **the camera looks down −Z**: visible points
  have negative z. (The 3DGS paper uses +Z forward, so expect sign flips when
  following it.)
- Clip-space depth runs 0 → 1 (not −1 → 1 as in OpenGL).
- Splat attributes are raw from the file: log scale, logit opacity, unnormalized
  quaternion `(w, x, y, z)`. Applying the activations is part of preprocess.

---

## 5. The exercise: `src/core/`

These four files started as stubs that declared their bindings and had valid,
empty entry points, so the app ran from the start. TODO comments listed the steps.

| File | Runs as | Reads | Writes |
|---|---|---|---|
| `preprocess.wgsl` | compute, 1 thread per splat | camera, raw attributes | `splats2d`, sort keys, sort values |
| `sort.wgsl` | compute, 3 entry points × 4 passes | keys/values (ping-pong), histograms | sorted keys/values |
| `splat.wgsl` | vertex + fragment, `draw(4, N)` triangle strip | camera, `splats2d`, sorted indices | color target (blended) |
| `splat2d.wgsl` | (shared struct) | | |

Things decided outside `src/core/` that affect your code:

- **Blend state**: `SPLAT_BLEND` in `gpu/splat-renderer.ts` (premultiplied
  alpha). It has to agree with your sort order and fragment output.
- **Workgroup sizes**: set in `layout.ts` and passed to the shaders as `override`
  constants, so CPU and GPU agree.
- **Dispatch shape**: large scenes dispatch 2D grids. The index formulas at the
  top of the stubs already account for this; keep them.

A suggested order:

1. **preprocess**, writing only `center`, `radius` and `color`, plus a trivial
   vertex/fragment shader that draws flat-colored quads. You'll see the point
   cloud, which confirms the camera conventions.
2. **Full projection**: 3D covariance → 2D covariance → conic. Make the
   fragment shader evaluate the Gaussian.
3. **sort**: until it works, splats draw in file order. That looks wrong in a
   recognisable way, which makes a good before/after test.
4. **SH color**: the higher-degree terms.

---

## 6. Debugging toolbox

- **Shader errors** are printed in the console as `[wgsl] src/core/<file>:<line>:<col>`,
  already mapped back to the original file even though some files are
  concatenated.
- **Validation errors** (wrong binding type, buffer too small, and so on) are
  printed as `[gpu] uncaptured error: …`. Read them closely; they're usually
  precise.
- **`window.__splat`** (dev mode only) exposes `gpu`, `camera` and `scene` in the
  console. Try `__splat.camera.distance = 2`.
- **Stats panel**: FPS and GPU time per pass. For accurate sub-millisecond timings
  in Chrome, enable `chrome://flags/#enable-webgpu-developer-features`.
- **Reading GPU data back** for checking: copy the buffer into one created with
  `MAP_READ | COPY_DST`, then `mapAsync`. `gpu/gpu-timer.ts` is a compact example
  of exactly that pattern.
- **Device loss**: open `chrome://gpuclean` in another tab and the app should
  recover by itself.

---

## 7. Self-check exercises (no splatting required)

1. In `splat-renderer.ts`, find the line that decides which buffer
   `splat.wgsl` reads as `sortedIndices`. Why does it depend on `SORT_PASSES`?
2. Change `CLEAR_COLOR` in `splat-renderer.ts` and watch the page reload.
3. In the console, compare `__splat.gpu.device.limits.maxStorageBufferBindingSize`
   with 134217728 (the WebGPU default). How many degree-3 splats fit in the `sh`
   buffer on your machine? (Hint: `layout.ts` gives bytes per splat.)
4. Press **U** and **R** while a scene is loaded. Read `camera/orbit-camera.ts`
   to see what each key changes.
5. Add a dummy pass in `encode()` with `timestampWrites: timer.passWrites('test')`
   and watch a new row appear in the stats panel. Then remove it.

## Further reading

- WebGPU Fundamentals: <https://webgpufundamentals.org> (the best beginner path)
- WGSL spec, alignment rules: <https://www.w3.org/TR/WGSL/#alignment-and-size>
- Kerbl et al., *3D Gaussian Splatting for Real-Time Radiance Field Rendering* (2023)
- Zwicker et al., *EWA Splatting* (2001), the 2D covariance projection
