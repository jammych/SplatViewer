# SplatViewer

**A real-time 3D Gaussian splatting viewer for the browser, built on raw WebGPU. No three.js, no splat libraries.**

![A bonsai on a table in a cluttered room, rendered from 1.16 million Gaussian splats](doc/images/bonsai.jpg)

*1,157,141 splats with degree-3 spherical harmonics, rendered in the browser. Scene: "bonsai" from the Mip-NeRF 360 dataset (not included in this repo).*

## What this project is

This is a learning exercise with a deliberate split: **I wrote the GPU shaders by hand, and AI (Claude) built the application around them.**

3D Gaussian splatting represents a scene as millions of soft, semi-transparent ellipsoids instead of triangles. To draw it, every ellipsoid has to be projected to the screen, sorted by depth and blended, every frame. I wanted to understand those steps by implementing them myself, without spending the time on file parsing, camera controls and API setup.

## Who did what

| Me (WGSL, [`src/core/`](src/core)) | Claude (TypeScript and tooling) |
|---|---|
| **Projection**: 3D covariance → 2D screen-space ellipse, culling | WebGPU device, canvas and device-loss recovery |
| **View-dependent color**: spherical harmonics, degrees 0 to 3 | `.ply` parser in a Web Worker, drag-and-drop loading |
| **GPU radix sort**: histogram, prefix sum and stable scatter | Pipelines, bind groups and buffer layouts |
| **Splat drawing**: quad expansion and per-pixel Gaussian falloff | Orbit camera, stats panel, GPU timers, axis gizmo (including its small shader) |

To keep the split honest, [`CLAUDE.md`](CLAUDE.md) tells Claude never to write or complete code in `src/core/`. In that folder it created only the starting stubs: resource bindings, struct layouts, entry points and TODO notes. The Git history shows the difference: the stubs are in one commit, and my shader code is in a later one.

Claude was also my tutor and reviewer for the shaders. It explained the math, answered questions, pointed out bugs for me to fix, and checked the sort's output against a CPU sort. It also wrote most of this README and the docs.

## How a frame is rendered

```mermaid
flowchart LR
    A[".ply splats<br/>in GPU buffers"] --> B["Preprocess<br/>(compute)"]
    B --> C["Radix sort<br/>(compute, 4 passes)"]
    C --> D["Draw quads<br/>(vertex + fragment)"]
    D --> E["Canvas"]
```

1. **Preprocess** ([`preprocess.wgsl`](src/core/preprocess.wgsl)): one thread per splat. Builds the 3D covariance from scale and rotation, projects it to 2D with the Jacobian of the perspective projection, evaluates the spherical harmonics for the view direction, and culls splats that are off screen.
2. **Sort** ([`sort.wgsl`](src/core/sort.wgsl)): a 32-bit radix sort, 8 bits per pass, that orders the splats back to front. The sort has to be stable, so each key needs its rank among equal digits in its block. Instead of comparing keys one by one, the shader packs digit bits into masks and counts 32 keys at a time with `countOneBits`.
3. **Draw** ([`splat.wgsl`](src/core/splat.wgsl)): one instanced quad per splat. The fragment shader evaluates the 2D Gaussian and outputs premultiplied color for alpha blending.

## Performance

Average GPU time for the view above, at 2048 × 1536 on an Apple M5 Pro (20-core GPU), measured with WebGPU timestamp queries:

| Pass | GPU time |
|---|---|
| Preprocess | 1.4 ms |
| Sort | 2.9 ms |
| Draw | 10.0 ms |
| **Total** | **14.3 ms** |

Drawing dominates because many transparent layers overlap in each pixel. The times depend on the scene and the camera position.

## Known limits and next steps

- **Tighter quads.** Each splat is drawn as a square sized to its longest axis, which wastes pixels on thin splats. Aligning the quad to the ellipse is the next optimization.
- **Tile-based rasterization.** A compute rasterizer could stop blending once a pixel is opaque, which targets the most expensive pass.
- **Starting view.** The camera frames the whole scene from outside, so indoor captures look blurry until you zoom in.

## Run it

You need Node.js and a browser with WebGPU, such as a recent Chrome or Edge.

```sh
npm install
npm run dev
```

Open the printed URL and drop in a binary 3D Gaussian splatting `.ply` file.

| Input | Action |
|---|---|
| Drag | Orbit |
| Right-drag or Shift-drag | Pan |
| Wheel or pinch | Zoom |
| <kbd>R</kbd> / <kbd>U</kbd> | Reset the view / flip the up direction |

To load a file automatically during development, create `.env.local` with `DEV_PLY=/absolute/path/to/scene.ply`, and optionally `DEV_UP=x,y,z` for the scene's up direction.

## Find your way around

| Path | Contents |
|---|---|
| [`src/core/`](src/core) | The handwritten splatting shaders |
| [`src/gpu/layout.ts`](src/gpu/layout.ts) | Every GPU buffer layout, documented to the byte |
| [`src/gpu/splat-renderer.ts`](src/gpu/splat-renderer.ts) | Pipeline setup and the per-frame passes |
| [`doc/project-tour.md`](doc/project-tour.md) | A guided walk through the code for WebGPU newcomers |

## References

- Kerbl et al., [*3D Gaussian Splatting for Real-Time Radiance Field Rendering*](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) (2023), and its [reference code](https://github.com/graphdeco-inria/gaussian-splatting), which the spherical harmonics evaluation follows
- Zwicker et al., *EWA Splatting* (2001 to 2002), for the projection of 3D Gaussians to the screen
- Barron et al., [*Mip-NeRF 360*](https://jonbarron.info/mipnerf360/) (2022), for the scene in the screenshot
