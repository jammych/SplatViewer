import cameraWgsl from '../shaders/camera.wgsl?raw'
import gizmoWgsl from '../shaders/gizmo.wgsl?raw'
import type { OrbitCamera } from '../camera/orbit-camera.ts'
import { cross, normalize, type Vec3 } from '../math/mat4.ts'
import { GIZMO_PARAMS_SIZE, GIZMO_SEGMENT_FLOATS, GIZMO_SEGMENT_SIZE } from './layout.ts'

/** Axis length as a fraction of the orbit distance, so it keeps its size on screen. */
const AXIS_LENGTH = 0.2
const CORNER_RADIUS = 44 // CSS pixels
const CORNER_MARGIN = 72
const LABEL_DISTANCE = 1.25 // in axis lengths

type Point = [number, number]
const AXES: { dir: [number, number, number]; color: [number, number, number]; label: [Point, Point][] }[] = [
  { dir: [1, 0, 0], color: [1, 0.25, 0.25], label: [[[-4, -5], [4, 5]], [[-4, 5], [4, -5]]] },
  { dir: [0, 1, 0], color: [0.45, 1, 0.35], label: [[[-4, 5], [0, 0]], [[4, 5], [0, 0]], [[0, 0], [0, -5]]] },
  { dir: [0, 0, 1], color: [0.35, 0.6, 1], label: [[[-4, 5], [4, 5]], [[4, 5], [-4, -5]], [[-4, -5], [4, -5]]] },
]

/**
 * Right-handed axes with Y along the scene's up and X as close as possible to the file's X.
 * These are the levelled scene's axes, not the raw axes of the .ply coordinates.
 */
function sceneBasis(up: Vec3): [Vec3, Vec3, Vec3] {
  const y = normalize(up)
  // If up is along the file's X, X has no perpendicular part to follow; use the file's Z instead.
  const ref: Vec3 = Math.abs(y[0]) < 0.99 ? [1, 0, 0] : [0, 0, 1]
  const z = normalize(cross(ref, y))
  return [cross(y, z), y, z]
}

/** Line segments for both gizmos; layout in layout.ts (GIZMO_SEGMENT_*). */
function buildSegments(): Float32Array<ArrayBuffer> {
  const out: number[] = []
  for (const space of [0, 1]) {
    for (const { dir, color } of AXES) out.push(0, 0, 0, ...dir.map((v) => -v), 0, 0, 0, 0, ...color, 0.35, space)
    for (const { dir, color, label } of AXES) {
      const at = dir.map((v) => v * LABEL_DISTANCE)
      out.push(0, 0, 0, ...dir, 0, 0, 0, 0, ...color, 1, space)
      for (const [a, b] of label) out.push(...at, ...at, ...a, ...b, ...color, 1, space)
    }
  }
  return new Float32Array(out)
}

/**
 * Draws the levelled scene's axes (Y = camera.up) at the orbit target and an orientation gizmo in the bottom-right corner,
 * on top of the frame. Reads the same camera uniform as the splat shaders, but none of
 * their output, so it is an independent reference for them.
 */
export class GizmoRenderer {
  private readonly device: GPUDevice
  private readonly pipeline: GPURenderPipeline
  private readonly bindGroup: GPUBindGroup
  private readonly segments: GPUBuffer
  private readonly segmentCount: number
  private readonly params: GPUBuffer
  private readonly paramsData = new Float32Array(GIZMO_PARAMS_SIZE / 4)

  constructor(device: GPUDevice, format: GPUTextureFormat, cameraBuffer: GPUBuffer) {
    this.device = device
    const data = buildSegments()
    this.segmentCount = data.length / GIZMO_SEGMENT_FLOATS
    this.segments = device.createBuffer({
      label: 'gizmo segments',
      size: data.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    })
    device.queue.writeBuffer(this.segments, 0, data)
    this.params = device.createBuffer({
      label: 'gizmo params',
      size: GIZMO_PARAMS_SIZE,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })

    const module = device.createShaderModule({ label: 'gizmo', code: `${cameraWgsl}\n${gizmoWgsl}` })
    const over: GPUBlendComponent = { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' }
    this.pipeline = device.createRenderPipeline({
      label: 'gizmo',
      layout: 'auto',
      vertex: {
        module,
        entryPoint: 'vs_main',
        buffers: [{
          arrayStride: GIZMO_SEGMENT_SIZE,
          stepMode: 'instance',
          attributes: [
            { shaderLocation: 0, offset: 0, format: 'float32x3' },
            { shaderLocation: 1, offset: 12, format: 'float32x3' },
            { shaderLocation: 2, offset: 24, format: 'float32x2' },
            { shaderLocation: 3, offset: 32, format: 'float32x2' },
            { shaderLocation: 4, offset: 40, format: 'float32x4' },
            { shaderLocation: 5, offset: 56, format: 'float32' },
          ],
        }],
      },
      fragment: { module, entryPoint: 'fs_main', targets: [{ format, blend: { color: over, alpha: over } }] },
      primitive: { topology: 'triangle-strip' },
    })
    this.bindGroup = device.createBindGroup({
      label: 'gizmo',
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: cameraBuffer } },
        { binding: 1, resource: { buffer: this.params } },
      ],
    })
  }

  /** width/height in device pixels, like the camera uniform. */
  encode(encoder: GPUCommandEncoder, view: GPUTextureView, camera: OrbitCamera, width: number, height: number, pixelRatio: number) {
    const margin = CORNER_MARGIN * pixelRatio
    const [x, y, z] = sceneBasis(camera.up)
    this.paramsData.set([
      ...camera.target, camera.distance * AXIS_LENGTH,
      width - margin, height - margin, CORNER_RADIUS * pixelRatio, pixelRatio,
      ...x, 0, ...y, 0, ...z, 0,
    ])
    this.device.queue.writeBuffer(this.params, 0, this.paramsData)

    const pass = encoder.beginRenderPass({
      label: 'gizmo',
      colorAttachments: [{ view, loadOp: 'load', storeOp: 'store' }],
    })
    pass.setPipeline(this.pipeline)
    pass.setBindGroup(0, this.bindGroup)
    pass.setVertexBuffer(0, this.segments)
    pass.draw(4, this.segmentCount)
    pass.end()
  }
}
