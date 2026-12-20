import type { OrbitCamera } from '../camera/orbit-camera.ts'
import {
  CAMERA_FLOATS,
  CAMERA_FOCAL_OFFSET,
  CAMERA_PROJ_OFFSET,
  CAMERA_SIZE,
  CAMERA_VIEW_OFFSET,
  CAMERA_VIEWPORT_OFFSET,
} from './layout.ts'

/** Owns the camera uniform buffer (layout in layout.ts). */
export class CameraUniform {
  readonly buffer: GPUBuffer
  private readonly data = new Float32Array(CAMERA_FLOATS)
  private readonly device: GPUDevice

  constructor(device: GPUDevice) {
    this.device = device
    this.buffer = device.createBuffer({
      label: 'camera uniform',
      size: CAMERA_SIZE,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
  }

  /** Writes the camera state for a viewport of width × height device pixels. */
  update(camera: OrbitCamera, width: number, height: number) {
    const d = this.data
    camera.viewMatrix(d.subarray(CAMERA_VIEW_OFFSET / 4, CAMERA_VIEW_OFFSET / 4 + 16))
    camera.projectionMatrix(d.subarray(CAMERA_PROJ_OFFSET / 4, CAMERA_PROJ_OFFSET / 4 + 16), width / height)
    const f = camera.focal(height)
    d[CAMERA_FOCAL_OFFSET / 4] = f
    d[CAMERA_FOCAL_OFFSET / 4 + 1] = f
    d[CAMERA_VIEWPORT_OFFSET / 4] = width
    d[CAMERA_VIEWPORT_OFFSET / 4 + 1] = height
    this.device.queue.writeBuffer(this.buffer, 0, d)
  }

  destroy() {
    this.buffer.destroy()
  }
}
