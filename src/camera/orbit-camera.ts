import { add, cross, lookAt, normalize, perspective, scale, sub, type Vec3 } from '../math/mat4.ts'

const MAX_PITCH = (89 * Math.PI) / 180

/** World up for scenes that don't specify one. Many 3DGS scenes come from COLMAP, which is y-down. */
const DEFAULT_UP: Vec3 = [0, -1, 0]

/**
 * Orbit camera around a target point. Pure state + math; input lives in orbit-controls.ts.
 * Conventions (also in src/gpu/layout.ts): right-handed, view space looks down -Z,
 * WebGPU clip depth in [0, 1].
 */
export class OrbitCamera {
  target: Vec3 = [0, 0, 0]
  distance = 5
  /** Rotation around the up axis, radians. */
  yaw = 0
  /** Elevation above the plane perpendicular to up, radians. */
  pitch = 0.3
  fovY = (50 * Math.PI) / 180
  /** World up, unit length. Set per scene by frame(); flipUp() reverses it. */
  up: Vec3 = [...DEFAULT_UP]
  /** Rough scene size, used for near/far planes and zoom limits. */
  sceneRadius = 5

  private home = { target: [0, 0, 0] as Vec3, distance: 5, yaw: 0, pitch: 0.3 }

  eye(): Vec3 {
    // Orthonormal frame (a, b) perpendicular to up.
    const ref: Vec3 = Math.abs(this.up[1]) < 0.9 ? [0, 1, 0] : [0, 0, 1]
    const a = normalize(cross(this.up, ref))
    const b = cross(a, normalize(this.up))
    const cp = Math.cos(this.pitch)
    const dir = add(
      add(scale(a, cp * Math.sin(this.yaw)), scale(b, cp * Math.cos(this.yaw))),
      scale(normalize(this.up), Math.sin(this.pitch)),
    )
    return add(this.target, scale(dir, this.distance))
  }

  near(): number {
    return Math.max(this.distance * 0.01, this.sceneRadius * 1e-4)
  }

  far(): number {
    return this.distance + this.sceneRadius * 50
  }

  viewMatrix(out: Float32Array): Float32Array {
    return lookAt(out, this.eye(), this.target, this.up)
  }

  projectionMatrix(out: Float32Array, aspect: number): Float32Array {
    return perspective(out, this.fovY, aspect, this.near(), this.far())
  }

  /** Focal length in pixels for a viewport of the given height (square pixels, so fx = fy). */
  focal(viewportHeight: number): number {
    return (0.5 * viewportHeight) / Math.tan(this.fovY / 2)
  }

  orbit(dYaw: number, dPitch: number) {
    this.yaw += dYaw
    this.pitch = Math.max(-MAX_PITCH, Math.min(MAX_PITCH, this.pitch + dPitch))
  }

  /** Pans so the scene follows the pointer. dx/dy and viewportHeight in the same pixel units. */
  pan(dx: number, dy: number, viewportHeight: number) {
    const forward = normalize(sub(this.target, this.eye()))
    const right = normalize(cross(forward, this.up))
    const camUp = cross(right, forward)
    const worldPerPixel = (2 * this.distance * Math.tan(this.fovY / 2)) / viewportHeight
    this.target = add(this.target, add(scale(right, -dx * worldPerPixel), scale(camUp, dy * worldPerPixel)))
  }

  /** factor > 1 moves away, < 1 moves closer. */
  zoom(factor: number) {
    const min = this.sceneRadius * 1e-3
    const max = this.sceneRadius * 100
    this.distance = Math.max(min, Math.min(max, this.distance * factor))
  }

  flipUp() {
    this.up = scale(this.up, -1) as Vec3
  }

  /** Frames a point cloud, ignoring outliers (common in 3DGS captures). `up` is the scene's up direction. */
  frame(positions: Float32Array, up: Vec3 = DEFAULT_UP) {
    this.up = normalize(up)
    const count = positions.length / 3
    if (count === 0) return
    const step = Math.max(1, Math.floor(count / 20000))
    const xs: number[] = [], ys: number[] = [], zs: number[] = []
    for (let i = 0; i < count; i += step) {
      xs.push(positions[3 * i]); ys.push(positions[3 * i + 1]); zs.push(positions[3 * i + 2])
    }
    const median = (v: number[]) => v.sort((p, q) => p - q)[v.length >> 1]
    const center: Vec3 = [median(xs), median(ys), median(zs)]
    const dists = xs.map((x, i) => Math.hypot(x - center[0], ys[i] - center[1], zs[i] - center[2]))
    dists.sort((p, q) => p - q)
    const radius = Math.max(dists[Math.floor(dists.length * 0.9)] ?? 1, 1e-3)

    this.sceneRadius = radius
    this.home = {
      target: center,
      distance: radius / Math.sin(this.fovY / 2),
      yaw: 0,
      pitch: 0.3,
    }
    this.reset()
  }

  reset() {
    this.target = [...this.home.target]
    this.distance = this.home.distance
    this.yaw = this.home.yaw
    this.pitch = this.home.pitch
  }
}
