import GUI, { type Controller } from 'lil-gui'
import type { OrbitCamera } from '../camera/orbit-camera.ts'
import type { PassTimings } from '../gpu/gpu-timer.ts'
import { normalize, sub, type Vec3 } from '../math/mat4.ts'

const FPS_INTERVAL_MS = 500

const formatVec = (v: Vec3) => v.map((c) => c.toFixed(2)).join(', ')

/** lil-gui panel: splat count, FPS, per-pass GPU time and camera vectors, plus the gizmo toggle. */
export class StatsPanel {
  private readonly gui = new GUI({ title: 'Splat Lab' })
  private readonly gpuFolder: GUI
  private readonly values: Record<string, string> = {
    splats: '—',
    shDegree: '—',
    fps: '—',
    frame: '—',
    gpuTotal: '—',
    eye: '—',
    forward: '—',
  }
  private readonly options = { gizmo: true }
  private readonly passValues: Record<string, string> = {}
  private readonly passControllers = new Map<string, Controller>()
  private readonly controllers: Controller[] = []
  private readonly gpuTotal: Controller

  private frames = 0
  private fpsStart = performance.now()

  constructor() {
    const stats = this.gui.addFolder('Stats')
    const add = (key: string, label: string, folder = stats) => {
      const c = folder.add(this.values, key).name(label).disable()
      this.controllers.push(c)
      return c
    }
    add('splats', 'Splats')
    add('shDegree', 'SH degree')
    add('fps', 'FPS')
    add('frame', 'Frame time')

    this.gpuFolder = this.gui.addFolder('GPU time')
    this.gpuTotal = add('gpuTotal', 'Total', this.gpuFolder)

    const cameraFolder = this.gui.addFolder('Camera (.ply coordinates)')
    cameraFolder.add(this.options, 'gizmo').name('Show axes')
    add('eye', 'Position', cameraFolder)
    add('forward', 'Forward', cameraFolder)
  }

  setScene(count: number | null, shDegree: number | null) {
    this.values.splats = count === null ? '—' : count.toLocaleString()
    this.values.shDegree = shDegree === null ? '—' : String(shDegree)
    this.refresh()
  }

  /** Call once per rendered frame. */
  tickFrame(now: number) {
    this.frames++
    const elapsed = now - this.fpsStart
    if (elapsed < FPS_INTERVAL_MS) return
    this.values.fps = ((this.frames * 1000) / elapsed).toFixed(0)
    this.values.frame = `${(elapsed / this.frames).toFixed(2)} ms`
    this.frames = 0
    this.fpsStart = now
    this.refresh()
  }

  get showGizmo(): boolean {
    return this.options.gizmo
  }

  /** Reference values for what shaders derive from the view matrix. Shown at the next refresh. */
  setCamera(camera: OrbitCamera) {
    const eye = camera.eye()
    this.values.eye = formatVec(eye)
    this.values.forward = formatVec(normalize(sub(camera.target, eye)))
  }

  /** Whether timestamp queries are available on the current device. */
  setGpuTimingSupported(supported: boolean) {
    this.values.gpuTotal = supported ? '—' : 'unsupported'
    this.gpuTotal.name(supported ? 'Total' : 'Timestamp queries')
    for (const c of this.passControllers.values()) c.show(supported)
    this.refresh()
  }

  setPassTimings(timings: PassTimings) {
    let total = 0
    for (const [name, ms] of timings) {
      total += ms
      this.passValues[name] = `${ms.toFixed(3)} ms`
      if (!this.passControllers.has(name)) {
        this.passControllers.set(name, this.gpuFolder.add(this.passValues, name).name(name).disable())
      }
    }
    // Passes that stopped running (e.g. not used this frame) show a dash rather than a stale value.
    for (const name of this.passControllers.keys()) {
      if (!timings.has(name)) this.passValues[name] = '—'
    }
    this.values.gpuTotal = `${total.toFixed(3)} ms`
    this.refresh()
  }

  private refresh() {
    this.controllers.forEach((c) => c.updateDisplay())
    this.passControllers.forEach((c) => c.updateDisplay())
  }
}
