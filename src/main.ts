import './style.css'
import { GpuUnavailableError, initGpu } from './gpu/device.ts'
import { configureCanvas, observeCanvasSize } from './gpu/canvas.ts'
import { CameraUniform } from './gpu/camera-uniform.ts'
import { uploadSplats, type SplatBuffers } from './gpu/splat-buffers.ts'
import { GpuTimer } from './gpu/gpu-timer.ts'
import { SplatRenderer } from './gpu/splat-renderer.ts'
import { GizmoRenderer } from './gpu/gizmo-renderer.ts'
import { StatsPanel } from './ui/stats-panel.ts'
import { OrbitCamera } from './camera/orbit-camera.ts'
import { attachOrbitControls } from './camera/orbit-controls.ts'
import type { Vec3 } from './math/mat4.ts'
import { loadPly } from './io/loadPly.ts'
import { setupPlyDrop } from './io/drop.ts'
import type { SplatData } from './io/ply.ts'
import { clearMessage, showError, showNotice } from './ui/error.ts'
import { setStatus } from './ui/status.ts'

const MAX_RECOVERY_ATTEMPTS = 3
const IDLE_STATUS = 'Drop a .ply file to load · drag: orbit · right/shift-drag: pan · wheel/pinch: zoom · R: reset · U: flip up'
const canvas = document.querySelector<HTMLCanvasElement>('#gpu-canvas')!

// Camera, input and loaded scene outlive any one GPU device (they survive device loss).
const camera = new OrbitCamera()
attachOrbitControls(canvas, camera)
let scene: { name: string; data: SplatData } | null = null
const stats = new StatsPanel()

/** Per-device resources; null while there is no working device. */
let gpu: {
  device: GPUDevice
  camera: CameraUniform
  timer: GpuTimer
  renderer: SplatRenderer
  gizmo: GizmoRenderer
  splats: SplatBuffers | null
} | null = null

let recoveryAttempts = 0

function uploadScene() {
  if (!gpu || !scene) return
  gpu.renderer.setScene(null)
  gpu.splats?.destroy()
  gpu.splats = null
  gpu.splats = uploadSplats(gpu.device, scene.data)
  gpu.renderer.setScene(gpu.splats)
}

async function start(): Promise<void> {
  const { device } = await initGpu()
  const { context, format } = configureCanvas(canvas, device)
  const stopObserving = observeCanvasSize(canvas, device)
  const timer = new GpuTimer(device, (timings) => stats.setPassTimings(timings))
  stats.setGpuTimingSupported(timer.supported)
  const cameraUniform = new CameraUniform(device)
  const renderer = new SplatRenderer(device, format, cameraUniform.buffer)
  const gizmo = new GizmoRenderer(device, format, cameraUniform.buffer)
  gpu = { device, camera: cameraUniform, timer, renderer, gizmo, splats: null }

  if (scene) {
    try {
      uploadScene()
    } catch (err) {
      setStatus(err instanceof Error ? err.message : String(err), 'error')
    }
  }

  if (import.meta.env.DEV) {
    ;(window as unknown as { __splat: unknown }).__splat = { gpu, context, camera, get scene() { return scene } }
  }

  let frameId = 0
  const frame = (now: number) => {
    stats.tickFrame(now)
    stats.setCamera(camera)
    gpu!.camera.update(camera, canvas.width, canvas.height)
    timer.beginFrame()

    const encoder = device.createCommandEncoder({ label: 'frame' })
    const view = context.getCurrentTexture().createView()
    renderer.encode(encoder, view, timer)
    if (stats.showGizmo) {
      gizmo.encode(encoder, view, camera, canvas.width, canvas.height, canvas.width / canvas.clientWidth)
    }
    timer.resolve(encoder)
    device.queue.submit([encoder.finish()])
    timer.afterSubmit()
    frameId = requestAnimationFrame(frame)
  }
  frameId = requestAnimationFrame(frame)

  clearMessage()
  // A device that has run for a while counts as a successful recovery.
  const resetAttempts = setTimeout(() => (recoveryAttempts = 0), 5000)

  device.lost.then((info) => {
    cancelAnimationFrame(frameId)
    clearTimeout(resetAttempts)
    stopObserving()
    context.unconfigure()
    gpu?.timer.destroy()
    gpu = null // buffers belong to the lost device; nothing to destroy

    if (info.reason === 'destroyed') {
      console.info('[gpu] device destroyed intentionally')
      return
    }

    console.warn(`[gpu] device lost: ${info.message}`)
    if (recoveryAttempts >= MAX_RECOVERY_ATTEMPTS) {
      showError('GPU device lost', `Recovery failed after ${MAX_RECOVERY_ATTEMPTS} attempts. ${info.message}`)
      return
    }
    recoveryAttempts++
    showNotice('GPU device lost — recovering…', info.message)
    start().catch(fail)
  })
}

function fail(err: unknown) {
  console.error(err)
  if (err instanceof GpuUnavailableError) {
    showError(err.message, err.hint)
  } else {
    showError('Failed to initialise WebGPU', err instanceof Error ? err.message : String(err))
  }
}

// --- .ply loading ----------------------------------------------------------

let loadToken = 0

async function loadFile(file: File, up?: Vec3) {
  const token = ++loadToken
  const mb = (file.size / 2 ** 20).toFixed(1)
  setStatus(`Loading ${file.name} (${mb} MB)…`)
  const t0 = performance.now()
  try {
    const data = await loadPly(file)
    if (token !== loadToken) return // a newer drop superseded this one
    if (data.count === 0) throw new Error('The file contains no splats.')

    scene = { name: file.name, data }
    camera.frame(data.position, up)
    uploadScene()
    stats.setScene(data.count, data.shDegree)

    const ms = (performance.now() - t0).toFixed(0)
    setStatus(`${file.name}: ${data.count.toLocaleString()} splats, SH degree ${data.shDegree} · loaded in ${ms} ms`)
  } catch (err) {
    if (token !== loadToken) return
    console.error(err)
    setStatus(`Could not load ${file.name}: ${err instanceof Error ? err.message : String(err)}`, 'error')
  }
}

setupPlyDrop((file) => loadFile(file), (reason) => setStatus(reason, 'error'))
setStatus(IDLE_STATUS)

/** Parses DEV_UP, e.g. "0.027,-0.76,-0.649". Any length works; the camera normalizes it. */
function parseUp(text: string): Vec3 {
  const v = text.split(',').map((part) => (part.trim() ? Number(part) : NaN))
  if (v.length !== 3 || !v.every(Number.isFinite) || Math.hypot(...v) === 0) {
    throw new Error(`DEV_UP must be three numbers like 0,-1,0 (got "${text}")`)
  }
  return v as Vec3
}

/** Dev only: load the file set as DEV_PLY (with up direction DEV_UP) in .env.local (served by vite.config.ts). */
async function loadDevPly() {
  const res = await fetch('/__dev.ply')
  if (res.status === 204) return // DEV_PLY is not set
  if (!res.ok) throw new Error(await res.text())
  const name = decodeURIComponent(res.headers.get('X-File-Name') ?? 'dev.ply')
  const upText = res.headers.get('X-Scene-Up')
  const up = upText ? parseUp(decodeURIComponent(upText)) : undefined
  if (loadToken === 0) setStatus(`Loading ${name}…`)
  const blob = await res.blob()
  if (loadToken !== 0) return // a file was dropped meanwhile; keep that one
  await loadFile(new File([blob], name), up)
}

if (import.meta.env.DEV) {
  loadDevPly().catch((err) => {
    console.error(err)
    if (loadToken === 0) setStatus(`Auto-load failed: ${err instanceof Error ? err.message : String(err)}`, 'error')
  })
}

start().catch(fail)
