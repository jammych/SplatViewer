import './style.css'
import { GpuUnavailableError, initGpu } from './gpu/device.ts'
import { configureCanvas, observeCanvasSize } from './gpu/canvas.ts'
import { CameraUniform } from './gpu/camera-uniform.ts'
import { uploadSplats, type SplatBuffers } from './gpu/splat-buffers.ts'
import { GpuTimer } from './gpu/gpu-timer.ts'
import { StatsPanel } from './ui/stats-panel.ts'
import { OrbitCamera } from './camera/orbit-camera.ts'
import { attachOrbitControls } from './camera/orbit-controls.ts'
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
let gpu: { device: GPUDevice; camera: CameraUniform; timer: GpuTimer; splats: SplatBuffers | null } | null = null

let recoveryAttempts = 0

function uploadScene() {
  if (!gpu || !scene) return
  gpu.splats?.destroy()
  gpu.splats = null
  gpu.splats = uploadSplats(gpu.device, scene.data)
}

async function start(): Promise<void> {
  const { device } = await initGpu()
  const { context } = configureCanvas(canvas, device)
  const stopObserving = observeCanvasSize(canvas, device)
  const timer = new GpuTimer(device, (timings) => stats.setPassTimings(timings))
  stats.setGpuTimingSupported(timer.supported)
  gpu = { device, camera: new CameraUniform(device), timer, splats: null }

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
    gpu!.camera.update(camera, canvas.width, canvas.height)
    timer.beginFrame()

    const encoder = device.createCommandEncoder({ label: 'frame' })
    const pass = encoder.beginRenderPass({
      label: 'clear',
      timestampWrites: timer.passWrites('clear'),
      colorAttachments: [
        {
          view: context.getCurrentTexture().createView(),
          clearValue: { r: 0.07, g: 0.07, b: 0.08, a: 1 },
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
    })
    // Splat rendering plugs in here: gpu.camera.buffer + gpu.splats.
    // Time each new pass with `timestampWrites: timer.passWrites('<name>')`.
    pass.end()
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

async function loadFile(file: File) {
  const token = ++loadToken
  const mb = (file.size / 2 ** 20).toFixed(1)
  setStatus(`Loading ${file.name} (${mb} MB)…`)
  const t0 = performance.now()
  try {
    const data = await loadPly(file)
    if (token !== loadToken) return // a newer drop superseded this one
    if (data.count === 0) throw new Error('The file contains no splats.')

    scene = { name: file.name, data }
    camera.frame(data.position)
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

setupPlyDrop(loadFile, (reason) => setStatus(reason, 'error'))
setStatus(IDLE_STATUS)

start().catch(fail)
