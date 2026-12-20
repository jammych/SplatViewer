import './style.css'
import { GpuUnavailableError, initGpu } from './gpu/device.ts'
import { configureCanvas, observeCanvasSize } from './gpu/canvas.ts'
import { clearMessage, showError, showNotice } from './ui/error.ts'

const MAX_RECOVERY_ATTEMPTS = 3
const canvas = document.querySelector<HTMLCanvasElement>('#gpu-canvas')!

let recoveryAttempts = 0

async function start(): Promise<void> {
  const { device } = await initGpu()
  const { context } = configureCanvas(canvas, device)
  const stopObserving = observeCanvasSize(canvas, device)

  if (import.meta.env.DEV) {
    ;(window as unknown as { __splat: unknown }).__splat = { device, context }
  }

  let frameId = 0
  const frame = () => {
    const encoder = device.createCommandEncoder({ label: 'frame' })
    const pass = encoder.beginRenderPass({
      label: 'clear',
      colorAttachments: [
        {
          view: context.getCurrentTexture().createView(),
          clearValue: { r: 0.07, g: 0.07, b: 0.08, a: 1 },
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
    })
    // Splat rendering plugs in here.
    pass.end()
    device.queue.submit([encoder.finish()])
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

start().catch(fail)
