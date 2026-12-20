import { GpuUnavailableError } from './device.ts'

export interface CanvasTarget {
  context: GPUCanvasContext
  format: GPUTextureFormat
}

export function configureCanvas(canvas: HTMLCanvasElement, device: GPUDevice): CanvasTarget {
  const context = canvas.getContext('webgpu')
  if (!context) {
    throw new GpuUnavailableError(
      'Could not create a WebGPU canvas context.',
      'The browser exposes WebGPU but refused a canvas context. Try reloading or another browser.',
    )
  }
  const format = navigator.gpu.getPreferredCanvasFormat()
  context.configure({ device, format, alphaMode: 'opaque' })
  return { context, format }
}

/**
 * Keeps canvas.width/height equal to its on-screen size in device pixels,
 * clamped to the device's max 2D texture size. The swap chain follows the
 * canvas size automatically; `onResize` is for anything else sized to it
 * (depth textures, offscreen targets, projection aspect).
 * Returns a function that stops observing.
 */
export function observeCanvasSize(
  canvas: HTMLCanvasElement,
  device: GPUDevice,
  onResize?: (width: number, height: number) => void,
): () => void {
  const maxDim = device.limits.maxTextureDimension2D
  const clamp = (v: number) => Math.max(1, Math.min(Math.round(v), maxDim))

  const observer = new ResizeObserver((entries) => {
    for (const entry of entries) {
      let width: number
      let height: number
      const dpBox = entry.devicePixelContentBoxSize?.[0]
      if (dpBox) {
        width = dpBox.inlineSize
        height = dpBox.blockSize
      } else {
        const box = entry.contentBoxSize[0]
        width = box.inlineSize * devicePixelRatio
        height = box.blockSize * devicePixelRatio
      }
      width = clamp(width)
      height = clamp(height)
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width
        canvas.height = height
        onResize?.(width, height)
      }
    }
  })

  try {
    observer.observe(canvas, { box: 'device-pixel-content-box' })
  } catch {
    // Safari doesn't support device-pixel-content-box; fall back to content-box × DPR.
    observer.observe(canvas, { box: 'content-box' })
  }

  return () => observer.disconnect()
}
