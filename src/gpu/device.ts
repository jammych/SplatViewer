/** Thrown when WebGPU can't be used at all. `hint` is shown to the user. */
export class GpuUnavailableError extends Error {
  readonly hint: string

  constructor(message: string, hint: string) {
    super(message)
    this.name = 'GpuUnavailableError'
    this.hint = hint
  }
}

export interface Gpu {
  adapter: GPUAdapter
  device: GPUDevice
}

/**
 * Requests a high-performance adapter and a device whose storage-buffer and
 * buffer-size limits are raised to the adapter's maximum (splat data is large).
 * The caller owns `device.lost` handling.
 */
export async function initGpu(): Promise<Gpu> {
  if (!('gpu' in navigator) || !navigator.gpu) {
    const hint = window.isSecureContext
      ? 'Use Chrome or Edge 113+, Safari 26+, or Firefox 141+ (Windows). ' +
        'If your browser should support it, check that WebGPU is not disabled by a flag or a GPU blocklist.'
      : 'WebGPU only works in a secure context. Open the page over https:// or via http://localhost.'
    throw new GpuUnavailableError('WebGPU is not available in this browser.', hint)
  }

  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })
  if (!adapter) {
    throw new GpuUnavailableError(
      'No suitable GPU adapter was found.',
      'Your GPU or driver may be unsupported or blocklisted. Try updating drivers or another browser.',
    )
  }

  const requiredLimits = {
    maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
    maxBufferSize: adapter.limits.maxBufferSize,
  }

  // Optional: per-pass GPU timing. Not every adapter/browser exposes it.
  const requiredFeatures: GPUFeatureName[] = adapter.features.has('timestamp-query') ? ['timestamp-query'] : []

  const device = await adapter.requestDevice({ requiredLimits, requiredFeatures })
  console.info(`[gpu] timestamp-query: ${device.features.has('timestamp-query') ? 'enabled' : 'unavailable'}`)

  console.info('[gpu] limits', {
    maxStorageBufferBindingSize: {
      requested: requiredLimits.maxStorageBufferBindingSize,
      granted: device.limits.maxStorageBufferBindingSize,
    },
    maxBufferSize: { requested: requiredLimits.maxBufferSize, granted: device.limits.maxBufferSize },
  })

  device.addEventListener('uncapturederror', (event) => {
    console.error('[gpu] uncaptured error:', (event as GPUUncapturedErrorEvent).error.message)
  })

  return { adapter, device }
}
