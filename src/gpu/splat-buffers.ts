import type { SplatData } from '../io/ply.ts'

/** Storage buffers for splat attributes (layout in layout.ts). */
export interface SplatBuffers {
  count: number
  shDegree: number
  position: GPUBuffer
  scale: GPUBuffer
  rotation: GPUBuffer
  opacity: GPUBuffer
  sh: GPUBuffer
  destroy(): void
}

export function uploadSplats(device: GPUDevice, data: SplatData): SplatBuffers {
  const maxBinding = device.limits.maxStorageBufferBindingSize
  const attrs = { position: data.position, scale: data.scale, rotation: data.rotation, opacity: data.opacity, sh: data.sh }

  for (const [name, array] of Object.entries(attrs)) {
    if (array.byteLength > maxBinding) {
      const mb = (n: number) => (n / 2 ** 20).toFixed(0)
      throw new Error(
        `Scene too large for this GPU: the ${name} buffer needs ${mb(array.byteLength)} MiB ` +
          `but maxStorageBufferBindingSize is ${mb(maxBinding)} MiB.`,
      )
    }
  }

  const created: GPUBuffer[] = []
  const make = (name: string, array: Float32Array) => {
    const buffer = device.createBuffer({
      label: `splat ${name}`,
      size: Math.max(4, array.byteLength),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    })
    device.queue.writeBuffer(buffer, 0, array)
    created.push(buffer)
    return buffer
  }

  return {
    count: data.count,
    shDegree: data.shDegree,
    position: make('position', attrs.position),
    scale: make('scale', attrs.scale),
    rotation: make('rotation', attrs.rotation),
    opacity: make('opacity', attrs.opacity),
    sh: make('sh', attrs.sh),
    destroy: () => created.forEach((b) => b.destroy()),
  }
}
