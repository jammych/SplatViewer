/**
 * Per-pass GPU timing with the 'timestamp-query' feature.
 *
 * Per frame:
 *   timer.beginFrame()
 *   encoder.beginComputePass({ timestampWrites: timer.passWrites('sort'), ... })
 *   encoder.beginRenderPass({ timestampWrites: timer.passWrites('blend'), ... })
 *   timer.resolve(encoder)        // before encoder.finish()
 *   device.queue.submit(...)
 *   timer.afterSubmit()
 *
 * passWrites() returns undefined when timing is unsupported or this frame is skipped
 * (all readback buffers still in flight), so it can be passed straight through.
 *
 * Results are averaged and published every PUBLISH_INTERVAL_MS via onResults,
 * as milliseconds per pass in the order the passes ran.
 *
 * Note: Chrome quantizes timestamps to 100 µs by default. For finer values enable
 * chrome://flags/#enable-webgpu-developer-features.
 */

const MAX_PASSES = 16
const READBACK_BUFFERS = 3
const PUBLISH_INTERVAL_MS = 500

export type PassTimings = Map<string, number>

export class GpuTimer {
  readonly supported: boolean

  private readonly querySet?: GPUQuerySet
  private readonly resolveBuffer?: GPUBuffer
  private readonly freeReadbacks: GPUBuffer[] = []

  private framePasses: string[] = []
  private frameReadback: GPUBuffer | null = null
  private pending: { buffer: GPUBuffer; passes: string[] } | null = null

  private sums = new Map<string, { total: number; count: number }>()
  private lastPublish = performance.now()
  private destroyed = false
  private readonly onResults: (timings: PassTimings) => void

  constructor(device: GPUDevice, onResults: (timings: PassTimings) => void) {
    this.onResults = onResults
    this.supported = device.features.has('timestamp-query')
    if (!this.supported) return

    const bytes = MAX_PASSES * 2 * 8
    this.querySet = device.createQuerySet({ label: 'pass timestamps', type: 'timestamp', count: MAX_PASSES * 2 })
    this.resolveBuffer = device.createBuffer({
      label: 'timestamp resolve',
      size: bytes,
      usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
    })
    for (let i = 0; i < READBACK_BUFFERS; i++) {
      this.freeReadbacks.push(
        device.createBuffer({
          label: `timestamp readback ${i}`,
          size: bytes,
          usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        }),
      )
    }
  }

  beginFrame() {
    this.framePasses = []
    this.frameReadback = this.supported ? (this.freeReadbacks.pop() ?? null) : null
  }

  /** timestampWrites for a render or compute pass, or undefined if not timing this frame. */
  passWrites(name: string): GPURenderPassTimestampWrites | undefined {
    if (!this.frameReadback || this.framePasses.length >= MAX_PASSES) return undefined
    const i = this.framePasses.length
    this.framePasses.push(name)
    return { querySet: this.querySet!, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 }
  }

  resolve(encoder: GPUCommandEncoder) {
    const readback = this.frameReadback
    if (!readback) return
    if (this.framePasses.length === 0) {
      this.freeReadbacks.push(readback)
      this.frameReadback = null
      return
    }
    const count = this.framePasses.length * 2
    encoder.resolveQuerySet(this.querySet!, 0, count, this.resolveBuffer!, 0)
    encoder.copyBufferToBuffer(this.resolveBuffer!, 0, readback, 0, count * 8)
    this.pending = { buffer: readback, passes: this.framePasses }
    this.frameReadback = null
  }

  afterSubmit() {
    const job = this.pending
    if (!job) return
    this.pending = null
    job.buffer
      .mapAsync(GPUMapMode.READ, 0, job.passes.length * 16)
      .then(() => {
        if (this.destroyed) return
        const ts = new BigUint64Array(job.buffer.getMappedRange(0, job.passes.length * 16))
        job.passes.forEach((name, i) => {
          // Timestamps can be equal or even out of order on some implementations; clamp.
          const ns = ts[2 * i + 1] > ts[2 * i] ? Number(ts[2 * i + 1] - ts[2 * i]) : 0
          const s = this.sums.get(name) ?? { total: 0, count: 0 }
          s.total += ns / 1e6
          s.count++
          this.sums.set(name, s)
        })
        job.buffer.unmap()
        this.freeReadbacks.push(job.buffer)
        this.publishIfDue()
      })
      .catch(() => {
        // Device lost or destroyed; nothing to report.
      })
  }

  private publishIfDue() {
    const now = performance.now()
    if (now - this.lastPublish < PUBLISH_INTERVAL_MS) return
    this.lastPublish = now
    const out: PassTimings = new Map()
    for (const [name, s] of this.sums) out.set(name, s.total / s.count)
    this.sums.clear()
    this.onResults(out)
  }

  destroy() {
    this.destroyed = true
    this.querySet?.destroy()
    this.resolveBuffer?.destroy()
    this.freeReadbacks.forEach((b) => b.destroy())
  }
}
