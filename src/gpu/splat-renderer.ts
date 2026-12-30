import cameraWgsl from '../shaders/camera.wgsl?raw'
import splat2dWgsl from '../core/splat2d.wgsl?raw'
import preprocessWgsl from '../core/preprocess.wgsl?raw'
import sortWgsl from '../core/sort.wgsl?raw'
import splatWgsl from '../core/splat.wgsl?raw'
import type { SplatBuffers } from './splat-buffers.ts'
import type { GpuTimer } from './gpu-timer.ts'
import {
  PREPROCESS_PARAMS_SIZE,
  PREPROCESS_WG_SIZE,
  SORT_BLOCK_SIZE,
  SORT_ELEMENTS_PER_THREAD,
  SORT_PARAMS_SIZE,
  SORT_PASSES,
  SORT_RADIX,
  SORT_SCAN_WORKGROUPS,
  SORT_WG_SIZE,
  SPLAT2D_SIZE,
} from './layout.ts'

/**
 * Premultiplied-alpha "over": expects back-to-front draw order (the sort key order in
 * preprocess.wgsl) and fs_main returning (rgb * alpha, alpha).
 */
const SPLAT_BLEND: GPUBlendState = {
  color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
  alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
}

const CLEAR_COLOR: GPUColor = { r: 0.07, g: 0.07, b: 0.08, a: 1 }

/** Per-scene buffers and bind groups. */
interface SceneResources {
  count: number
  numBlocks: number
  preprocessGroups: [GPUBindGroup, GPUBindGroup, GPUBindGroup]
  sortGroups: GPUBindGroup[]
  renderSplatsGroup: GPUBindGroup
  buffers: GPUBuffer[]
}

/**
 * Builds the preprocess → sort → render pipelines from the src/core/ shaders and
 * encodes them each frame. All layouts are in layout.ts.
 */
export class SplatRenderer {
  private readonly device: GPUDevice

  private readonly preprocessLayouts: [GPUBindGroupLayout, GPUBindGroupLayout, GPUBindGroupLayout]
  private readonly sortLayout: GPUBindGroupLayout
  private readonly renderSplatsLayout: GPUBindGroupLayout

  private readonly preprocessPipeline: GPUComputePipeline
  private readonly sortPipelines: { histogram: GPUComputePipeline; scan: GPUComputePipeline; scatter: GPUComputePipeline }
  private readonly renderPipeline: GPURenderPipeline

  private readonly cameraBuffer: GPUBuffer
  private readonly renderCameraGroup: GPUBindGroup
  private scene: SceneResources | null = null

  constructor(device: GPUDevice, format: GPUTextureFormat, cameraBuffer: GPUBuffer) {
    this.device = device
    this.cameraBuffer = cameraBuffer
    const C = GPUShaderStage.COMPUTE
    const VF = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT
    const uniform = (binding: number, visibility: number): GPUBindGroupLayoutEntry =>
      ({ binding, visibility, buffer: { type: 'uniform' } })
    const read = (binding: number, visibility: number): GPUBindGroupLayoutEntry =>
      ({ binding, visibility, buffer: { type: 'read-only-storage' } })
    const rw = (binding: number, visibility: number): GPUBindGroupLayoutEntry =>
      ({ binding, visibility, buffer: { type: 'storage' } })
    const bgl = (label: string, entries: GPUBindGroupLayoutEntry[]) => device.createBindGroupLayout({ label, entries })

    // --- Layouts (mirror the tables in layout.ts) ---
    this.preprocessLayouts = [
      bgl('preprocess g0 camera+params', [uniform(0, C), uniform(1, C)]),
      bgl('preprocess g1 attributes', [0, 1, 2, 3, 4].map((b) => read(b, C))),
      bgl('preprocess g2 outputs', [rw(0, C), rw(1, C), rw(2, C)]),
    ]
    this.sortLayout = bgl('sort', [uniform(0, C), read(1, C), read(2, C), rw(3, C), rw(4, C), rw(5, C)])
    const renderCameraLayout = bgl('render g0 camera', [uniform(0, VF)])
    this.renderSplatsLayout = bgl('render g1 splats', [read(0, VF), read(1, VF)])

    // --- Shaders ---
    const preprocessModule = createModule(device, [
      ['shaders/camera.wgsl', cameraWgsl],
      ['core/splat2d.wgsl', splat2dWgsl],
      ['core/preprocess.wgsl', preprocessWgsl],
    ])
    const sortModule = createModule(device, [['core/sort.wgsl', sortWgsl]])
    const splatModule = createModule(device, [
      ['shaders/camera.wgsl', cameraWgsl],
      ['core/splat2d.wgsl', splat2dWgsl],
      ['core/splat.wgsl', splatWgsl],
    ])

    // --- Pipelines ---
    this.preprocessPipeline = device.createComputePipeline({
      label: 'preprocess',
      layout: device.createPipelineLayout({ bindGroupLayouts: this.preprocessLayouts }),
      compute: { module: preprocessModule, entryPoint: 'main', constants: { WG_SIZE: PREPROCESS_WG_SIZE } },
    })

    const sortPipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [this.sortLayout] })
    const sortPipeline = (entryPoint: string) =>
      device.createComputePipeline({
        label: `sort ${entryPoint}`,
        layout: sortPipelineLayout,
        compute: {
          module: sortModule,
          entryPoint,
          constants: { WG_SIZE: SORT_WG_SIZE, ELEMENTS_PER_THREAD: SORT_ELEMENTS_PER_THREAD },
        },
      })
    this.sortPipelines = {
      histogram: sortPipeline('histogram'),
      scan: sortPipeline('scan'),
      scatter: sortPipeline('scatter'),
    }

    this.renderPipeline = device.createRenderPipeline({
      label: 'splat render',
      layout: device.createPipelineLayout({ bindGroupLayouts: [renderCameraLayout, this.renderSplatsLayout] }),
      vertex: { module: splatModule, entryPoint: 'vs_main' },
      fragment: { module: splatModule, entryPoint: 'fs_main', targets: [{ format, blend: SPLAT_BLEND }] },
      primitive: { topology: 'triangle-strip' },
    })

    this.renderCameraGroup = device.createBindGroup({
      label: 'render camera',
      layout: renderCameraLayout,
      entries: [{ binding: 0, resource: { buffer: cameraBuffer } }],
    })
  }

  /** Allocates the per-scene intermediate buffers and bind groups. Pass null to unload. */
  setScene(splats: SplatBuffers | null) {
    this.destroyScene()
    if (!splats) return

    const device = this.device
    const N = splats.count
    const numBlocks = Math.ceil(N / SORT_BLOCK_SIZE)
    const buffers: GPUBuffer[] = []

    const maxBinding = device.limits.maxStorageBufferBindingSize
    const storage = (label: string, size: number) => {
      if (size > maxBinding) {
        throw new Error(
          `Scene too large for this GPU: ${label} needs ${(size / 2 ** 20).toFixed(0)} MiB, ` +
            `maxStorageBufferBindingSize is ${(maxBinding / 2 ** 20).toFixed(0)} MiB.`,
        )
      }
      const b = device.createBuffer({ label, size: Math.max(4, size), usage: GPUBufferUsage.STORAGE })
      buffers.push(b)
      return b
    }
    const uniform = (label: string, data: Uint32Array) => {
      const b = device.createBuffer({ label, size: data.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
      device.queue.writeBuffer(b, 0, data)
      buffers.push(b)
      return b
    }

    try {
      const splats2d = storage('splats2d', N * SPLAT2D_SIZE)
      const keys = [storage('sort keys A', N * 4), storage('sort keys B', N * 4)]
      const values = [storage('sort values A', N * 4), storage('sort values B', N * 4)]
      const histograms = storage('sort histograms', SORT_RADIX * numBlocks * 4)

      const ppData = new Uint32Array(PREPROCESS_PARAMS_SIZE / 4)
      ppData.set([N, splats.shDegree])
      const preprocessParams = uniform('preprocess params', ppData)

      const group = (label: string, layout: GPUBindGroupLayout, bufs: GPUBuffer[]) =>
        device.createBindGroup({
          label,
          layout,
          entries: bufs.map((buffer, binding) => ({ binding, resource: { buffer } })),
        })

      const sortGroups: GPUBindGroup[] = []
      for (let p = 0; p < SORT_PASSES; p++) {
        const params = new Uint32Array(SORT_PARAMS_SIZE / 4)
        params.set([N, 8 * p, numBlocks, 0])
        const [i, o] = p % 2 === 0 ? [0, 1] : [1, 0]
        sortGroups.push(
          group(`sort pass ${p}`, this.sortLayout, [
            uniform(`sort params ${p}`, params),
            keys[i], values[i], keys[o], values[o], histograms,
          ]),
        )
      }

      // After an even number of passes the sorted values are back in A.
      const sorted = values[SORT_PASSES % 2]

      this.scene = {
        count: N,
        numBlocks,
        preprocessGroups: [
          group('preprocess g0', this.preprocessLayouts[0], [this.cameraBuffer, preprocessParams]),
          group('preprocess g1', this.preprocessLayouts[1], [splats.position, splats.scale, splats.rotation, splats.opacity, splats.sh]),
          group('preprocess g2', this.preprocessLayouts[2], [splats2d, keys[0], values[0]]),
        ],
        sortGroups,
        renderSplatsGroup: group('render splats', this.renderSplatsLayout, [splats2d, sorted]),
        buffers,
      }
    } catch (err) {
      buffers.forEach((b) => b.destroy())
      throw err
    }
  }

  /** Encodes preprocess → sort → render into `encoder`, drawing into `view`. */
  encode(encoder: GPUCommandEncoder, view: GPUTextureView, timer: GpuTimer) {
    const s = this.scene

    if (s) {
      const pre = encoder.beginComputePass({ label: 'preprocess', timestampWrites: timer.passWrites('preprocess') })
      pre.setPipeline(this.preprocessPipeline)
      s.preprocessGroups.forEach((g, i) => pre.setBindGroup(i, g))
      this.dispatch2D(pre, Math.ceil(s.count / PREPROCESS_WG_SIZE))
      pre.end()

      const sort = encoder.beginComputePass({ label: 'sort', timestampWrites: timer.passWrites('sort') })
      for (let p = 0; p < SORT_PASSES; p++) {
        sort.setBindGroup(0, s.sortGroups[p])
        sort.setPipeline(this.sortPipelines.histogram)
        this.dispatch2D(sort, s.numBlocks)
        sort.setPipeline(this.sortPipelines.scan)
        sort.dispatchWorkgroups(SORT_SCAN_WORKGROUPS)
        sort.setPipeline(this.sortPipelines.scatter)
        this.dispatch2D(sort, s.numBlocks)
      }
      sort.end()
    }

    const render = encoder.beginRenderPass({
      label: 'render',
      timestampWrites: timer.passWrites('render'),
      colorAttachments: [{ view, clearValue: CLEAR_COLOR, loadOp: 'clear', storeOp: 'store' }],
    })
    if (s) {
      render.setPipeline(this.renderPipeline)
      render.setBindGroup(0, this.renderCameraGroup)
      render.setBindGroup(1, s.renderSplatsGroup)
      render.draw(4, s.count)
    }
    render.end()
  }

  /** Splits a workgroup count into (x, y) so x stays within the per-dimension limit. */
  private dispatch2D(pass: GPUComputePassEncoder, workgroups: number) {
    if (workgroups === 0) return
    const x = Math.min(workgroups, this.device.limits.maxComputeWorkgroupsPerDimension)
    pass.dispatchWorkgroups(x, Math.ceil(workgroups / x))
  }

  private destroyScene() {
    this.scene?.buffers.forEach((b) => b.destroy())
    this.scene = null
  }

  destroy() {
    this.destroyScene()
  }
}

/**
 * Concatenates WGSL sources and logs compilation messages against the original
 * file and line, so errors in a prepended file point at the right place.
 */
function createModule(device: GPUDevice, sources: [name: string, code: string][]): GPUShaderModule {
  const label = sources.at(-1)![0]
  const starts: { name: string; firstLine: number }[] = []
  let line = 1
  for (const [name, code] of sources) {
    starts.push({ name, firstLine: line })
    line += code.split('\n').length
  }
  const module = device.createShaderModule({ label, code: sources.map(([, code]) => code).join('\n') })

  module.getCompilationInfo().then((info) => {
    for (const m of info.messages) {
      const src = starts.findLast((s) => s.firstLine <= m.lineNum) ?? starts[0]
      const where = m.lineNum ? `src/${src.name}:${m.lineNum - src.firstLine + 1}:${m.linePos}` : label
      const log = m.type === 'error' ? console.error : m.type === 'warning' ? console.warn : console.info
      log(`[wgsl] ${where} ${m.message}`)
    }
  })
  return module
}
