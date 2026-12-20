import {
  SPLAT_OPACITY_FLOATS,
  SPLAT_POSITION_FLOATS,
  SPLAT_ROTATION_FLOATS,
  SPLAT_SCALE_FLOATS,
  shFloatsPerSplat,
} from '../gpu/layout.ts'

/** Raw splat attributes. Layout and units are documented in src/gpu/layout.ts. */
export interface SplatData {
  count: number
  /** Spherical-harmonics degree, 0–3. */
  shDegree: number
  position: Float32Array
  scale: Float32Array
  rotation: Float32Array
  opacity: Float32Array
  sh: Float32Array
}

type PlyType = 'int8' | 'uint8' | 'int16' | 'uint16' | 'int32' | 'uint32' | 'float32' | 'float64'

const TYPE_ALIASES: Record<string, PlyType> = {
  char: 'int8', int8: 'int8',
  uchar: 'uint8', uint8: 'uint8',
  short: 'int16', int16: 'int16',
  ushort: 'uint16', uint16: 'uint16',
  int: 'int32', int32: 'int32',
  uint: 'uint32', uint32: 'uint32',
  float: 'float32', float32: 'float32',
  double: 'float64', float64: 'float64',
}

const TYPE_SIZES: Record<PlyType, number> = {
  int8: 1, uint8: 1, int16: 2, uint16: 2, int32: 4, uint32: 4, float32: 4, float64: 8,
}

interface PlyProperty {
  name: string
  type: PlyType
  /** Byte offset within one element row. */
  offset: number
}

interface PlyElement {
  name: string
  count: number
  properties: PlyProperty[]
  /** Bytes per row; -1 if the element has list properties (variable size). */
  stride: number
}

export interface PlyHeader {
  elements: PlyElement[]
  /** Byte offset of the first byte after the header. */
  dataOffset: number
}

const MAX_HEADER_BYTES = 1 << 20

export function parsePlyHeader(buffer: ArrayBuffer): PlyHeader {
  const head = new Uint8Array(buffer, 0, Math.min(buffer.byteLength, MAX_HEADER_BYTES))
  // windows-1252 maps every byte to exactly one UTF-16 unit, so string index == byte offset.
  const text = new TextDecoder('windows-1252').decode(head)

  if (!text.startsWith('ply')) throw new Error('Not a PLY file (missing "ply" magic).')
  const endMatch = /end_header[ \t]*\r?\n/.exec(text)
  if (!endMatch) throw new Error('PLY header has no end_header line (or is larger than 1 MB).')
  const dataOffset = endMatch.index + endMatch[0].length

  const elements: PlyElement[] = []
  let format: string | undefined

  for (const raw of text.slice(0, endMatch.index).split(/\r?\n/)) {
    const tokens = raw.trim().split(/\s+/)
    switch (tokens[0]) {
      case 'format':
        format = tokens[1]
        break
      case 'element': {
        const count = Number(tokens[2])
        if (!tokens[1] || !Number.isInteger(count) || count < 0) {
          throw new Error(`Malformed PLY element line: "${raw.trim()}"`)
        }
        elements.push({ name: tokens[1], count, properties: [], stride: 0 })
        break
      }
      case 'property': {
        const element = elements.at(-1)
        if (!element) throw new Error('PLY property declared before any element.')
        if (tokens[1] === 'list') {
          element.stride = -1
          element.properties.push({ name: tokens[4], type: 'uint8', offset: -1 })
          break
        }
        const type = TYPE_ALIASES[tokens[1]]
        if (!type || !tokens[2]) throw new Error(`Unsupported PLY property: "${raw.trim()}"`)
        if (element.stride >= 0) {
          element.properties.push({ name: tokens[2], type, offset: element.stride })
          element.stride += TYPE_SIZES[type]
        }
        break
      }
      // 'ply', 'comment', 'obj_info', blank lines: nothing to do.
    }
  }

  if (format !== 'binary_little_endian') {
    throw new Error(`Unsupported PLY format "${format ?? 'none'}"; only binary_little_endian is supported.`)
  }
  return { elements, dataOffset }
}

/** Parses a binary little-endian 3D Gaussian Splatting .ply into raw attribute arrays. */
export function parsePly(buffer: ArrayBuffer): SplatData {
  const { elements, dataOffset } = parsePlyHeader(buffer)

  // Locate the vertex element's data, skipping any fixed-size elements before it.
  let offset = dataOffset
  let vertex: PlyElement | undefined
  for (const el of elements) {
    if (el.name === 'vertex') {
      vertex = el
      break
    }
    if (el.stride < 0) {
      throw new Error(`PLY element "${el.name}" before "vertex" has list properties; cannot locate vertex data.`)
    }
    offset += el.count * el.stride
  }
  if (!vertex) throw new Error('PLY has no "vertex" element.')
  if (vertex.stride < 0) throw new Error('PLY vertex element has list properties, which 3DGS files never use.')

  const { count, stride } = vertex
  if (offset + count * stride > buffer.byteLength) {
    throw new Error(
      `PLY is truncated: header declares ${count} vertices (${count * stride} bytes) ` +
        `but only ${buffer.byteLength - offset} bytes follow the header.`,
    )
  }

  const props = new Map(vertex.properties.map((p) => [p.name, p]))

  const required = ['x', 'y', 'z', 'scale_0', 'scale_1', 'scale_2',
    'rot_0', 'rot_1', 'rot_2', 'rot_3', 'opacity', 'f_dc_0', 'f_dc_1', 'f_dc_2']
  const missing = required.filter((n) => !props.has(n))
  if (missing.length) throw new Error(`PLY is missing 3DGS properties: ${missing.join(', ')}`)

  // SH degree from the number of f_rest_* properties: 3 * ((degree+1)^2 - 1).
  let restCount = 0
  while (props.has(`f_rest_${restCount}`)) restCount++
  const restPerChannel = restCount / 3
  const shDegree = Math.sqrt(restPerChannel + 1) - 1
  if (!Number.isInteger(restPerChannel) || !Number.isInteger(shDegree) || shDegree > 3) {
    throw new Error(`Unexpected number of f_rest_* properties (${restCount}); expected 0, 9, 24 or 45.`)
  }

  const shStride = shFloatsPerSplat(shDegree)
  const out: SplatData = {
    count,
    shDegree,
    position: new Float32Array(count * SPLAT_POSITION_FLOATS),
    scale: new Float32Array(count * SPLAT_SCALE_FLOATS),
    rotation: new Float32Array(count * SPLAT_ROTATION_FLOATS),
    opacity: new Float32Array(count * SPLAT_OPACITY_FLOATS),
    sh: new Float32Array(count * shStride),
  }

  // Each mapping copies one PLY property into one slot of one output array.
  interface Mapping { prop: PlyProperty; dst: Float32Array; dstStride: number; slot: number }
  const mappings: Mapping[] = []
  const map = (name: string, dst: Float32Array, dstStride: number, slot: number) =>
    mappings.push({ prop: props.get(name)!, dst, dstStride, slot })

  ;['x', 'y', 'z'].forEach((n, s) => map(n, out.position, SPLAT_POSITION_FLOATS, s))
  for (let s = 0; s < 3; s++) map(`scale_${s}`, out.scale, SPLAT_SCALE_FLOATS, s)
  for (let s = 0; s < 4; s++) map(`rot_${s}`, out.rotation, SPLAT_ROTATION_FLOATS, s)
  map('opacity', out.opacity, SPLAT_OPACITY_FLOATS, 0)
  for (let c = 0; c < 3; c++) map(`f_dc_${c}`, out.sh, shStride, c)
  // f_rest is channel-major in the file; interleave to [coeff][rgb].
  for (let j = 0; j < restCount; j++) {
    const c = Math.floor(j / restPerChannel)
    const k = (j % restPerChannel) + 1
    map(`f_rest_${j}`, out.sh, shStride, 3 * k + c)
  }

  const nativeLittleEndian = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1
  const allFloat32Aligned =
    stride % 4 === 0 && mappings.every((m) => m.prop.type === 'float32' && m.prop.offset % 4 === 0)

  if (nativeLittleEndian && allFloat32Aligned) {
    // Fast path: view the vertex block as floats (copy first if the header left it unaligned).
    const src =
      offset % 4 === 0
        ? new Float32Array(buffer, offset, (count * stride) / 4)
        : new Float32Array(buffer.slice(offset, offset + count * stride))
    const rowFloats = stride / 4
    for (const { prop, dst, dstStride, slot } of mappings) {
      const srcIdx = prop.offset / 4
      for (let i = 0; i < count; i++) dst[i * dstStride + slot] = src[i * rowFloats + srcIdx]
    }
  } else {
    const view = new DataView(buffer, offset, count * stride)
    for (const { prop, dst, dstStride, slot } of mappings) {
      const read = reader(view, prop.type)
      for (let i = 0; i < count; i++) dst[i * dstStride + slot] = read(i * stride + prop.offset)
    }
  }

  return out
}

function reader(view: DataView, type: PlyType): (byteOffset: number) => number {
  switch (type) {
    case 'int8': return (o) => view.getInt8(o)
    case 'uint8': return (o) => view.getUint8(o)
    case 'int16': return (o) => view.getInt16(o, true)
    case 'uint16': return (o) => view.getUint16(o, true)
    case 'int32': return (o) => view.getInt32(o, true)
    case 'uint32': return (o) => view.getUint32(o, true)
    case 'float32': return (o) => view.getFloat32(o, true)
    case 'float64': return (o) => view.getFloat64(o, true)
  }
}

/** The ArrayBuffers backing a SplatData, for postMessage transfer lists. */
export function splatTransferables(data: SplatData): ArrayBuffer[] {
  return [data.position, data.scale, data.rotation, data.opacity, data.sh].map(
    (a) => a.buffer as ArrayBuffer,
  )
}
