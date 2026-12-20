/// Web Worker: parses a 3DGS .ply off the main thread.
/// Request:  { source: ArrayBuffer | Blob | string(URL) }   (transfer the ArrayBuffer)
/// Response: { ok: true, data: SplatData } with all arrays transferred, or { ok: false, error }

import { parsePly, splatTransferables, type SplatData } from './ply.ts'

export interface PlyWorkerRequest {
  source: ArrayBuffer | Blob | string
}

export type PlyWorkerResponse = { ok: true; data: SplatData } | { ok: false; error: string }

async function toArrayBuffer(source: PlyWorkerRequest['source']): Promise<ArrayBuffer> {
  if (source instanceof ArrayBuffer) return source
  if (source instanceof Blob) return source.arrayBuffer()
  const res = await fetch(source)
  if (!res.ok) throw new Error(`Failed to fetch ${source}: ${res.status} ${res.statusText}`)
  return res.arrayBuffer()
}

self.addEventListener('message', async (event: MessageEvent<PlyWorkerRequest>) => {
  try {
    const data = parsePly(await toArrayBuffer(event.data.source))
    const response: PlyWorkerResponse = { ok: true, data }
    self.postMessage(response, { transfer: splatTransferables(data) })
  } catch (err) {
    const response: PlyWorkerResponse = { ok: false, error: err instanceof Error ? err.message : String(err) }
    self.postMessage(response)
  }
})
