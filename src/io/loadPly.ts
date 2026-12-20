import type { SplatData } from './ply.ts'
import type { PlyWorkerRequest, PlyWorkerResponse } from './ply.worker.ts'

/**
 * Parses a 3DGS .ply in a Web Worker.
 * - ArrayBuffer: transferred to the worker (it becomes detached for the caller).
 * - Blob/File: read inside the worker.
 * - string/URL: fetched inside the worker.
 */
export function loadPly(source: ArrayBuffer | Blob | string | URL): Promise<SplatData> {
  const worker = new Worker(new URL('./ply.worker.ts', import.meta.url), { type: 'module' })

  return new Promise<SplatData>((resolve, reject) => {
    worker.onmessage = (event: MessageEvent<PlyWorkerResponse>) => {
      worker.terminate()
      if (event.data.ok) resolve(event.data.data)
      else reject(new Error(event.data.error))
    }
    worker.onerror = (event) => {
      worker.terminate()
      reject(new Error(event.message || 'PLY worker failed'))
    }

    // Resolve relative URLs against the page, not the worker script.
    const request: PlyWorkerRequest = {
      source: typeof source === 'string' || source instanceof URL ? new URL(source, location.href).href : source,
    }
    worker.postMessage(request, source instanceof ArrayBuffer ? [source] : [])
  })
}
