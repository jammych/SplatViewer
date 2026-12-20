import type { OrbitCamera } from './orbit-camera.ts'

const ORBIT_SPEED = 0.005 // radians per CSS pixel
const WHEEL_ZOOM_SPEED = 0.0015
const PINCH_WHEEL_ZOOM_SPEED = 0.01 // trackpad pinch arrives as wheel + ctrlKey

/**
 * Mouse:  left drag = orbit, right/middle or shift+left drag = pan, wheel = zoom.
 * Touch:  one finger = orbit, two fingers = pinch zoom + pan.
 * Keys:   R = reset view, U = flip world up (for y-down COLMAP scenes).
 * Returns a function that removes all listeners.
 */
export function attachOrbitControls(canvas: HTMLCanvasElement, camera: OrbitCamera): () => void {
  canvas.style.touchAction = 'none'
  const pointers = new Map<number, { x: number; y: number }>()
  let panMode = false
  let pinch: { dist: number; midX: number; midY: number } | null = null

  const twoFinger = () => {
    const [a, b] = [...pointers.values()]
    return { dist: Math.hypot(a.x - b.x, a.y - b.y), midX: (a.x + b.x) / 2, midY: (a.y + b.y) / 2 }
  }

  const onPointerDown = (e: PointerEvent) => {
    canvas.setPointerCapture(e.pointerId)
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY })
    panMode = e.pointerType === 'mouse' && (e.button === 1 || e.button === 2 || e.shiftKey)
    pinch = pointers.size === 2 ? twoFinger() : null
  }

  const onPointerMove = (e: PointerEvent) => {
    const prev = pointers.get(e.pointerId)
    if (!prev) return
    const dx = e.clientX - prev.x
    const dy = e.clientY - prev.y
    prev.x = e.clientX
    prev.y = e.clientY

    if (pointers.size === 1) {
      if (panMode) camera.pan(dx, dy, canvas.clientHeight)
      else camera.orbit(-dx * ORBIT_SPEED, dy * ORBIT_SPEED)
    } else if (pointers.size === 2 && pinch) {
      const now = twoFinger()
      if (now.dist > 0) camera.zoom(pinch.dist / now.dist)
      camera.pan(now.midX - pinch.midX, now.midY - pinch.midY, canvas.clientHeight)
      pinch = now
    }
  }

  const onPointerUp = (e: PointerEvent) => {
    pointers.delete(e.pointerId)
    // Lifting one finger of a pinch continues as a one-finger orbit, with no jump.
    pinch = pointers.size === 2 ? twoFinger() : null
    if (pointers.size === 0) panMode = false
  }

  const onWheel = (e: WheelEvent) => {
    e.preventDefault()
    const pixels = e.deltaMode === WheelEvent.DOM_DELTA_LINE ? e.deltaY * 16 : e.deltaY
    camera.zoom(Math.exp(pixels * (e.ctrlKey ? PINCH_WHEEL_ZOOM_SPEED : WHEEL_ZOOM_SPEED)))
  }

  const onKey = (e: KeyboardEvent) => {
    if (e.target instanceof HTMLInputElement || e.metaKey || e.ctrlKey || e.altKey) return
    if (e.key === 'r' || e.key === 'R') camera.reset()
    if (e.key === 'u' || e.key === 'U') camera.flipUp()
  }

  const onContextMenu = (e: Event) => e.preventDefault()

  canvas.addEventListener('pointerdown', onPointerDown)
  canvas.addEventListener('pointermove', onPointerMove)
  canvas.addEventListener('pointerup', onPointerUp)
  canvas.addEventListener('pointercancel', onPointerUp)
  canvas.addEventListener('wheel', onWheel, { passive: false })
  canvas.addEventListener('contextmenu', onContextMenu)
  window.addEventListener('keydown', onKey)

  return () => {
    canvas.removeEventListener('pointerdown', onPointerDown)
    canvas.removeEventListener('pointermove', onPointerMove)
    canvas.removeEventListener('pointerup', onPointerUp)
    canvas.removeEventListener('pointercancel', onPointerUp)
    canvas.removeEventListener('wheel', onWheel)
    canvas.removeEventListener('contextmenu', onContextMenu)
    window.removeEventListener('keydown', onKey)
  }
}
