function panel(): HTMLDivElement {
  return document.querySelector<HTMLDivElement>('#error')!
}

function fill(title: string, detail: string | undefined, tone: 'error' | 'notice') {
  const el = panel()
  el.replaceChildren()
  el.dataset.tone = tone
  const h = document.createElement('h1')
  h.textContent = title
  el.append(h)
  if (detail) {
    const p = document.createElement('p')
    p.textContent = detail
    el.append(p)
  }
  el.hidden = false
}

/** Shows a fatal error and hides the canvas. */
export function showError(title: string, detail?: string) {
  fill(title, detail, 'error')
  document.querySelector<HTMLCanvasElement>('#gpu-canvas')?.setAttribute('hidden', '')
}

/** Shows a transient notice over the canvas. */
export function showNotice(title: string, detail?: string) {
  fill(title, detail, 'notice')
}

export function clearMessage() {
  panel().hidden = true
  document.querySelector<HTMLCanvasElement>('#gpu-canvas')?.removeAttribute('hidden')
}
