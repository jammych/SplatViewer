/** Small status line in the corner: load progress, results and non-fatal errors. */
export function setStatus(text: string, tone: 'info' | 'error' = 'info') {
  const el = document.querySelector<HTMLDivElement>('#status')!
  el.textContent = text
  el.dataset.tone = tone
}
