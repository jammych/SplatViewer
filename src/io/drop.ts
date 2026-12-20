/**
 * Window-wide drag-and-drop for .ply files. Adds the `dragging` class to <body>
 * while a file is over the page. Calls onRejected for drops with no .ply file.
 * Returns a function that removes the listeners.
 */
export function setupPlyDrop(onFile: (file: File) => void, onRejected: (reason: string) => void): () => void {
  let depth = 0 // dragenter/dragleave fire for every child element; count them.
  const hasFiles = (e: DragEvent) => e.dataTransfer?.types.includes('Files') ?? false

  const onEnter = (e: DragEvent) => {
    if (!hasFiles(e)) return
    e.preventDefault()
    if (depth++ === 0) document.body.classList.add('dragging')
  }
  const onOver = (e: DragEvent) => {
    if (!hasFiles(e)) return
    e.preventDefault()
    e.dataTransfer!.dropEffect = 'copy'
  }
  const onLeave = (e: DragEvent) => {
    if (!hasFiles(e)) return
    if (--depth <= 0) {
      depth = 0
      document.body.classList.remove('dragging')
    }
  }
  const onDrop = (e: DragEvent) => {
    if (!hasFiles(e)) return
    e.preventDefault()
    depth = 0
    document.body.classList.remove('dragging')
    const files = [...(e.dataTransfer?.files ?? [])]
    const ply = files.find((f) => f.name.toLowerCase().endsWith('.ply'))
    if (ply) onFile(ply)
    else onRejected(files.length ? `"${files[0].name}" is not a .ply file.` : 'No file was dropped.')
  }

  window.addEventListener('dragenter', onEnter)
  window.addEventListener('dragover', onOver)
  window.addEventListener('dragleave', onLeave)
  window.addEventListener('drop', onDrop)
  return () => {
    window.removeEventListener('dragenter', onEnter)
    window.removeEventListener('dragover', onOver)
    window.removeEventListener('dragleave', onLeave)
    window.removeEventListener('drop', onDrop)
  }
}
