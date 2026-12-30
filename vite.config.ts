import { createReadStream, statSync } from 'node:fs'
import { basename } from 'node:path'
import { defineConfig, loadEnv, type Plugin } from 'vite'

/** Dev server only: serves the file named by DEV_PLY (see .env.local) at /__dev.ply, with DEV_UP as a header. */
function devPly(path: string | undefined, up: string | undefined): Plugin {
  return {
    name: 'dev-ply',
    apply: 'serve',
    configureServer(server) {
      server.middlewares.use('/__dev.ply', (_req, res) => {
        if (!path) {
          res.statusCode = 204 // auto-loading is off
          res.end()
          return
        }
        const stats = statSync(path, { throwIfNoEntry: false })
        if (!stats?.isFile()) {
          res.statusCode = 404
          res.end(`DEV_PLY file not found: ${path}`)
          return
        }
        res.setHeader('Content-Type', 'application/octet-stream')
        res.setHeader('Content-Length', stats.size)
        res.setHeader('X-File-Name', encodeURIComponent(basename(path)))
        if (up) res.setHeader('X-Scene-Up', encodeURIComponent(up))
        createReadStream(path)
          .on('error', (err) => res.destroy(err))
          .pipe(res)
      })
    },
  }
}

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, import.meta.dirname, 'DEV_')
  return { plugins: [devPly(env.DEV_PLY, env.DEV_UP)] }
})
