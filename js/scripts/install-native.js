'use strict'

const { execSync } = require('child_process')
const os = require('os')

function buildJobs(env, cpus, availableBytes) {
  // Leave explicit node-gyp settings and a parent make's jobserver in control.
  if (env.JOBS || env.npm_config_jobs || env.npm_package_config_node_gyp_jobs ||
      /(?:^|\s)(?:-j|--jobs|--jobserver-)/.test(env.MAKEFLAGS)) return undefined

  // Large translation units can each need hundreds of MiB during optimization.
  return Math.max(1, Math.min(8, cpus, Math.floor(availableBytes / (512 * 1024 ** 2))))
}

function install() {
  if (process.env.POLYGRAD_SKIP_NATIVE === '1') {
    console.log('polygrad: skipping native build (POLYGRAD_SKIP_NATIVE=1)')
    return
  }

  const cwd = __dirname + '/..'
  try {
    execSync('node scripts/sync-csrc.js', { stdio: 'inherit', cwd })
  } catch {
    // csrc/ may already exist in published packages.
  }

  try {
    const env = { ...process.env }
    const available = process.availableMemory?.() ?? Math.min(os.freemem(), process.constrainedMemory?.() || Infinity)
    const jobs = buildJobs(env, os.availableParallelism?.() ?? 1, available)
    if (jobs) env.JOBS = String(jobs)
    console.log('polygrad: building native addon' + (jobs > 1 ? ` (up to ${jobs} jobs)` : ''))
    execSync('node-gyp rebuild', { stdio: 'inherit', cwd, env, timeout: 120000 })
    console.log('polygrad: native addon built successfully')
  } catch {
    console.log('polygrad: native addon build failed (will use WASM fallback)')
  }
}

if (require.main === module) install()
module.exports = { buildJobs }
