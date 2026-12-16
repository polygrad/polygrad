'use strict'

const { execSync, spawnSync } = require('child_process')
const fs = require('fs')
const path = require('path')
const os = require('os')

const name = 'polygrad_napi.node'

function installMode(env, host = process) {
  if (env.POLYGRAD_SKIP_NATIVE === '1') return 'wasm'
  // node-gyp with the host compiler can silently build for the wrong CPU.
  // Leave foreign targets portable instead of installing an untested binary.
  const mismatch = (keys, value) => keys.some(key => {
    const target = env['npm_config_' + key]
    return target && target !== value
  })
  if (mismatch(['arch', 'cpu', 'target_arch'], host.arch) ||
      mismatch(['platform', 'os', 'target_platform'], host.platform)) return 'wasm'

  let glibc
  if (host.platform === 'linux') {
    try { glibc = host.report.getReport().header.glibcVersionRuntime } catch { /* optional in Node */ }
    if (mismatch(['libc', 'target_libc'], glibc ? 'glibc' : 'musl')) return 'wasm'
  }
  const version = /^(\d+)\.(\d+)(?:\.\d+)?$/.exec(glibc)
  if (host.arch !== 'x64' || !version || Number(version[1]) !== 2 || Number(version[2]) < 28 ||
      !(Number(host.versions.napi) >= 8) || mismatch(['runtime'], 'node') ||
      !/^(?:false|0|no)?$/i.test(env.npm_config_build_from_source || '')) return 'source'
  return 'prebuilt'
}

function installPrebuild(cwd) {
  const src = path.join(cwd, 'prebuilds/linux-x64', name)
  if (!fs.existsSync(src)) return false
  const dir = path.join(cwd, 'build/Release')
  const candidate = path.join(dir, `.candidate-${process.pid}.node`)
  try {
    fs.mkdirSync(dir, { recursive: true })
    fs.copyFileSync(src, candidate, fs.constants.COPYFILE_EXCL)
    // Load the actual copy in a child so even an addon crash can fall back
    // to node-gyp. Only a verified file becomes visible to the runtime.
    const probe = spawnSync(process.execPath, ['-e',
      "require('./src/core/native').checkNativeBinding(require(process.argv[1]))", candidate],
      { cwd, timeout: 10000 })
    if (probe.status !== 0) return false
    fs.renameSync(candidate, path.join(dir, name))
    return true
  } catch {
    return false
  } finally {
    try { fs.rmSync(candidate, { force: true }) } catch { /* never loaded by the runtime */ }
  }
}

function buildJobs(env, cpus, availableBytes) {
  // Leave explicit node-gyp settings and a parent make's jobserver in control.
  if (env.JOBS || env.npm_config_jobs || env.npm_package_config_node_gyp_jobs ||
      /(?:^|\s)(?:-j|--jobs|--jobserver-)/.test(env.MAKEFLAGS)) return undefined

  // Large translation units can each need hundreds of MiB during optimization.
  return Math.max(1, Math.min(8, cpus, Math.floor(availableBytes / (512 * 1024 ** 2))))
}

function install() {
  const cwd = path.resolve(__dirname, '..')
  const mode = installMode(process.env)
  // npm rebuild reuses the package directory, including old loader paths.
  for (const dir of ['Release', 'Debug']) {
    fs.rmSync(path.join(cwd, 'build', dir, name), { force: true })
  }
  if (mode === 'wasm') {
    console.log('polygrad: skipping native build, using packaged Wasm')
    return
  }
  if (mode === 'prebuilt' && installPrebuild(cwd)) {
    console.log('polygrad: installed prebuilt native addon')
    return
  }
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
module.exports = { buildJobs, installMode, installPrebuild }
